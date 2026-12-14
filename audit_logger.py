"""Structured JSON audit logger with sensitive-field redaction.

Every audit record is emitted as a single line of JSON. Before serialization,
the record is walked recursively (dicts, lists, tuples, sets) and the value of
any key that looks sensitive is replaced with a mask, so secrets never reach
the log sink in plaintext.

Example::

    from audit_logger import AuditLogger

    audit = AuditLogger()
    audit.log(
        "user.login",
        actor="alice",
        outcome="success",
        details={"ip": "10.0.0.1", "password": "hunter2"},
    )
    # {"timestamp": "...", "event": "user.login", "actor": "alice",
    #  "outcome": "success", "details": {"ip": "10.0.0.1", "password": "***REDACTED***"}}
"""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Optional, TextIO

REDACTED = "***REDACTED***"

# Matched against a normalized key (lowercased, with "-", "_", " " and "."
# removed). A key is sensitive if it *contains* any of these fragments, so
# "db_password", "X-Api-Key" and "refreshToken" are all caught.
DEFAULT_SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "token",
        "apikey",
        "accesskey",
        "privatekey",
        "authorization",
        "cookie",
        "credential",
        "creditcard",
        "cardnumber",
    }
)

# Short names that would over-match as substrings ("pin" in "shipping",
# "ssn" in "classname"), so they are only redacted on an exact match.
DEFAULT_EXACT_SENSITIVE_KEYS: frozenset[str] = frozenset(
    {"pwd", "pin", "ssn", "cvv", "cvc", "otp", "sessionid"}
)

# Values that look like secrets regardless of their key (e.g. a bearer token
# accidentally placed in a free-text "message" field).
DEFAULT_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9\-._~+/]+=*"),
    re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"),  # JWT
)

_NORMALIZE_RE = re.compile(r"[-_.\s]")


def _normalize_key(key: Any) -> str:
    return _NORMALIZE_RE.sub("", str(key)).lower()


class Redactor:
    """Recursively masks sensitive fields in arbitrary JSON-like data."""

    def __init__(
        self,
        sensitive_keys: Optional[Iterable[str]] = None,
        value_patterns: Optional[Iterable[re.Pattern[str]]] = None,
        mask: str = REDACTED,
        max_depth: int = 32,
        exact_keys: Optional[Iterable[str]] = None,
    ) -> None:
        keys = DEFAULT_SENSITIVE_KEYS if sensitive_keys is None else sensitive_keys
        exact = DEFAULT_EXACT_SENSITIVE_KEYS if exact_keys is None else exact_keys
        self._fragments = frozenset(_normalize_key(k) for k in keys if k)
        self._exact = frozenset(_normalize_key(k) for k in exact if k)
        self._patterns = tuple(
            DEFAULT_VALUE_PATTERNS if value_patterns is None else value_patterns
        )
        self.mask = mask
        self.max_depth = max_depth

    def is_sensitive_key(self, key: Any) -> bool:
        norm = _normalize_key(key)
        return norm in self._exact or any(f in norm for f in self._fragments)

    def redact(self, data: Any, _depth: int = 0) -> Any:
        if _depth > self.max_depth:
            # Refuse to descend further rather than risk leaking a nested secret.
            return self.mask
        if isinstance(data, Mapping):
            return {
                str(k): self.mask
                if self.is_sensitive_key(k)
                else self.redact(v, _depth + 1)
                for k, v in data.items()
            }
        if isinstance(data, (list, tuple, set, frozenset)):
            return [self.redact(v, _depth + 1) for v in data]
        if isinstance(data, str):
            return self._redact_string(data)
        return data

    def _redact_string(self, value: str) -> str:
        for pattern in self._patterns:
            value = pattern.sub(self.mask, value)
        return value


class AuditLogger:
    """Emits one redacted JSON object per audit event.

    Output goes through the stdlib ``logging`` module so it can be routed with
    normal handlers. By default a dedicated, non-propagating logger writing to
    ``stream`` (stdout) is used.
    """

    def __init__(
        self,
        name: str = "audit",
        stream: Optional[TextIO] = None,
        logger: Optional[logging.Logger] = None,
        sensitive_keys: Optional[Iterable[str]] = None,
        extra_sensitive_keys: Iterable[str] = (),
        value_patterns: Optional[Iterable[re.Pattern[str]]] = None,
        mask: str = REDACTED,
        static_fields: Optional[Mapping[str, Any]] = None,
    ) -> None:
        base = DEFAULT_SENSITIVE_KEYS if sensitive_keys is None else frozenset(sensitive_keys)
        self.redactor = Redactor(
            sensitive_keys=set(base) | set(extra_sensitive_keys),
            value_patterns=value_patterns,
            mask=mask,
        )
        self.static_fields = dict(static_fields or {})

        if logger is not None:
            self._logger = logger
        else:
            self._logger = logging.getLogger(f"{name}.{id(self)}")
            self._logger.setLevel(logging.INFO)
            self._logger.propagate = False
            handler = logging.StreamHandler(stream if stream is not None else sys.stdout)
            handler.setFormatter(logging.Formatter("%(message)s"))
            self._logger.addHandler(handler)

    def build_record(
        self,
        event: str,
        *,
        actor: Optional[str] = None,
        action: Optional[str] = None,
        resource: Optional[str] = None,
        outcome: Optional[str] = None,
        details: Optional[Mapping[str, Any]] = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Return the redacted record that :meth:`log` would emit."""
        record: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
        }
        record.update(self.static_fields)
        for key, value in (
            ("actor", actor),
            ("action", action),
            ("resource", resource),
            ("outcome", outcome),
        ):
            if value is not None:
                record[key] = value
        if details:
            record["details"] = dict(details)
        record.update(extra)
        return self.redactor.redact(record)

    def log(self, event: str, *, level: int = logging.INFO, **kwargs: Any) -> dict[str, Any]:
        """Redact, serialize and emit an audit event. Returns the emitted record."""
        record = self.build_record(event, **kwargs)
        self._logger.log(
            level,
            json.dumps(record, ensure_ascii=False, sort_keys=False, default=self._default),
        )
        return record

    def _default(self, obj: Any) -> Any:
        # Non-JSON-native objects are stringified, then pattern-redacted.
        return self.redactor.redact(str(obj))
