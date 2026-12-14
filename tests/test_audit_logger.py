import io
import json
import logging
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audit_logger import REDACTED, AuditLogger, Redactor  # noqa: E402

SECRETS = {
    "password": "hunter2-PLAINTEXT",
    "api_key": "sk-live-ABC123SECRET",
    "token": "tok_9f8e7d6c5b4a",
    "card_number": "4111111111111111",
    "cvv": "987",
}


def _make_logger(**kwargs):
    stream = io.StringIO()
    return AuditLogger(stream=stream, **kwargs), stream


class AuditLoggerOutputTests(unittest.TestCase):
    def test_output_is_single_line_valid_json(self):
        audit, stream = _make_logger()
        audit.log("user.login", actor="alice", outcome="success")
        lines = stream.getvalue().splitlines()
        self.assertEqual(len(lines), 1)
        record = json.loads(lines[0])
        self.assertEqual(record["event"], "user.login")
        self.assertEqual(record["actor"], "alice")
        self.assertEqual(record["outcome"], "success")
        self.assertIn("timestamp", record)

    def test_secrets_never_appear_in_raw_output(self):
        audit, stream = _make_logger()
        audit.log(
            "payment.create",
            actor="bob",
            details={
                **SECRETS,
                "nested": {"credentials": {"db_password": "nested-SECRET-1"}},
                "items": [{"Authorization": "Basic dXNlcjpwYXNz"}, {"refreshToken": "rt-SECRET-2"}],
            },
        )
        raw = stream.getvalue()
        for secret in [*SECRETS.values(), "nested-SECRET-1", "dXNlcjpwYXNz", "rt-SECRET-2"]:
            self.assertNotIn(secret, raw, f"secret {secret!r} leaked into log output")
        self.assertIn(REDACTED, raw)

    def test_sensitive_values_are_masked_and_safe_values_kept(self):
        audit, stream = _make_logger()
        audit.log("user.update", details={"email": "a@example.com", "password": "pw", "shipping": "fast"})
        details = json.loads(stream.getvalue())["details"]
        self.assertEqual(details["password"], REDACTED)
        self.assertEqual(details["email"], "a@example.com")
        # "shipping" contains "pin" but must not be redacted (exact-match only).
        self.assertEqual(details["shipping"], "fast")

    def test_key_matching_is_case_and_separator_insensitive(self):
        audit, stream = _make_logger()
        audit.log("x", details={"X-API-KEY": "k1-SECRET", "Api.Key": "k2-SECRET", "PASSWORD": "k3-SECRET"})
        raw = stream.getvalue()
        for s in ("k1-SECRET", "k2-SECRET", "k3-SECRET"):
            self.assertNotIn(s, raw)

    def test_top_level_extra_fields_are_redacted(self):
        audit, stream = _make_logger()
        audit.log("x", session_token="top-level-SECRET")
        self.assertNotIn("top-level-SECRET", stream.getvalue())

    def test_static_fields_are_redacted(self):
        audit, stream = _make_logger(static_fields={"service": "api", "service_secret": "static-SECRET"})
        audit.log("x")
        record = json.loads(stream.getvalue())
        self.assertEqual(record["service"], "api")
        self.assertNotIn("static-SECRET", stream.getvalue())

    def test_bearer_token_in_free_text_is_redacted(self):
        audit, stream = _make_logger()
        audit.log("http.request", details={"header_dump": "Authorization header was Bearer abc.def.ghi-SECRET"})
        self.assertNotIn("abc.def.ghi-SECRET", stream.getvalue())

    def test_jwt_in_free_text_is_redacted(self):
        jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMifQ.c2lnbmF0dXJl"
        audit, stream = _make_logger()
        audit.log("x", details={"message": f"got {jwt} from client"})
        self.assertNotIn(jwt, stream.getvalue())

    def test_extra_sensitive_keys(self):
        audit, stream = _make_logger(extra_sensitive_keys=["national_id"])
        audit.log("x", details={"national_id": "ID-SECRET", "password": "pw-SECRET"})
        raw = stream.getvalue()
        self.assertNotIn("ID-SECRET", raw)
        self.assertNotIn("pw-SECRET", raw)  # defaults still apply

    def test_non_json_objects_are_stringified_and_redacted(self):
        class Opaque:
            def __str__(self):
                return "Bearer opaque-SECRET"

        audit, stream = _make_logger()
        audit.log("x", details={"obj": Opaque()})
        self.assertNotIn("opaque-SECRET", stream.getvalue())

    def test_caller_input_is_not_mutated(self):
        details = {"password": "pw", "nested": {"token": "t"}}
        audit, _ = _make_logger()
        audit.log("x", details=details)
        self.assertEqual(details, {"password": "pw", "nested": {"token": "t"}})

    def test_custom_logger_receives_redacted_message(self):
        logger = logging.getLogger("test.audit.custom")
        logger.propagate = False
        with self.assertLogs(logger, level="INFO") as captured:
            AuditLogger(logger=logger).log("x", details={"password": "custom-SECRET"})
        self.assertNotIn("custom-SECRET", "\n".join(captured.output))


class RedactorTests(unittest.TestCase):
    def test_deep_nesting_beyond_max_depth_is_masked(self):
        redactor = Redactor(max_depth=3)
        data = {"a": {"b": {"c": {"d": {"e": "deep-value"}}}}}
        self.assertNotIn("deep-value", json.dumps(redactor.redact(data)))

    def test_tuples_and_sets_are_handled(self):
        redactor = Redactor()
        out = redactor.redact({"list": ({"password": "p"},), "s": {"Bearer zzz"}})
        self.assertEqual(out["list"][0]["password"], REDACTED)
        self.assertNotIn("zzz", json.dumps(out))

    def test_custom_mask(self):
        out = Redactor(mask="[hidden]").redact({"secret": "x"})
        self.assertEqual(out["secret"], "[hidden]")


if __name__ == "__main__":
    unittest.main()
