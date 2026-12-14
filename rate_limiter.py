"""In-memory sliding window rate limiter.

Uses the "sliding log" algorithm: for each key, the timestamps of accepted
requests are kept in a deque. A request is allowed only if fewer than
``max_requests`` accepted requests fall within the last ``window_seconds``.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable, Deque, Dict, Hashable, Optional


class SlidingWindowRateLimiter:
    """Thread-safe, per-key sliding window rate limiter backed by memory."""

    def __init__(
        self,
        max_requests: int,
        window_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(max_requests, bool) or not isinstance(max_requests, int):
            raise TypeError("max_requests must be an int")
        if max_requests <= 0:
            raise ValueError("max_requests must be positive")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")

        self.max_requests = max_requests
        self.window_seconds = float(window_seconds)
        self._clock = clock
        self._requests: Dict[Hashable, Deque[float]] = {}
        self._lock = threading.Lock()

    def _evict(self, key: Hashable, now: float) -> Deque[float]:
        """Drop timestamps outside the window; caller must hold the lock."""
        log = self._requests.get(key)
        if log is None:
            return deque()
        cutoff = now - self.window_seconds
        while log and log[0] <= cutoff:
            log.popleft()
        if not log:
            del self._requests[key]
            return deque()
        return log

    def allow(self, key: Hashable = "default") -> bool:
        """Record a request for ``key`` and return whether it is allowed.

        Rejected requests are not recorded, so they don't extend the block.
        """
        with self._lock:
            now = self._clock()
            log = self._evict(key, now)
            if len(log) >= self.max_requests:
                return False
            if not log:
                self._requests[key] = log
            log.append(now)
            return True

    def remaining(self, key: Hashable = "default") -> int:
        """Number of requests ``key`` may still make in the current window."""
        with self._lock:
            log = self._evict(key, self._clock())
            return self.max_requests - len(log)

    def retry_after(self, key: Hashable = "default") -> float:
        """Seconds until ``key`` may make another request (0.0 if it can now)."""
        with self._lock:
            now = self._clock()
            log = self._evict(key, now)
            if len(log) < self.max_requests:
                return 0.0
            return max(0.0, log[0] + self.window_seconds - now)

    def reset(self, key: Optional[Hashable] = None) -> None:
        """Clear history for ``key``, or for every key if ``key`` is None."""
        with self._lock:
            if key is None:
                self._requests.clear()
            else:
                self._requests.pop(key, None)
