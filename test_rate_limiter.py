import threading

import pytest

from rate_limiter import SlidingWindowRateLimiter


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def limiter(clock):
    return SlidingWindowRateLimiter(max_requests=3, window_seconds=10, clock=clock)


# --- construction -----------------------------------------------------------

@pytest.mark.parametrize("max_requests", [0, -1])
def test_rejects_non_positive_max_requests(max_requests):
    with pytest.raises(ValueError):
        SlidingWindowRateLimiter(max_requests, 1)


@pytest.mark.parametrize("window", [0, -0.5])
def test_rejects_non_positive_window(window):
    with pytest.raises(ValueError):
        SlidingWindowRateLimiter(1, window)


@pytest.mark.parametrize("max_requests", [1.5, "3", True])
def test_rejects_non_int_max_requests(max_requests):
    with pytest.raises(TypeError):
        SlidingWindowRateLimiter(max_requests, 1)


def test_default_clock_works():
    limiter = SlidingWindowRateLimiter(1, 60)
    assert limiter.allow() is True
    assert limiter.allow() is False


# --- core behaviour ---------------------------------------------------------

def test_allows_up_to_limit_then_blocks(limiter):
    assert [limiter.allow("a") for _ in range(3)] == [True, True, True]
    assert limiter.allow("a") is False


def test_window_slides_rather_than_resetting(limiter, clock):
    limiter.allow("a")          # t=0
    clock.advance(4)
    limiter.allow("a")          # t=4
    clock.advance(4)
    limiter.allow("a")          # t=8
    assert limiter.allow("a") is False

    clock.advance(2)            # t=10: first request expires
    assert limiter.allow("a") is True
    assert limiter.allow("a") is False

    clock.advance(4)            # t=14: second request expires
    assert limiter.allow("a") is True
    assert limiter.allow("a") is False


def test_request_exactly_at_window_boundary_expires(limiter, clock):
    for _ in range(3):
        limiter.allow("a")
    clock.advance(9.999)
    assert limiter.allow("a") is False
    clock.advance(0.001)
    assert limiter.allow("a") is True


def test_rejected_requests_are_not_recorded(limiter, clock):
    for _ in range(3):
        limiter.allow("a")
    for _ in range(5):
        clock.advance(1)
        assert limiter.allow("a") is False
    clock.advance(5)  # t=10 since the accepted requests
    assert limiter.allow("a") is True


def test_keys_are_independent(limiter):
    for _ in range(3):
        assert limiter.allow("a")
    assert limiter.allow("a") is False
    assert limiter.allow("b") is True
    assert limiter.remaining("b") == 2


def test_default_key(limiter):
    for _ in range(3):
        assert limiter.allow()
    assert limiter.allow() is False
    assert limiter.allow("other") is True


def test_hashable_non_string_keys(limiter):
    assert limiter.allow(("user", 1))
    assert limiter.allow(42)
    assert limiter.remaining(("user", 1)) == 2


def test_max_requests_of_one(clock):
    limiter = SlidingWindowRateLimiter(1, 1, clock=clock)
    assert limiter.allow("a")
    assert not limiter.allow("a")
    clock.advance(1)
    assert limiter.allow("a")


def test_fractional_window(clock):
    limiter = SlidingWindowRateLimiter(2, 0.5, clock=clock)
    assert limiter.allow() and limiter.allow()
    assert not limiter.allow()
    clock.advance(0.5)
    assert limiter.allow()


# --- remaining / retry_after ------------------------------------------------

def test_remaining_counts_down_and_recovers(limiter, clock):
    assert limiter.remaining("a") == 3
    limiter.allow("a")
    assert limiter.remaining("a") == 2
    limiter.allow("a")
    limiter.allow("a")
    assert limiter.remaining("a") == 0
    limiter.allow("a")  # rejected
    assert limiter.remaining("a") == 0
    clock.advance(10)
    assert limiter.remaining("a") == 3


def test_remaining_does_not_consume(limiter):
    for _ in range(10):
        limiter.remaining("a")
    assert limiter.remaining("a") == 3


def test_retry_after_zero_when_allowed(limiter):
    assert limiter.retry_after("a") == 0.0
    limiter.allow("a")
    assert limiter.retry_after("a") == 0.0


def test_retry_after_reports_time_until_oldest_expires(limiter, clock):
    limiter.allow("a")      # t=0
    clock.advance(3)
    limiter.allow("a")      # t=3
    limiter.allow("a")      # t=3
    clock.advance(2)        # t=5
    assert limiter.retry_after("a") == pytest.approx(5.0)
    clock.advance(5)        # t=10
    assert limiter.retry_after("a") == 0.0
    assert limiter.allow("a")
    # Now the oldest is t=3, so next slot opens at t=13.
    assert limiter.retry_after("a") == pytest.approx(3.0)


def test_retry_after_then_allow_succeeds(limiter, clock):
    for _ in range(3):
        limiter.allow("a")
    clock.advance(limiter.retry_after("a"))
    assert limiter.allow("a")


# --- reset / memory ---------------------------------------------------------

def test_reset_single_key(limiter):
    for _ in range(3):
        limiter.allow("a")
        limiter.allow("b")
    limiter.reset("a")
    assert limiter.remaining("a") == 3
    assert limiter.remaining("b") == 0


def test_reset_all_keys(limiter):
    for _ in range(3):
        limiter.allow("a")
        limiter.allow("b")
    limiter.reset()
    assert limiter.remaining("a") == 3
    assert limiter.remaining("b") == 3


def test_reset_unknown_key_is_noop(limiter):
    limiter.reset("missing")


def test_expired_keys_are_evicted_from_memory(limiter, clock):
    limiter.allow("a")
    limiter.allow("b")
    clock.advance(10)
    limiter.remaining("a")
    limiter.allow("b")
    assert "a" not in limiter._requests
    assert len(limiter._requests["b"]) == 1


def test_queries_on_unknown_key_do_not_allocate(limiter):
    limiter.remaining("ghost")
    limiter.retry_after("ghost")
    assert "ghost" not in limiter._requests


# --- concurrency ------------------------------------------------------------

def test_thread_safety_never_exceeds_limit(clock):
    limit = 50
    limiter = SlidingWindowRateLimiter(limit, 60, clock=clock)
    results = []
    results_lock = threading.Lock()
    barrier = threading.Barrier(20)

    def worker():
        barrier.wait()
        local = [limiter.allow("shared") for _ in range(25)]
        with results_lock:
            results.extend(local)

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(results) == 500
    assert sum(results) == limit
    assert limiter.remaining("shared") == 0
