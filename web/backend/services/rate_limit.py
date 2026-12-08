"""In-memory sliding-window rate limiter for FastAPI endpoints."""

from __future__ import annotations

from collections import deque
import threading
import time
from fastapi import HTTPException, Request

from config import get_settings


class SlidingWindowRateLimiter:
    """Thread-safe per-key sliding-window rate limiter."""

    def __init__(self, window_seconds: float = 60.0):
        self.window_seconds = float(window_seconds)
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}

    def check(self, key: str, max_requests: int) -> tuple[bool, int]:
        """Record a request and return (allowed, retry_after_seconds)."""
        if max_requests <= 0:
            return True, 0

        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            bucket = self._hits.get(key)
            if bucket is None:
                bucket = deque()
                self._hits[key] = bucket

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= max_requests:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
                return False, retry_after

            bucket.append(now)

            # Bound key dictionary size under high cardinality traffic
            if len(self._hits) > 4096:
                stale_keys = [
                    k for k, q in self._hits.items() if not q or q[-1] <= cutoff
                ]
                for stale in stale_keys:
                    del self._hits[stale]

        return True, 0

    def reset(self) -> None:
        """Clear all recorded hits (intended for unit tests)."""
        with self._lock:
            self._hits.clear()


_limiter = SlidingWindowRateLimiter(window_seconds=60.0)


def reset_rate_limiter() -> None:
    """Reset the shared rate limiter state."""
    _limiter.reset()


def _client_key(request: Request, scope: str) -> str:
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        ip = forwarded.split(",")[0].strip()
    elif request.client is not None:
        ip = request.client.host
    else:
        ip = "unknown"
    return f"{scope}:{ip}"


def limit_predict_requests(request: Request) -> None:
    """Rate limit dependency for /api/predict."""
    settings = get_settings()
    allowed, retry_after = _limiter.check(
        _client_key(request, "predict"), settings.rate_limit_rpm
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded for predictions. Please retry shortly.",
            headers={"Retry-After": str(retry_after)},
        )


def limit_admin_login_requests(request: Request) -> None:
    """Rate limit dependency for /api/admin/login."""
    settings = get_settings()
    allowed, retry_after = _limiter.check(
        _client_key(request, "admin_login"), settings.admin_login_rate_limit_rpm
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Too many login attempts. Please retry shortly.",
            headers={"Retry-After": str(retry_after)},
        )
