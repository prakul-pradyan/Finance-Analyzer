"""
Fixed-window in-memory rate limiter, keyed by client IP and bucket name.

Good enough for a single-instance deployment. For multiple instances, swap the
store for Redis; the interface stays the same.
"""
import threading
import time
from collections import defaultdict

from fastapi import HTTPException, Request, status

_lock = threading.Lock()
_hits: dict[tuple[str, str], list[float]] = defaultdict(list)


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def check_rate_limit(request: Request, bucket: str, limit: int, window_s: int) -> None:
    key = (_client_ip(request), bucket)
    now = time.monotonic()
    with _lock:
        recent = [t for t in _hits[key] if now - t < window_s]
        if len(recent) >= limit:
            _hits[key] = recent
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many requests. Please wait and try again.",
            )
        recent.append(now)
        _hits[key] = recent


def reset_rate_limits() -> None:
    """Used by tests."""
    with _lock:
        _hits.clear()
