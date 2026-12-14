"""Event rate limiting."""

import time
from typing import Callable, Optional


class RateLimiter:
    """Allows at most one event per interval seconds."""

    def __init__(self, interval: float, clock: Callable[[], float] = time.monotonic):
        self._interval = interval
        self._clock = clock
        self._last: Optional[float] = None

    def allow(self, now: Optional[float] = None) -> bool:
        """True if an event may fire now. Records it if so."""
        if now is None:
            now = self._clock()
        if self._last is not None and now - self._last < self._interval:
            return False
        self._last = now
        return True
