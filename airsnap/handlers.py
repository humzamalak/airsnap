"""What to do with a detected motion. Each handler has one job."""

import sys
from typing import Optional, Protocol, TextIO

from .detector import Direction, Motion


class MotionHandler(Protocol):
    def handle(self, motion: Motion) -> None: ...


class ConsoleReporter:
    """Prints one line per motion."""

    LABELS = {
        Direction.TOWARD: "TOWARD scroll-up  ",
        Direction.AWAY: "AWAY   scroll-down",
    }

    def __init__(self, out: Optional[TextIO] = None):
        self._out = out

    def handle(self, motion: Motion) -> None:
        out = self._out or sys.stdout
        print(f"{self.LABELS[motion.direction]} strength={motion.strength:.2f}", file=out)


class QuartzScroller:
    """Posts native macOS scroll-wheel events (CGEvent).

    Quartz is imported on first use, so the class can be built and tested
    on any platform.
    """

    def __init__(self, scale: float):
        self._scale = scale
        self._quartz = None

    def lines_for(self, motion: Motion) -> int:
        """Signed wheel delta. Positive moves content down = scroll up."""
        lines = int(max(1, motion.strength * 40 * self._scale))
        return lines if motion.direction is Direction.TOWARD else -lines

    def handle(self, motion: Motion) -> None:
        if self._quartz is None:
            import Quartz
            self._quartz = Quartz
        q = self._quartz
        ev = q.CGEventCreateScrollWheelEvent(
            None, q.kCGScrollEventUnitLine, 1, self.lines_for(motion))
        q.CGEventPost(q.kCGHIDEventTap, ev)
