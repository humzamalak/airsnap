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

    Pass `quartz` to inject a fake in tests. Otherwise Quartz is imported
    here, at construction, so a missing pyobjc fails at startup and the slow
    import never runs inside the realtime audio callback.
    """

    def __init__(self, scale: float, quartz=None):
        self._scale = scale
        if quartz is None:
            import Quartz as quartz
        self._quartz = quartz

    def lines_for(self, motion: Motion) -> int:
        """Signed wheel delta in lines. Positive moves content down = scroll up.

        Events fire about 12 times a second during a gesture, so a few lines
        per event is enough.
        """
        lines = max(1, int(round(motion.strength * self._scale)))
        return lines if motion.direction is Direction.TOWARD else -lines

    def handle(self, motion: Motion) -> None:
        q = self._quartz
        ev = q.CGEventCreateScrollWheelEvent(
            None, q.kCGScrollEventUnitLine, 1, self.lines_for(motion))
        q.CGEventPost(q.kCGHIDEventTap, ev)


def accessibility_trusted() -> Optional[bool]:
    """True/False if macOS says this process may post input events.
    None if it cannot be checked (not macOS)."""
    try:
        import ctypes
        import ctypes.util
        path = ctypes.util.find_library("ApplicationServices")
        if not path:
            return None
        lib = ctypes.cdll.LoadLibrary(path)
        lib.AXIsProcessTrusted.restype = ctypes.c_bool
        return bool(lib.AXIsProcessTrusted())
    except (OSError, AttributeError):
        return None
