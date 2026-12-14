"""Explicit gesture state machine.

A hand gesture is a stroke plus a return stroke in the other direction.
Without gesture state, the return stroke fires the opposite scroll and
cancels the first one (TLA+ model Gesture.tla, invariant NoReverse).
"""

from enum import Enum
from typing import Optional

from .detector import Direction, Motion


class GestureState(Enum):
    IDLE = "idle"      # no motion for at least `hold` seconds
    ACTIVE = "active"  # inside a gesture; `direction` is its stroke


class GestureTracker:
    """Passes motion in the gesture's own direction; drops the return stroke.

    Transitions (all in accept()):
      IDLE   --motion d-->               ACTIVE(d), pass
      ACTIVE(d) --motion d-->            ACTIVE(d), pass
      ACTIVE(d) --motion -d-->           ACTIVE(d), drop (return stroke)
      ACTIVE(d) --no motion for hold s--> IDLE
    Any motion restarts the hold timer, so a return stroke that follows
    the stroke closely is always dropped. hold = 0 disables the tracker.
    """

    def __init__(self, hold: float):
        self._hold = hold
        self._direction: Optional[Direction] = None
        self._last_motion: Optional[float] = None

    def state(self, now: float) -> GestureState:
        if self._last_motion is None or now - self._last_motion >= self._hold:
            return GestureState.IDLE
        return GestureState.ACTIVE

    @property
    def direction(self) -> Optional[Direction]:
        return self._direction

    def accept(self, motion: Motion, now: float) -> bool:
        """Record a motion. True if it belongs to the current stroke."""
        if self.state(now) is GestureState.IDLE:
            self._direction = motion.direction
        self._last_motion = now
        return motion.direction is self._direction
