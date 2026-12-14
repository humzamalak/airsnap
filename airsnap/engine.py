"""One audio block in, one audio block out: the core loop body."""

import sys
import time
import traceback
from typing import Callable, Iterable, List, Optional

import numpy as np

from .detector import DopplerDetector
from .gesture import GestureTracker
from .handlers import MotionHandler
from .limiter import RateLimiter
from .tone import PilotTone


class AirsnapEngine:
    """Joins the tone, detector, gesture tracker, limiter and handlers.

    Has no audio-device code, so it runs the same in tests and live.
    Counts blocks so the app can report whether the pilot is heard.
    """

    ERROR_REPORT_EVERY = 500  # blocks (~21 s) between repeat error reports

    def __init__(self, tone: PilotTone, detector: DopplerDetector,
                 limiter: RateLimiter, handlers: Iterable[MotionHandler],
                 gesture: Optional[GestureTracker] = None,
                 clock: Callable[[], float] = time.monotonic):
        self.tone = tone
        self.gesture = gesture if gesture is not None else GestureTracker(0.0)
        self._clock = clock
        self.detector = detector
        self.limiter = limiter
        self.handlers: List[MotionHandler] = list(handlers)
        self.blocks = 0
        self.blocks_with_pilot = 0
        self.errors = 0

    def process(self, indata: np.ndarray, outdata: np.ndarray) -> None:
        """Fill outdata with the pilot and act on any motion in indata."""
        chunk = self.tone.next_chunk(len(outdata))
        outdata[:] = chunk.reshape(-1, 1)  # same tone on every output channel
        self.blocks += 1
        motion = self.detector.analyze(indata[:, 0])
        if self.detector.pilot_heard:
            self.blocks_with_pilot += 1
        if motion is None:
            return
        now = self._clock()
        if not self.gesture.accept(motion, now):
            return  # return stroke of the current gesture
        if not self.limiter.allow(now):
            return
        for handler in self.handlers:
            try:
                handler.handle(motion)
            except Exception:
                self._record_error()  # one bad handler must not block the rest

    def callback(self, indata, outdata, frames, time_info, status) -> None:
        """sounddevice Stream callback.

        An exception that escapes here makes sounddevice abort the stream,
        so errors are reported once and the stream keeps running.
        """
        if status:
            print(f"[stream: {status}]", file=sys.stderr)
        try:
            self.process(indata, outdata)
        except Exception:
            self._record_error()

    def _record_error(self) -> None:
        """Count an error. Print the first in full, then a count every N."""
        self.errors += 1
        if self.errors == 1:
            traceback.print_exc()
            print("[airsnap: error in audio callback; continuing]", file=sys.stderr)
        elif self.errors % self.ERROR_REPORT_EVERY == 0:
            print(f"[airsnap: {self.errors} callback errors so far]", file=sys.stderr)
