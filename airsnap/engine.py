"""One audio block in, one audio block out: the core loop body."""

import sys
import traceback
from typing import Iterable, List

import numpy as np

from .detector import DopplerDetector
from .handlers import MotionHandler
from .limiter import RateLimiter
from .tone import PilotTone


class AirsnapEngine:
    """Joins the tone, detector, limiter and handlers.

    Has no audio-device code, so it runs the same in tests and live.
    Counts blocks so the app can report whether the pilot is heard.
    """

    def __init__(self, tone: PilotTone, detector: DopplerDetector,
                 limiter: RateLimiter, handlers: Iterable[MotionHandler]):
        self.tone = tone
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
        if motion is None or not self.limiter.allow():
            return
        for handler in self.handlers:
            handler.handle(motion)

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
            self.errors += 1
            if self.errors == 1:
                traceback.print_exc()
                print("[airsnap: error in audio callback; continuing]", file=sys.stderr)
