"""One audio block in, one audio block out: the core loop body."""

import sys
from typing import Iterable, List

import numpy as np

from .detector import DopplerDetector
from .handlers import MotionHandler
from .limiter import RateLimiter
from .tone import PilotTone


class AirsnapEngine:
    """Joins the tone, detector, limiter and handlers.

    Has no audio-device code, so it runs the same in tests and live.
    """

    def __init__(self, tone: PilotTone, detector: DopplerDetector,
                 limiter: RateLimiter, handlers: Iterable[MotionHandler]):
        self.tone = tone
        self.detector = detector
        self.limiter = limiter
        self.handlers: List[MotionHandler] = list(handlers)

    def process(self, indata: np.ndarray, outdata: np.ndarray) -> None:
        """Fill outdata with the pilot and act on any motion in indata."""
        outdata[:] = self.tone.next_chunk(len(outdata)).reshape(-1, 1)
        motion = self.detector.analyze(indata[:, 0])
        if motion is None or not self.limiter.allow():
            return
        for handler in self.handlers:
            handler.handle(motion)

    def callback(self, indata, outdata, frames, time_info, status) -> None:
        """sounddevice Stream callback signature."""
        if status:
            print(f"[stream: {status}]", file=sys.stderr)
        self.process(indata, outdata)
