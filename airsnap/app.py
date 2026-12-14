"""Application assembly: builds the parts from a Config."""

import sys

from .audio import DuplexStream
from .config import Config
from .detector import DopplerDetector
from .engine import AirsnapEngine
from .gesture import GestureTracker
from .handlers import ConsoleReporter, QuartzScroller, accessibility_trusted
from .limiter import RateLimiter
from .tone import PilotTone


class HealthCheck:
    """Warns once, from the main thread, if the mic does not hear the pilot."""

    CHECK_AFTER_S = 2.0
    MIN_HEARD_FRACTION = 0.5

    def __init__(self, engine: AirsnapEngine):
        self._engine = engine
        self._done = False

    def tick(self, elapsed: float) -> None:
        if self._done or elapsed < self.CHECK_AFTER_S:
            return
        self._done = True
        e = self._engine
        if e.blocks == 0:
            print("WARNING: no audio blocks received in 2 s. Check that the "
                  "audio devices are free and Microphone permission is given.",
                  file=sys.stderr)
            return
        heard = e.blocks_with_pilot / e.blocks
        if heard < self.MIN_HEARD_FRACTION:
            print(
                f"WARNING: pilot heard in only {heard:.0%} of {e.blocks} blocks. "
                "Check Microphone permission for your terminal, use the built-in "
                "speakers and mic (not Bluetooth), raise volume or try --freq 18500.",
                file=sys.stderr)
        else:
            print(f"Pilot OK (heard in {heard:.0%} of blocks).")


class Airsnap:
    """Top-level app. Builds the engine and runs it on the audio device."""

    def __init__(self, config: Config = Config(), scroll: bool = False,
                 verbose: bool = True):
        self.config = config
        self.scroll = scroll
        handlers = []
        if scroll:
            handlers.append(QuartzScroller(config.scroll_scale))
        if verbose:
            handlers.append(ConsoleReporter())
        self.engine = AirsnapEngine(
            tone=PilotTone(config),
            detector=DopplerDetector(config),
            limiter=RateLimiter(config.min_event_interval),
            handlers=handlers,
            gesture=GestureTracker(config.gesture_hold),
        )
        self.health = HealthCheck(self.engine)

    def run(self) -> None:
        mode = "scrolling" if self.scroll else "readout"
        if self.scroll and accessibility_trusted() is False:
            print("WARNING: no Accessibility permission; scroll events will be "
                  "ignored. Allow your terminal in System Settings > Privacy & "
                  "Security > Accessibility, then restart it.", file=sys.stderr)
        stream = DuplexStream(self.config, self.engine.callback)
        print(f"Airsnap: pilot {self.config.tone_freq / 1000:.2f} kHz, mode={mode}")
        print("Move your hand toward/away from the laptop. Ctrl-C to stop.")
        stream.run_forever(on_tick=self.health.tick)
