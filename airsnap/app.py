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
    """Checks, from the main thread, that the mic hears the pilot.

    Every CHECK_EVERY_S seconds it looks at the blocks of that window and
    sets the state to OK, NO_PILOT or NO_AUDIO. It prints only when the
    state changes, so a pilot lost mid-run (headphones plugged in, mic
    taken by another app) is reported, and its return too.
    """

    CHECK_EVERY_S = 2.0
    MIN_HEARD_FRACTION = 0.5

    def __init__(self, engine: AirsnapEngine):
        self._engine = engine
        self._next_check = self.CHECK_EVERY_S
        self._blocks = 0
        self._heard = 0
        self.state = "UNKNOWN"

    def tick(self, elapsed: float) -> None:
        if elapsed < self._next_check:
            return
        self._next_check = elapsed + self.CHECK_EVERY_S
        e = self._engine
        blocks, heard = e.blocks - self._blocks, e.blocks_with_pilot - self._heard
        self._blocks, self._heard = e.blocks, e.blocks_with_pilot
        if blocks == 0:
            new = "NO_AUDIO"
        elif heard / blocks < self.MIN_HEARD_FRACTION:
            new = "NO_PILOT"
        else:
            new = "OK"
        if new == self.state:
            return
        self.state = new
        if new == "NO_AUDIO":
            print("WARNING: no audio blocks received. Check that the audio "
                  "devices are free and Microphone permission is given.",
                  file=sys.stderr)
        elif new == "NO_PILOT":
            print(
                f"WARNING: pilot heard in only {heard / blocks:.0%} of {blocks} blocks. "
                "Check Microphone permission for your terminal, use the built-in "
                "speakers and mic (not Bluetooth), raise volume or try --freq 18500.",
                file=sys.stderr)
        else:
            print(f"Pilot OK (heard in {heard / blocks:.0%} of blocks).")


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
