"""Application assembly: builds the parts from a Config."""

from .audio import DuplexStream
from .config import Config
from .detector import DopplerDetector
from .engine import AirsnapEngine
from .handlers import ConsoleReporter, QuartzScroller
from .limiter import RateLimiter
from .tone import PilotTone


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
        )

    def run(self) -> None:
        mode = "scrolling" if self.scroll else "readout"
        stream = DuplexStream(self.config, self.engine.callback)
        print(f"Airsnap: pilot {self.config.tone_freq / 1000:.2f} kHz, mode={mode}")
        print("Move your hand toward/away from the laptop. Ctrl-C to stop.")
        stream.run_forever()
