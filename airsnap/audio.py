"""Audio device access (PortAudio via sounddevice)."""

import time
from typing import Callable

from .config import Config


class DuplexStream:
    """Full-duplex mono stream: plays and records in one callback.

    sounddevice is imported only here, so the rest of the package works
    without PortAudio.
    """

    def __init__(self, config: Config, callback: Callable):
        self._cfg = config
        self._callback = callback

    def run_forever(self) -> None:
        """Start the stream and block until Ctrl-C."""
        import sounddevice as sd
        stream = sd.Stream(
            samplerate=self._cfg.sample_rate, blocksize=self._cfg.fft_size,
            channels=1, dtype="float32", callback=self._callback)
        stream.start()
        try:
            while True:
                time.sleep(0.05)
        except KeyboardInterrupt:
            pass
        finally:
            stream.stop()
            stream.close()

    @staticmethod
    def list_devices() -> str:
        import sounddevice as sd
        return str(sd.query_devices())
