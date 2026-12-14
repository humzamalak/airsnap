"""Audio device access (PortAudio via sounddevice)."""

import time
from typing import Callable, Optional

from .config import Config


class DuplexStream:
    """Full-duplex stream: mono input, pilot on up to 2 output channels.

    sounddevice is imported only here, so the rest of the package works
    without PortAudio.
    """

    def __init__(self, config: Config, callback: Callable):
        self._cfg = config
        self._callback = callback

    @staticmethod
    def _output_channels(sd) -> int:
        """Both speakers on a stereo device; 1 on a mono device."""
        try:
            return max(1, min(2, int(sd.query_devices(kind="output")["max_output_channels"])))
        except Exception:
            return 1

    def run_forever(self, on_tick: Optional[Callable[[float], None]] = None) -> None:
        """Start the stream and block until Ctrl-C or the stream stops.

        on_tick(elapsed_seconds) is called about every 50 ms from the main
        thread, for status checks that must not run in the audio callback.
        """
        import sounddevice as sd
        stream = sd.Stream(
            samplerate=self._cfg.sample_rate, blocksize=self._cfg.fft_size,
            channels=(1, self._output_channels(sd)), dtype="float32",
            callback=self._callback)
        try:
            stream.start()
            start = time.monotonic()
            while stream.active:
                time.sleep(0.05)
                if on_tick is not None:
                    on_tick(time.monotonic() - start)
            raise RuntimeError("audio stream stopped unexpectedly")
        except KeyboardInterrupt:
            pass
        finally:
            stream.stop()
            stream.close()

    @staticmethod
    def list_devices() -> str:
        import sounddevice as sd
        return str(sd.query_devices())
