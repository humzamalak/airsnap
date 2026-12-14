"""Continuous pilot tone source."""

import numpy as np

from .config import Config


class PilotTone:
    """A looping sine buffer at the pilot bin's centre frequency.

    The buffer is exactly fft_size samples and holds whole cycles, so
    successive chunks join without a click.
    """

    def __init__(self, config: Config):
        n = np.arange(config.fft_size)
        phase = 2 * np.pi * config.tone_freq * n / config.sample_rate
        self._buffer = (config.gain * np.sin(phase)).astype(np.float32)
        self._pos = 0

    @property
    def buffer(self) -> np.ndarray:
        """One full period of the looping buffer (read-only copy)."""
        return self._buffer.copy()

    def next_chunk(self, n: int) -> np.ndarray:
        """Return the next n samples and advance the play position."""
        idx = (self._pos + np.arange(n)) % len(self._buffer)
        self._pos = (self._pos + n) % len(self._buffer)
        return self._buffer[idx]
