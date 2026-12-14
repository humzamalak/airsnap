"""Doppler motion detection on raw microphone frames."""

from dataclasses import dataclass
from enum import IntEnum
from typing import Optional

import numpy as np

from .config import Config


class Direction(IntEnum):
    """Hand direction. TOWARD shifts the reflection up (scroll up);
    AWAY shifts it down (scroll down)."""

    TOWARD = 1
    AWAY = -1


@dataclass(frozen=True)
class Motion:
    """One detected hand motion."""

    direction: Direction
    strength: float  # sideband asymmetry in (threshold, 1]: velocity proxy


class DopplerDetector:
    """Sideband-asymmetry detector.

    Motion shifts reflected energy above (toward) or below (away) the pilot
    peak. Up-vs-down asymmetry is used instead of absolute sideband energy:
    speaker distortion and room reflections give a roughly symmetric
    baseline, so asymmetry cancels it out.

    The only state is `pilot_heard`, the result of the most recent frame's
    pilot check, so the app can warn when the mic does not hear the tone.
    """

    def __init__(self, config: Config):
        self._cfg = config
        self._window = np.hamming(config.fft_size)
        p, skirt, span = config.pilot_bin, config.pilot_skirt, config.sideband_span
        self._up = slice(p + skirt, p + skirt + span)
        self._down = slice(p - skirt - span, p - skirt)
        self._peak = slice(p - 3, p + 4)
        self._noise = slice(*config.noise_band)
        self.pilot_heard = False

    @property
    def pilot_bin(self) -> int:
        return self._cfg.pilot_bin

    def spectrum(self, frame: np.ndarray) -> np.ndarray:
        """Magnitude spectrum of a Hamming-windowed frame."""
        return np.abs(np.fft.rfft(frame * self._window))

    def analyze(self, frame: np.ndarray) -> Optional[Motion]:
        """Return a Motion for a raw mic frame, or None if no motion."""
        cfg = self._cfg
        self.pilot_heard = False
        if len(frame) != cfg.fft_size:
            return None  # wrong block size: cannot analyse
        spec = self.spectrum(frame)
        peak = float(spec[self._peak].max())
        noise = float(np.median(spec[self._noise]))
        if not (np.isfinite(peak) and np.isfinite(noise)):
            return None  # NaN/inf in the input
        if peak < max(noise * cfg.snr_min, 1e-9):
            return None  # pilot not heard
        self.pilot_heard = True

        up = float(spec[self._up].sum())
        down = float(spec[self._down].sum())
        if up + down < cfg.sideband_min * peak:
            return None  # sidebands are only noise
        asym = (up - down) / (up + down + 1e-9)
        if abs(asym) < cfg.asym_threshold:
            return None
        direction = Direction.TOWARD if asym > 0 else Direction.AWAY
        return Motion(direction, abs(asym))
