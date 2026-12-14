"""Tuning values for Airsnap, in one immutable object."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    """All tuning values. Derived values are properties, so they can never
    go out of step with the values they come from."""

    pilot_freq: float = 19000.0       # requested pilot (Hz); snapped to a bin
    sample_rate: int = 48000
    fft_size: int = 2048
    gain: float = 0.3                 # pilot output amplitude
    pilot_skirt: int = 3              # bins either side of pilot to skip
    sideband_span: int = 12           # bins of sideband to integrate
    sideband_min: float = 0.02        # (up+down)/peak floor: ignore noise-only frames
    asym_threshold: float = 0.5       # |asymmetry| to fire
    snr_min: float = 20.0             # pilot must exceed noise floor
    min_event_interval: float = 0.06  # s between motion events
    scroll_scale: float = 2.0         # scroll lines per unit strength

    @property
    def bin_hz(self) -> float:
        """Width of one FFT bin (23.4375 Hz at the defaults)."""
        return self.sample_rate / self.fft_size

    @property
    def pilot_bin(self) -> int:
        """Nearest FFT bin to the requested pilot (811 at the defaults).

        The tone is played exactly at that bin's centre, so (a) the pilot
        does not leak unevenly into one sideband and (b) the fft_size-sample
        tone buffer holds a whole number of cycles and loops without a click.
        """
        return int(round(self.pilot_freq / self.bin_hz))

    @property
    def tone_freq(self) -> float:
        """Frequency actually played: the pilot bin's centre (19007.8 Hz)."""
        return self.pilot_bin * self.bin_hz
