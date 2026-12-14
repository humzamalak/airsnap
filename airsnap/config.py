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
    gesture_hold: float = 0.25        # s of quiet that ends a gesture (0 = off)
    scroll_scale: float = 3.0         # scroll lines per event at strength 1.0
    noise_band: tuple = (100, 700)    # bins used to estimate the noise floor

    # Pilot must be inaudible and inside the speaker/mic band.
    MIN_PILOT_HZ = 17000.0
    MAX_PILOT_HZ = 22000.0

    def __post_init__(self):
        if not self.MIN_PILOT_HZ <= self.pilot_freq <= self.MAX_PILOT_HZ:
            raise ValueError(
                f"pilot_freq {self.pilot_freq:g} Hz is outside "
                f"{self.MIN_PILOT_HZ:g}-{self.MAX_PILOT_HZ:g} Hz")
        if self.gesture_hold < 0:
            raise ValueError("gesture_hold must be >= 0")
        if not 0.0 < self.gain <= 1.0:
            raise ValueError(f"gain {self.gain:g} must be in (0, 1]")
        lo_edge = self.pilot_bin - self.pilot_skirt - self.sideband_span
        hi_edge = self.pilot_bin + self.pilot_skirt + self.sideband_span
        if lo_edge <= self.noise_band[1] or hi_edge > self.fft_size // 2:
            raise ValueError(
                "sidebands overlap the noise band or pass Nyquist; "
                "change pilot_freq, fft_size or sideband_span")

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
