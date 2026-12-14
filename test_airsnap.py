"""Tests for Airsnap: synthetic Doppler frames through the real detector.

Run: python -m pytest test_airsnap.py   (or: python test_airsnap.py)
No audio hardware or PortAudio needed.
"""
import numpy as np

import airsnap

FP = airsnap.PILOT_BIN * airsnap.BIN_HZ
T = np.arange(airsnap.FFT_SIZE) / airsnap.SAMPLE_RATE
RNG = np.random.default_rng(7)


def synth_frame(lo=0, hi=0, amp=0.25):
    """Raw mic frame: pilot tone + band-limited reflection [lo,hi] bins off."""
    frame = 0.5 * np.sin(2 * np.pi * FP * T)
    if lo or hi:
        for f in np.linspace(FP + lo * airsnap.BIN_HZ,
                             FP + hi * airsnap.BIN_HZ, 12):
            frame += amp * np.sin(2 * np.pi * f * T + RNG.uniform(0, 2 * np.pi))
    return frame.astype(np.float32)


def test_pilot_bin():
    assert airsnap.PILOT_BIN == 811
    assert abs(airsnap.BIN_HZ - 23.4375) < 0.01


def test_silence():
    d = airsnap.DopplerDetector()
    assert d.analyze(np.zeros(airsnap.FFT_SIZE)) == (0, 0.0)


def test_no_motion():
    d = airsnap.DopplerDetector()
    direction, _ = d.analyze(synth_frame())
    assert direction == 0, "pure pilot + noise reflection should not fire"


def test_toward():
    d = airsnap.DopplerDetector()
    direction, strength = d.analyze(synth_frame(4, 10))
    assert direction == 1, f"toward should be +1, got {direction} ({strength})"
    assert strength > airsnap.ASYM_THRESHOLD


def test_away():
    d = airsnap.DopplerDetector()
    direction, strength = d.analyze(synth_frame(-10, -4))
    assert direction == -1, f"away should be -1, got {direction} ({strength})"


def test_tone_loops_seamlessly():
    """Tone buffer must hold whole cycles, or every loop clicks."""
    app = airsnap.Airsnap(verbose=False)
    tone = app.tone.astype(np.float64)
    step = np.diff(tone).std()
    assert abs(tone[0] - tone[-1]) < 2 * step * 1.5


def test_rest_no_bias():
    """The played tone alone (as the mic hears it) must give ~0 asymmetry."""
    app = airsnap.Airsnap(verbose=False)
    d = app.detector
    sig = np.tile(app.tone, 8)
    p = d.pilot_bin
    for off in (0, 333, 1001, 4000):
        f = sig[off:off + airsnap.FFT_SIZE]
        spec = np.abs(np.fft.rfft(f * airsnap.window))
        up = spec[p + 3:p + 15].sum()
        dn = spec[p - 15:p - 3].sum()
        peak = spec[p]
        assert (up + dn) / peak < 0.01, "pilot leaks into sidebands"
        assert d.analyze(f)[0] == 0


def test_duplex_label_toward():
    """Higher-frequency reflection (hand toward) must print TOWARD."""
    import contextlib, io
    app = airsnap.Airsnap(verbose=True)
    buf = io.StringIO()
    out = np.zeros((airsnap.FFT_SIZE, 1), np.float32)
    with contextlib.redirect_stdout(buf):
        app._duplex(synth_frame(4, 10).reshape(-1, 1), out,
                    airsnap.FFT_SIZE, None, None)
    assert "TOWARD" in buf.getvalue()
    assert np.abs(out).max() > 0, "pilot tone must be written to output"


def test_event_ratelimit():
    d = airsnap.DopplerDetector()
    assert d.event(0.5, now=1.0) is True
    assert d.event(0.5, now=1.03) is False
    assert d.event(0.5, now=1.20) is True


if __name__ == "__main__":
    for fn in [test_pilot_bin, test_silence, test_no_motion,
               test_toward, test_away, test_tone_loops_seamlessly,
               test_rest_no_bias, test_duplex_label_toward,
               test_event_ratelimit]:
        fn()
        print(f"PASSED {fn.__name__}")
