"""Tests for Airsnap: synthetic Doppler frames through the real classes.

Run: python -m pytest test_airsnap.py
No audio hardware, PortAudio or Quartz needed.
"""
import io

import numpy as np
import pytest

from airsnap import (AirsnapEngine, Config, ConsoleReporter, Direction,
                     DopplerDetector, Motion, PilotTone, QuartzScroller,
                     RateLimiter)
from airsnap.cli import build_parser

CFG = Config()
FP = CFG.tone_freq
T = np.arange(CFG.fft_size) / CFG.sample_rate


def synth_frame(lo=0, hi=0, amp=0.25, seed=7):
    """Raw mic frame: pilot tone + band-limited reflection [lo,hi] bins off."""
    rng = np.random.default_rng(seed)
    frame = 0.5 * np.sin(2 * np.pi * FP * T)
    if lo or hi:
        for f in np.linspace(FP + lo * CFG.bin_hz, FP + hi * CFG.bin_hz, 12):
            frame += amp * np.sin(2 * np.pi * f * T + rng.uniform(0, 2 * np.pi))
    return frame.astype(np.float32)


class Recorder:
    """Test handler: stores every motion it gets."""

    def __init__(self):
        self.seen = []

    def handle(self, motion):
        self.seen.append(motion)


def make_engine(handlers, interval=0.0):
    return AirsnapEngine(PilotTone(CFG), DopplerDetector(CFG),
                         RateLimiter(interval), handlers)


# ---------- Config ----------

def test_pilot_bin():
    assert CFG.pilot_bin == 811
    assert abs(CFG.bin_hz - 23.4375) < 1e-9
    assert abs(CFG.tone_freq - 19007.8125) < 1e-6


def test_config_is_immutable():
    with pytest.raises(Exception):
        CFG.gain = 1.0


def test_config_snaps_custom_freq():
    c = Config(pilot_freq=18500)
    assert c.pilot_bin == round(18500 / c.bin_hz)
    assert c.tone_freq == c.pilot_bin * c.bin_hz


# ---------- Detector ----------

def test_silence():
    assert DopplerDetector(CFG).analyze(np.zeros(CFG.fft_size)) is None


def test_no_motion():
    assert DopplerDetector(CFG).analyze(synth_frame()) is None


def test_toward():
    m = DopplerDetector(CFG).analyze(synth_frame(4, 10))
    assert m is not None and m.direction is Direction.TOWARD
    assert m.strength > CFG.asym_threshold


def test_away():
    m = DopplerDetector(CFG).analyze(synth_frame(-10, -4))
    assert m is not None and m.direction is Direction.AWAY


def test_direction_values_match_old_api():
    assert int(Direction.TOWARD) == 1 and int(Direction.AWAY) == -1


# ---------- Tone ----------

def test_tone_loops_seamlessly():
    """Tone buffer must hold whole cycles, or every loop clicks."""
    tone = PilotTone(CFG).buffer.astype(np.float64)
    step = np.diff(tone).std()
    assert abs(tone[0] - tone[-1]) < 2 * step * 1.5


def test_tone_chunks_are_continuous():
    """Odd chunk sizes must give the same stream as the plain buffer loop."""
    t = PilotTone(CFG)
    got = np.concatenate([t.next_chunk(n) for n in (500, 1700, 3000, 993)])
    want = np.tile(t.buffer, 4)[:len(got)]
    np.testing.assert_array_equal(got, want)


def test_rest_no_bias():
    """The played tone alone (as the mic hears it) must give ~0 asymmetry."""
    d = DopplerDetector(CFG)
    sig = np.tile(PilotTone(CFG).buffer, 8)
    p = CFG.pilot_bin
    for off in (0, 333, 1001, 4000):
        f = sig[off:off + CFG.fft_size]
        spec = d.spectrum(f)
        up = spec[p + 3:p + 15].sum()
        dn = spec[p - 15:p - 3].sum()
        assert (up + dn) / spec[p] < 0.01, "pilot leaks into sidebands"
        assert d.analyze(f) is None


# ---------- Rate limiter ----------

def test_event_ratelimit():
    r = RateLimiter(CFG.min_event_interval)
    assert r.allow(now=1.0) is True
    assert r.allow(now=1.03) is False
    assert r.allow(now=1.20) is True


def test_ratelimit_first_event_at_time_zero():
    assert RateLimiter(0.06, clock=lambda: 0.0).allow() is True


# ---------- Handlers ----------

def test_console_labels():
    buf = io.StringIO()
    r = ConsoleReporter(buf)
    r.handle(Motion(Direction.TOWARD, 0.7))
    r.handle(Motion(Direction.AWAY, 0.6))
    lines = buf.getvalue().splitlines()
    assert lines[0].startswith("TOWARD") and "0.70" in lines[0]
    assert lines[1].startswith("AWAY")


def test_scroll_sign():
    """TOWARD = scroll up = positive CGEvent wheel delta."""
    s = QuartzScroller(CFG.scroll_scale)
    assert s.lines_for(Motion(Direction.TOWARD, 0.5)) == 40
    assert s.lines_for(Motion(Direction.AWAY, 0.5)) == -40
    assert s.lines_for(Motion(Direction.AWAY, 0.0)) == -1


# ---------- Engine ----------

def test_engine_toward_end_to_end():
    """Higher-frequency reflection (hand toward) reaches every handler."""
    rec, buf = Recorder(), io.StringIO()
    eng = make_engine([rec, ConsoleReporter(buf)])
    out = np.zeros((CFG.fft_size, 1), np.float32)
    eng.process(synth_frame(4, 10).reshape(-1, 1), out)
    assert [m.direction for m in rec.seen] == [Direction.TOWARD]
    assert "TOWARD" in buf.getvalue()
    assert np.abs(out).max() > 0, "pilot tone must be written to output"


def test_engine_still_plays_tone_when_no_motion():
    rec = Recorder()
    eng = make_engine([rec])
    out = np.zeros((CFG.fft_size, 1), np.float32)
    eng.callback(synth_frame().reshape(-1, 1), out, CFG.fft_size, None, None)
    assert rec.seen == []
    assert np.abs(out).max() > 0


def test_engine_respects_rate_limit():
    rec = Recorder()
    eng = make_engine([rec], interval=10.0)
    out = np.zeros((CFG.fft_size, 1), np.float32)
    for _ in range(3):
        eng.process(synth_frame(4, 10).reshape(-1, 1), out)
    assert len(rec.seen) == 1


# ---------- CLI ----------

def test_cli_defaults_match_config():
    args = build_parser().parse_args([])
    assert args.freq == CFG.pilot_freq and args.gain == CFG.gain
    assert args.scroll is False
