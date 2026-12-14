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


class FakeQuartz:
    kCGScrollEventUnitLine = "line"
    kCGHIDEventTap = "tap"

    def __init__(self):
        self.posted = []

    def CGEventCreateScrollWheelEvent(self, src, unit, count, delta):
        return (unit, count, delta)

    def CGEventPost(self, tap, ev):
        self.posted.append(ev)


def test_scroll_sign_and_size():
    """TOWARD = scroll up = positive wheel delta; a few lines per event."""
    s = QuartzScroller(CFG.scroll_scale, quartz=FakeQuartz())
    assert s.lines_for(Motion(Direction.TOWARD, 1.0)) == 3
    assert s.lines_for(Motion(Direction.AWAY, 0.5)) == -2
    assert s.lines_for(Motion(Direction.AWAY, 0.0)) == -1


def test_scroll_posts_event():
    q = FakeQuartz()
    QuartzScroller(CFG.scroll_scale, quartz=q).handle(Motion(Direction.TOWARD, 0.9))
    assert q.posted == [("line", 1, 3)]


def test_scroll_rate_is_sane():
    """Worst case: event every block at max strength. Keep under 100 lines/s."""
    s = QuartzScroller(CFG.scroll_scale, quartz=FakeQuartz())
    blocks_per_s = CFG.sample_rate / CFG.fft_size
    events_per_s = min(blocks_per_s, 1 / CFG.min_event_interval)
    assert events_per_s * s.lines_for(Motion(Direction.TOWARD, 1.0)) < 100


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


# ---------- Robustness (adversarial review) ----------

@pytest.mark.parametrize("freq", [0, -1000, 50, 300, 5000, 16999, 22001, 24000, 30000])
def test_config_rejects_bad_freq(freq):
    with pytest.raises(ValueError):
        Config(pilot_freq=freq)


@pytest.mark.parametrize("gain", [0, -0.1, 1.5])
def test_config_rejects_bad_gain(gain):
    with pytest.raises(ValueError):
        Config(gain=gain)


@pytest.mark.parametrize("freq", [17000, 18500, 19000, 21000, 22000])
def test_valid_freqs_detect_both_directions(freq):
    c = Config(pilot_freq=freq)
    d = DopplerDetector(c)
    t = np.arange(c.fft_size) / c.sample_rate
    for lo, hi, want in ((4, 10, Direction.TOWARD), (-10, -4, Direction.AWAY)):
        f = 0.5 * np.sin(2 * np.pi * c.tone_freq * t)
        for fr in np.linspace(c.tone_freq + lo * c.bin_hz, c.tone_freq + hi * c.bin_hz, 12):
            f = f + 0.25 * np.sin(2 * np.pi * fr * t + fr)
        m = d.analyze(f)
        assert m is not None and m.direction is want


def test_nan_input_is_ignored():
    assert DopplerDetector(CFG).analyze(np.full(CFG.fft_size, np.nan)) is None


def test_wrong_block_size_is_ignored():
    assert DopplerDetector(CFG).analyze(np.zeros(1024)) is None


def test_callback_survives_handler_error(capsys):
    """An exception must not escape: sounddevice would abort the stream."""
    class Boom:
        def handle(self, motion):
            raise RuntimeError("boom")
    eng = make_engine([Boom()])
    out = np.zeros((CFG.fft_size, 1), np.float32)
    for _ in range(3):
        eng.callback(synth_frame(4, 10).reshape(-1, 1), out, CFG.fft_size, None, None)
    assert eng.errors == 3
    assert capsys.readouterr().err.count("error in audio callback") == 1  # reported once
    assert np.abs(out).max() > 0  # tone still written


def test_stereo_output_gets_tone_on_both_channels():
    eng = make_engine([])
    out = np.zeros((CFG.fft_size, 2), np.float32)
    eng.process(synth_frame().reshape(-1, 1), out)
    np.testing.assert_array_equal(out[:, 0], out[:, 1])
    assert np.abs(out).max() > 0


def test_pilot_counters():
    eng = make_engine([])
    out = np.zeros((CFG.fft_size, 1), np.float32)
    eng.process(synth_frame().reshape(-1, 1), out)
    eng.process(np.zeros((CFG.fft_size, 1), np.float32), out)
    assert (eng.blocks, eng.blocks_with_pilot) == (2, 1)


def test_health_check_warns_when_pilot_missing(capsys):
    from airsnap.app import HealthCheck
    eng = make_engine([])
    out = np.zeros((CFG.fft_size, 1), np.float32)
    for _ in range(10):
        eng.process(np.zeros((CFG.fft_size, 1), np.float32), out)
    h = HealthCheck(eng)
    h.tick(0.5)
    assert capsys.readouterr().err == ""
    h.tick(2.5)
    h.tick(3.0)
    assert capsys.readouterr().err.count("WARNING") == 1


# ---------- CLI ----------

def test_cli_defaults_match_config():
    args = build_parser().parse_args([])
    assert args.freq == CFG.pilot_freq and args.gain == CFG.gain
    assert args.scroll is False


def test_cli_rejects_bad_freq():
    from airsnap.cli import main
    with pytest.raises(SystemExit):
        main(["--freq", "30000"])


# ---------- Audio stream (fake sounddevice) ----------

class FakePortAudioError(Exception):
    pass


class FakeStream:
    def __init__(self, active_ticks, **kw):
        self.kw, self._ticks, self.closed = kw, active_ticks, False

    def start(self):
        pass

    @property
    def active(self):
        self._ticks -= 1
        return self._ticks >= 0

    def stop(self):
        pass

    def close(self):
        self.closed = True


def test_run_forever_exits_when_stream_dies(monkeypatch):
    """A stream aborted by PortAudio must not leave the app hanging silently."""
    import sys
    import types
    from airsnap.audio import DuplexStream
    made = []
    fake = types.SimpleNamespace(
        Stream=lambda **kw: made.append(FakeStream(2, **kw)) or made[-1],
        query_devices=lambda kind=None: {"max_output_channels": 2},
        PortAudioError=FakePortAudioError)
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    monkeypatch.setattr("time.sleep", lambda s: None)
    ticks = []
    with pytest.raises(RuntimeError, match="stopped unexpectedly"):
        DuplexStream(CFG, lambda *a: None).run_forever(on_tick=ticks.append)
    assert made[0].closed and len(ticks) == 2
    assert made[0].kw["channels"] == (1, 2)


# ---------- State-machine audit ----------

from airsnap import GestureState, GestureTracker  # noqa: E402

TOWARD = Motion(Direction.TOWARD, 0.8)
AWAY = Motion(Direction.AWAY, 0.8)
BLOCK = CFG.fft_size / CFG.sample_rate  # ~43 ms


def run_gesture(frames, hold):
    """Feed frames (Direction or None) one block apart; return scroll signs."""
    t = [0.0]
    rec = Recorder()
    eng = AirsnapEngine(PilotTone(CFG), DopplerDetector(CFG),
                        RateLimiter(CFG.min_event_interval), [rec],
                        gesture=GestureTracker(hold), clock=lambda: t[0])
    out = np.zeros((CFG.fft_size, 1), np.float32)
    for f in frames:
        frame = {None: synth_frame(), Direction.TOWARD: synth_frame(4, 10),
                 Direction.AWAY: synth_frame(-10, -4)}[f]
        eng.process(frame.reshape(-1, 1), out)
        t[0] += BLOCK
    return [int(m.direction) for m in rec.seen]


STROKE_AND_RETURN = [Direction.TOWARD] * 4 + [None] + [Direction.AWAY] * 4 + [None] * 3


def test_return_stroke_cancels_without_tracker():
    """Audit bug 1 (TLC trace Gesture.tla, Fixed=FALSE): old behaviour."""
    signs = run_gesture(STROKE_AND_RETURN, hold=0.0)
    assert 1 in signs and -1 in signs


def test_return_stroke_is_dropped_with_tracker():
    signs = run_gesture(STROKE_AND_RETURN, hold=CFG.gesture_hold)
    assert signs and set(signs) == {1}


def test_away_gesture_return_is_dropped():
    frames = [Direction.AWAY] * 4 + [Direction.TOWARD] * 4
    assert set(run_gesture(frames, hold=CFG.gesture_hold)) == {-1}


def test_new_gesture_after_quiet_can_reverse():
    quiet = [None] * (int(CFG.gesture_hold / BLOCK) + 2)
    frames = [Direction.TOWARD] * 3 + quiet + [Direction.AWAY] * 3
    signs = run_gesture(frames, hold=CFG.gesture_hold)
    assert signs[0] == 1 and signs[-1] == -1


def test_gesture_tracker_transitions():
    g = GestureTracker(0.25)
    assert g.state(0.0) is GestureState.IDLE
    assert g.accept(TOWARD, 0.0) and g.state(0.1) is GestureState.ACTIVE
    assert g.accept(TOWARD, 0.1)
    assert not g.accept(AWAY, 0.2)           # return stroke dropped
    assert not g.accept(AWAY, 0.4)           # still inside hold: dropped
    assert g.state(0.66) is GestureState.IDLE
    assert g.accept(AWAY, 0.7) and g.direction is Direction.AWAY


def test_config_rejects_negative_hold():
    with pytest.raises(ValueError):
        Config(gesture_hold=-1)


class FailingStartStream(FakeStream):
    def start(self):
        raise RuntimeError("device busy")


def test_stream_closed_when_start_fails(monkeypatch):
    """Audit bug 2 (TLC trace Stream.tla, Fixed=FALSE)."""
    import sys
    import types
    from airsnap.audio import DuplexStream
    made = []
    fake = types.SimpleNamespace(
        Stream=lambda **kw: made.append(FailingStartStream(1, **kw)) or made[-1],
        query_devices=lambda kind=None: {"max_output_channels": 2},
        PortAudioError=FakePortAudioError)
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    with pytest.raises(RuntimeError, match="device busy"):
        DuplexStream(CFG, lambda *a: None).run_forever()
    assert made[0].closed


def test_health_check_warns_when_no_blocks(capsys):
    from airsnap.app import HealthCheck
    HealthCheck(make_engine([])).tick(2.5)
    assert "no audio blocks" in capsys.readouterr().err


def test_repeated_callback_errors_are_reported_again(capsys):
    class Boom:
        def handle(self, motion):
            raise RuntimeError("boom")
    eng = make_engine([Boom()])
    eng.ERROR_REPORT_EVERY = 3
    out = np.zeros((CFG.fft_size, 1), np.float32)
    for _ in range(6):
        eng.callback(synth_frame(4, 10).reshape(-1, 1), out, CFG.fft_size, None, None)
    err = capsys.readouterr().err
    assert "3 callback errors" in err and "6 callback errors" in err


# ---------- Remaining items ("fix all") ----------

def test_one_failing_handler_does_not_block_others(capsys):
    class Boom:
        def handle(self, motion):
            raise RuntimeError("boom")
    rec = Recorder()
    eng = make_engine([Boom(), rec])
    out = np.zeros((CFG.fft_size, 1), np.float32)
    eng.callback(synth_frame(4, 10).reshape(-1, 1), out, CFG.fft_size, None, None)
    assert len(rec.seen) == 1 and eng.errors == 1


def fake_sd(stream_factory):
    import types
    return types.SimpleNamespace(
        Stream=stream_factory,
        query_devices=lambda kind=None: {"max_output_channels": 2},
        PortAudioError=FakePortAudioError)


def test_device_open_error_is_friendly(monkeypatch):
    import sys
    from airsnap.audio import AudioError, DuplexStream

    def bad_stream(**kw):
        raise FakePortAudioError("Invalid sample rate [PaErrorCode -9997]")
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd(bad_stream))
    with pytest.raises(AudioError, match="cannot open audio devices at 48000 Hz"):
        DuplexStream(CFG, lambda *a: None).run_forever()


def test_cli_exits_1_with_message_on_audio_error(monkeypatch, capsys):
    import sys
    from airsnap.cli import main

    def bad_stream(**kw):
        raise FakePortAudioError("Invalid sample rate")
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd(bad_stream))
    assert main([]) == 1
    err = capsys.readouterr().err
    assert "cannot open audio devices" in err and "Traceback" not in err


def test_cli_exits_1_when_quartz_missing(monkeypatch, capsys):
    import sys
    from airsnap.cli import main
    monkeypatch.setitem(sys.modules, "Quartz", None)  # import raises ImportError
    assert main(["--scroll"]) == 1
    assert "pip install -r requirements.txt" in capsys.readouterr().err


def test_health_check_reports_pilot_lost_and_back(capsys):
    from airsnap.app import HealthCheck
    eng = make_engine([])
    h = HealthCheck(eng)
    out = np.zeros((CFG.fft_size, 1), np.float32)

    def window(frame, n=10):
        for _ in range(n):
            eng.process(frame.reshape(-1, 1), out)

    window(synth_frame()); h.tick(2.0)
    assert h.state == "OK"
    window(synth_frame()); h.tick(4.0)                   # no change: silent
    window(np.zeros(CFG.fft_size, np.float32)); h.tick(6.0)
    assert h.state == "NO_PILOT"
    h.tick(8.0)                                          # no blocks at all
    assert h.state == "NO_AUDIO"
    window(synth_frame()); h.tick(10.0)
    assert h.state == "OK"
    o = capsys.readouterr()
    assert o.out.count("Pilot OK") == 2
    assert o.err.count("WARNING") == 2
