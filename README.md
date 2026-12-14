# Airsnap

Camera-free gesture scrolling for macOS using ultrasonic Doppler sensing —
no camera, no extra hardware. The laptop's own speakers emit an inaudible
~19 kHz pilot tone; a hand moving near the microphone Doppler-shifts the
reflection; an FFT pipeline converts the shift into scroll up/down events.

Based on the SoundWave technique (Gupta, Morris, Patel, Tan — Microsoft
Research / UW UbiComp Lab, CHI 2012).

## Status

**Verified live before the object-oriented rebuild (not yet re-run since):** pilot tone playback + mic capture
duplex stream, 19 kHz pilot detected with SNR > 1000, sideband-asymmetry
detector (silence at rest: 0 false events in 3 s), CGEvent scroll posting.
Phase 1–2 committed. Remaining: real-hand tuning session (thresholds
`Config.asym_threshold`, `min_event_interval`, `scroll_scale`), menu-bar app,
optional calibration sweep.

## Requirements

- macOS with built-in speakers + microphone
- Python 3.9+
- `pip install -r requirements.txt` (numpy, sounddevice, and pyobjc-framework-Quartz for `--scroll`)
- Microphone permission for your terminal app (first run prompts)
- For `--scroll`: Accessibility permission for your terminal app (System Settings → Privacy & Security → Accessibility)
- Built-in speakers and mic as the default audio devices (Bluetooth headset mics sample too low to hear the 19 kHz tone)

## Usage

```bash
python -m airsnap                 # 19 kHz pilot, live motion readout
python -m airsnap --freq 18500    # if speakers roll off too high
python -m airsnap --scroll        # also post real scroll events
python -m airsnap --list-devices  # inspect audio devices
python -m pytest test_airsnap.py  # tests (no audio hardware needed)
```

The pilot is snapped to the nearest FFT bin centre (19 kHz → 19 007.8 Hz),
so the tone loops without clicks and does not leak into the sidebands.

Move your hand toward the laptop → `TOWARD (scroll up)`;
away → `AWAY (scroll down)`. Strength is the sideband asymmetry, 0.5–1.0
(velocity proxy). Each event scrolls 1–3 lines (`Config.scroll_scale`).
The return stroke of a gesture is ignored: after a stroke, motion in the
other direction is dropped until 0.25 s of no motion (`Config.gesture_hold`).

`--freq` must be 17000–22000 Hz and `--gain` must be in (0, 1].
Every 2 s the app checks that the mic hears the tone. It prints `Pilot OK`
or a warning when this changes (for example, headphones plugged in). With `--scroll` it warns if Accessibility permission is missing.

## Code structure

`airsnap/` is a package. Each class has one job; `Airsnap` joins them.

| Class | File | Job |
|---|---|---|
| `Config` | `config.py` | Immutable tuning values; derives `bin_hz`, `pilot_bin`, `tone_freq` |
| `PilotTone` | `tone.py` | Looping, click-free pilot sine buffer |
| `DopplerDetector` | `detector.py` | Frame in → `Motion(direction, strength)` or `None` |
| `GestureTracker` | `gesture.py` | Explicit IDLE/ACTIVE gesture state; drops the return stroke |
| `RateLimiter` | `limiter.py` | At most one event per interval |
| `ConsoleReporter`, `QuartzScroller` | `handlers.py` | Act on a `Motion` (print / post scroll) |
| `AirsnapEngine` | `engine.py` | One audio block: write tone, detect, rate-limit, dispatch |
| `DuplexStream` | `audio.py` | sounddevice stream (only module that touches audio hardware) |
| `Airsnap` | `app.py` | Builds the parts from a `Config` and runs them |

Add a new output (for example a menu-bar indicator) by writing a class with
`handle(motion)` and passing it to `AirsnapEngine`.

## Science in one paragraph

A stationary speaker emits a continuous tone at ~19 kHz (inaudible to most
adults). Sound reflects off your hand; motion shifts the reflected frequency
by the Doppler formula Δf ≈ 2·f·v/c (v = hand speed, c = speed of sound —
a 0.4 m/s hand at 19 kHz shifts ~44 Hz). The microphone is sampled at
48 kHz; 2048-point Hamming-windowed FFTs (~21.5 Hz/bin) reveal the pilot
peak. Bandwidth spreading ≥ 4 bins around the peak is a motion event; the
side of the peak (higher/lower frequency) gives direction — toward/away.
