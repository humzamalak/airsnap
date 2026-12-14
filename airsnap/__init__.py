"""Airsnap: camera-free scroll control via ultrasonic Doppler sensing.

Plays an inaudible ~19 kHz pilot tone through the speakers; hand motion near
the laptop Doppler-shifts the reflection picked up by the microphone. FFT
sideband-asymmetry analysis turns the shift into directional motion events,
which scroll the page up/down.

Technique based on SoundWave (Gupta, Morris, Patel, Tan — CHI 2012).

Run: python -m airsnap [--scroll] [--freq HZ] [--gain G] [--list-devices]
"""

from .app import Airsnap
from .config import Config
from .detector import Direction, DopplerDetector, Motion
from .engine import AirsnapEngine
from .gesture import GestureState, GestureTracker
from .handlers import ConsoleReporter, MotionHandler, QuartzScroller
from .limiter import RateLimiter
from .tone import PilotTone

__all__ = [
    "Airsnap", "AirsnapEngine", "Config", "ConsoleReporter", "Direction",
    "DopplerDetector", "GestureState", "GestureTracker", "Motion", "MotionHandler", "PilotTone",
    "QuartzScroller", "RateLimiter",
]
