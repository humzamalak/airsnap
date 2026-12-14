"""Command-line entry point."""

import argparse
from typing import Optional, Sequence

from .app import Airsnap
from .audio import DuplexStream
from .config import Config


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="airsnap", description="Airsnap doppler scroll")
    ap.add_argument("--freq", type=float, default=Config.pilot_freq)
    ap.add_argument("--gain", type=float, default=Config.gain)
    ap.add_argument("--scroll", action="store_true", help="post scroll events")
    ap.add_argument("--list-devices", action="store_true")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.list_devices:
        print(DuplexStream.list_devices())
        return
    try:
        config = Config(pilot_freq=args.freq, gain=args.gain)
    except ValueError as e:
        build_parser().error(str(e))
    Airsnap(config, scroll=args.scroll).run()
