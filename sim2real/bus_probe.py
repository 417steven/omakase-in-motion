"""READ-ONLY servo bus probe: query every servo continuously and print failures live.

Sends only monitor queries (no motion). Close the teleop panel first.
Use it to find intermittent wiring: while it runs, gently pull / flex the cables.

    ..\\.venv-starai\\Scripts\\python.exe bus_probe.py --port COM12 --seconds 60
"""
from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hardware-checks"))
from bounded_base_follow import Bus  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True)
    ap.add_argument("--seconds", type=float, default=60)
    args = ap.parse_args()

    bus = Bus(args.port)
    bus.voltage_range = (0.0, 99.0)      # report voltage, do not raise on it
    ok, fail = collections.Counter(), collections.Counter()
    vmin = {}
    t0 = time.monotonic()
    last_print = 0.0
    print(f"probing {args.port} for {args.seconds:.0f} s; flex the cables now (Ctrl+C to stop)")
    try:
        while time.monotonic() - t0 < args.seconds:
            for sid in range(7):
                try:
                    r = bus.monitor(sid)
                    ok[sid] += 1
                    vmin[sid] = min(vmin.get(sid, 99.0), r["voltage_V"])
                except Exception as e:  # noqa: BLE001
                    fail[sid] += 1
                    print(f"  {time.monotonic() - t0:6.2f} s  FAIL motor {sid}: {type(e).__name__}: {e}", flush=True)
            now = time.monotonic() - t0
            if now - last_print >= 5:
                last_print = now
                print(f"  {now:6.1f} s  ok so far, failures per motor: {dict(fail) or 'none'}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        bus.close()
    assert bus.motion_commands == 0
    print("\nmotor   ok   fail   min V")
    for sid in range(7):
        print(f"  {sid}  {ok[sid]:5d}  {fail[sid]:5d}   {vmin.get(sid, 0):.2f}")


if __name__ == "__main__":
    main()
