"""READ-ONLY: record the Cello's current joint angles (and optionally a gripper-camera frame).

Sends only monitor queries (SDK code 22). Never sends targets, unlock, reset or
calibration packets. Close the teleop panel first so COM16 is free.

Run with the robot environment:
    ..\\.venv-starai\\Scripts\\python.exe read_pose.py NAME [--camera 1] [--note "..."]
    ..\\.venv-starai\\Scripts\\python.exe read_pose.py --list-cameras
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hardware-checks"))

POSES = HERE / "poses"


def list_cameras(max_index: int = 6) -> None:
    import cv2
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        print(f"camera {i}: {'OK ' + str(frame.shape[1]) + 'x' + str(frame.shape[0]) if ok else '-'}")
        cap.release()


def grab_frame(index: int, path: Path) -> None:
    import cv2
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"camera {index} not available")
    for _ in range(10):  # let exposure settle
        ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"camera {index} returned no frame")
    cv2.imwrite(str(path), frame)


def read_angles(port: str, samples: int) -> dict:
    from bounded_base_follow import FOLLOWER_CAL, calibration
    from relative_arm_follow import ArmBus, load_last_pose

    cal = calibration(FOLLOWER_CAL)
    bus = ArmBus(port, execute=False, include_gripper=True)  # execute=False: targets() refuses
    try:
        first = bus.align_to_calibration(cal, load_last_pose("cello"))
        rows = [first] + [bus.arm_state() for _ in range(samples - 1)]
        assert bus.motion_commands == 0
    finally:
        bus.close()
    axes = range(7)
    return {
        "calibration_file": FOLLOWER_CAL.name,
        "angle_deg": [statistics.median(r[i]["angle_deg"] for r in rows) for i in axes],
        "spread_deg": [max(r[i]["angle_deg"] for r in rows) - min(r[i]["angle_deg"] for r in rows) for i in axes],
        "raw_angle_deg": [rows[-1][i]["raw_angle_deg"] for i in axes],
        "turn_offset_deg": [rows[-1][i]["turn_offset_deg"] for i in axes],
        "voltage_V": [rows[-1][i]["voltage_V"] for i in axes],
        "current_A": [rows[-1][i]["current_A"] for i in axes],
        "status_raw": [rows[-1][i]["status_raw"] for i in axes],
    }


def cello_port_from_panel() -> str | None:
    """Port the panel identified as the Cello (follower) in its newest recorded session.

    COM numbers follow USB sockets, not arms, so COM12/COM16 can swap between sessions.
    """
    metas = sorted((HERE.parent / "hardware-checks" / "demos").glob("episode_*.json"))
    for meta in reversed(metas):
        try:
            return json.loads(meta.read_text(encoding="utf-8"))["ports"]["follower"]
        except (OSError, ValueError, KeyError):
            continue
    return None


def check_identity(angles_deg: list[float]) -> str:
    """Compare against the panel's last saved poses; warn if this looks like the Violin."""
    try:
        last = json.loads((HERE.parent / "hardware-checks" / "last_pose.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "no last_pose.json to cross-check"
    dist = {}
    for role in ("cello", "violin"):
        if role in last:
            dist[role] = max(abs(angles_deg[i] - last[role][str(i)]) for i in range(7))
    if not dist:
        return "no saved poses to cross-check"
    text = ", ".join(f"{r}: max diff {d:.1f} deg" for r, d in dist.items())
    if "violin" in dist and dist["violin"] < 1.0 and dist.get("cello", 999) > 3.0:
        return "WARNING: this reading matches the VIOLIN's last pose, not the Cello's (" + text + ")"
    return "vs panel's last saved poses: " + text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", nargs="?", help="pose name, e.g. zero, j1_plus")
    ap.add_argument("--port", help="Cello port; default: the one the panel identified last time")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--camera", type=int, help="also save a frame from this camera index")
    ap.add_argument("--note", default="", help="what you observe, e.g. 'base turned left seen from above'")
    ap.add_argument("--list-cameras", action="store_true")
    args = ap.parse_args()

    if args.list_cameras:
        list_cameras()
        return
    if not args.name:
        ap.error("pose name required")

    port = args.port or cello_port_from_panel()
    if not port:
        ap.error("cannot tell which port is the Cello; pass --port COMxx")
    print(f"reading Cello on {port}" + ("" if args.port else " (as identified by the panel last session)"))

    POSES.mkdir(exist_ok=True)
    record = {"name": args.name, "note": args.note, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
              "port": port, **read_angles(port, args.samples)}
    record["identity_check"] = check_identity(record["angle_deg"])
    if args.camera is not None:
        img = POSES / f"{args.name}_wrist.jpg"
        grab_frame(args.camera, img)
        record["wrist_image"] = img.name
    out = POSES / f"{args.name}.json"
    out.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

    names = [f"Motor_{i}" for i in range(6)] + ["gripper"]
    for n, a, s in zip(names, record["angle_deg"], record["spread_deg"]):
        print(f"{n:8s} {a:8.1f} deg  (spread {s:.1f})")
    print(record["identity_check"])
    print("saved", out)


if __name__ == "__main__":
    main()
