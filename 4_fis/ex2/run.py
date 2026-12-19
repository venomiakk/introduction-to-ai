import argparse
from collections import deque
import os
import sys
import time
import numpy as np

# Add ex2 directory (for fuzzy_controller) and fis directory (for vrep, tank, and remoteApi.dll)
EX2_DIR = os.path.dirname(os.path.abspath(__file__))
FIS_DIR = os.path.dirname(EX2_DIR)
os.chdir(FIS_DIR)
for path in (EX2_DIR, FIS_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import vrep
from tank import Tank
from fuzzy_controller import (
    ApproachFuzzyController,
    BayEntryFuzzyController,
    LeftTurnFuzzyController,
    ParallelAlignFuzzyController,
    ParallelHeadingFuzzyController,
    RightTurnFuzzyController,
)

SENSOR_NAMES = ["NE", "NW", "SE", "SW", "EN", "ES", "WN", "WS"]
MAX_DIST = 5.0
STOP_TOL = 0.35


class _TeeLogger:
    """Duplicate stdout to both the terminal and logs.md automatically."""

    def __init__(self, filepath: str):
        self._terminal = sys.stdout
        self._file = open(filepath, "w", encoding="utf-8")

    def write(self, message: str):
        self._terminal.write(message)
        self._file.write(message)

    def flush(self):
        self._terminal.flush()
        self._file.flush()

    def close(self):
        sys.stdout = self._terminal
        self._file.close()


def init_sensors(clientID) -> dict[str, int]:
    """Resolve handles for all 8 proximity sensors and start streaming mode."""
    handles = {}
    for name in SENSOR_NAMES:
        err, handle = vrep.simxGetObjectHandle(
            clientID, f"Proximity_sensor_{name}", vrep.simx_opmode_blocking
        )
        if err != 0:
            sys.exit(f"Proximity sensor 'Proximity_sensor_{name}' not found (err={err}).")
        vrep.simxReadProximitySensor(clientID, handle, vrep.simx_opmode_streaming)
        handles[name] = handle
    time.sleep(0.25)
    return handles


def read_sensors(clientID, handles: dict[str, int]) -> dict[str, float]:
    """Read all 8 proximity sensors; return MAX_DIST when nothing is detected."""
    readings = {}
    for name, handle in handles.items():
        err, detected, point, _, _ = vrep.simxReadProximitySensor(
            clientID, handle, vrep.simx_opmode_buffer
        )
        if err == 0 and detected:
            readings[name] = min(float(np.linalg.norm(point)), MAX_DIST)
        else:
            readings[name] = MAX_DIST
    return readings


def format_sensors(s: dict[str, float]) -> str:
    return " ".join(f"{k}={s[k]:4.2f}" if s[k] < MAX_DIST else f"{k}= ---" for k in SENSOR_NAMES)


def drive_differential(tank: Tank, forward: float, steer: float):
    """Apply differential drive: positive steer turns left, negative steer turns right."""
    tank.go()
    tank.leftvelocity = forward - steer
    tank.rightvelocity = forward + steer
    tank.setVelocity()


def apply_turn_cmd(tank: Tank, cmd: float, stop_tol: float = STOP_TOL) -> tuple[str, bool]:
    """Execute an in-place rotation command from a fuzzy turn controller."""
    if abs(cmd) <= stop_tol:
        tank.stop()
        return "STOP", True
    if cmd > 0:
        tank.turn_left(cmd)
        return f"TURN_L({cmd:4.2f})", False
    tank.turn_right(abs(cmd))
    return f"TURN_R({abs(cmd):4.2f})", False


# ---------------------------------------------------------------------------
# Shared Step 1: Approach opposite target parking spot (ApproachFuzzyController)
# ---------------------------------------------------------------------------


def step1_approach(clientID, tank: Tank, handles: dict[str, int], target_ne: float, spot_label: str):
    """
    Step 1: Drive forward and decelerate smoothly opposite the target spot using
    the 2-input ApproachFuzzyController(nw_dist, ne_dist).
    """
    print(f"[Step 1] Approaching the {spot_label} spot (target NE={target_ne:.2f}m)...")
    approach_ctrl = ApproachFuzzyController(target_ne=target_ne, max_dist=MAX_DIST)
    stopped_ticks = 0

    t0 = time.time()
    while time.time() - t0 < 20.0:
        s = read_sensors(clientID, handles)
        cmd = approach_ctrl.compute(nw_dist=s["NW"], ne_dist=s["NE"])

        if cmd <= STOP_TOL:
            tank.stop()
            action = "STOP"
            stopped_ticks += 1
        else:
            tank.forward(cmd)
            action = f"FWD({cmd:4.2f})"
            stopped_ticks = 0

        print(f"  approach | NW={s['NW']:4.2f} NE={s['NE']:4.2f} EN={s['EN']:4.2f} -> {action}")

        if stopped_ticks >= 4:
            print(f"  -> Stopped opposite the {spot_label} spot!")
            break
        time.sleep(0.1)

    tank.stop()
    time.sleep(0.3)


# ---------------------------------------------------------------------------
# Shared Bay Entry: Drive into bay, center, and stop (BayEntryFuzzyController)
# ---------------------------------------------------------------------------


def enter_bay_fuzzy(
    clientID,
    tank: Tank,
    handles: dict[str, int],
    inside_dist: float,
    clear_thresh: float,
    side_thresh: float,
    depth_mode: str,
    overshoot_guard: bool,
    label: str = "bay",
):
    """
    Drive into a parking bay or gap using the multi-input BayEntryFuzzyController.
    Uses a 3-sample median filter on the rear-side clearance to ignore wheel-well
    spikes; all speed, full-depth stopping, overshoot protection, and lateral
    centering decisions come directly from the FIS rules.
    """
    print(
        f"  Entering {label} with BayEntryFuzzyController "
        f"(inside_dist={inside_dist:.2f}m, clear_thresh={clear_thresh:.2f}m)..."
    )
    bay_ctrl = BayEntryFuzzyController(
        max_dist=MAX_DIST,
        inside_dist=inside_dist,
        clear_thresh=clear_thresh,
        side_thresh=side_thresh,
        overshoot_guard=overshoot_guard,
    )
    rear_window: deque[float] = deque(maxlen=3)
    depth_window: deque[float] = deque(maxlen=5)
    stopped_ticks = 0

    t0 = time.time()
    while time.time() - t0 < 25.0:
        s = read_sensors(clientID, handles)

        if s["ES"] < MAX_DIST and s["WS"] < MAX_DIST:
            raw_rear = 0.5 * (s["ES"] + s["WS"])
        else:
            raw_rear = min(s["ES"], s["WS"])

        rear_window.append(raw_rear)
        rear_side_dist = float(np.median(rear_window))
        if depth_mode == "front":
            depth_clearance = min(s["NE"], s["NW"])
        else:
            raw_rear_ref = min(s["SE"], s["SW"])
            if raw_rear_ref < MAX_DIST:
                depth_window.append(raw_rear_ref)
            depth_clearance = float(np.median(depth_window)) if depth_window else 0.0

        fwd, steer = bay_ctrl.compute(
            wn_dist=s["WN"],
            en_dist=s["EN"],
            rear_side_dist=rear_side_dist,
            depth_clearance=depth_clearance,
        )

        if fwd <= STOP_TOL:
            tank.stop()
            action = "STOP"
            stopped_ticks += 1
        else:
            drive_differential(tank, fwd, steer)
            action = f"FWD={fwd:4.2f} STEER={steer:+5.2f}"
            stopped_ticks = 0

        print(
            f"  entry | NE={s['NE']:4.2f} NW={s['NW']:4.2f} WN={s['WN']:4.2f} "
            f"EN={s['EN']:4.2f} SE={s['SE']:4.2f} SW={s['SW']:4.2f} "
            f"rs={rear_side_dist:4.2f} dc={depth_clearance:4.2f} -> {action}"
        )

        if stopped_ticks >= 4:
            print(f"  -> Stopped inside {label}!")
            break
        time.sleep(0.1)

    tank.stop()
    time.sleep(0.3)


# ---------------------------------------------------------------------------
# LEFT SPOT (Perpendicular) — 3 Stages
# ---------------------------------------------------------------------------


def step2_turn_left(clientID, tank: Tank, handles: dict[str, int]):
    """
    Step 2: Turn left 90 deg and align straight into the left perpendicular bay
    using the 3-input LeftTurnFuzzyController(se_dist, en_dist, wn_dist).
    """
    print("\n[Step 2] Turning left 90 deg into the bay with LeftTurnFuzzyController...")
    turn_ctrl = LeftTurnFuzzyController(max_dist=MAX_DIST)
    se_window: deque[float] = deque(maxlen=3)
    en_window: deque[float] = deque(maxlen=3)
    wn_window: deque[float] = deque(maxlen=3)
    aligned_ticks = 0

    t0 = time.time()
    while time.time() - t0 < 20.0:
        s = read_sensors(clientID, handles)
        se_window.append(s["SE"])
        en_window.append(s["EN"])
        wn_window.append(s["WN"])
        se_med = float(np.median(se_window))
        en_med = float(np.median(en_window))
        wn_med = float(np.median(wn_window))

        turn_cmd = turn_ctrl.compute(se_dist=se_med, en_dist=en_med, wn_dist=wn_med)
        action, is_stopped = apply_turn_cmd(tank, turn_cmd)
        aligned_ticks = aligned_ticks + 1 if is_stopped else 0

        diff = min(en_med, turn_ctrl.side_cap) - min(wn_med, turn_ctrl.side_cap)
        print(
            f"  turn_L | SE={se_med:4.2f} EN={en_med:4.2f} WN={wn_med:4.2f} "
            f"NE={s['NE']:4.2f} NW={s['NW']:4.2f} (diff={diff:+5.2f}) -> {action}"
        )

        if aligned_ticks >= 3:
            print("  -> Tank aligned 90 deg straight into the left bay!")
            break

        time.sleep(0.1)

    tank.stop()
    time.sleep(0.3)


def park_left(clientID, tank: Tank, handles: dict[str, int]):
    """3-stage fuzzy perpendicular parking into the left marked spot."""
    step1_approach(clientID, tank, handles, target_ne=1.48, spot_label="left perpendicular")
    step2_turn_left(clientID, tank, handles)
    print("\n[Step 3] Entering and centering inside the left bay...")
    enter_bay_fuzzy(
        clientID,
        tank,
        handles,
        inside_dist=0.68,
        clear_thresh=3.0,
        side_thresh=1.15,
        depth_mode="front",
        overshoot_guard=True,
        label="left bay",
    )
    print("\nDone! Tank parked in the left perpendicular spot.")


# ---------------------------------------------------------------------------
# RIGHT SPOT (Parallel) — 3 Stages
# ---------------------------------------------------------------------------


def step2_enter_right_gap(clientID, tank: Tank, handles: dict[str, int]):
    """
    Step 2: Turn right ~90 deg into the right parallel gap using the 2-input
    RightTurnFuzzyController(es_dist, nw_dist), then drive into the gap with
    BayEntryFuzzyController.
    """
    print("\n[Step 2] Turning right 90 deg with RightTurnFuzzyController...")
    turn_ctrl = RightTurnFuzzyController(max_dist=MAX_DIST)
    es_window: deque[float] = deque(maxlen=3)
    aligned_ticks = 0

    t0 = time.time()
    while time.time() - t0 < 20.0:
        s = read_sensors(clientID, handles)
        es_window.append(s["ES"])
        es_med = float(np.median(es_window))

        turn_cmd = turn_ctrl.compute(es_dist=es_med, nw_dist=s["NW"])
        action, is_stopped = apply_turn_cmd(tank, turn_cmd)
        aligned_ticks = aligned_ticks + 1 if is_stopped else 0

        print(
            f"  turn_R | ES={es_med:4.2f} NW={s['NW']:4.2f} NE={s['NE']:4.2f} "
            f"WN={s['WN']:4.2f} EN={s['EN']:4.2f} -> {action}"
        )

        if aligned_ticks >= 3:
            print("  -> Tank aligned -90 deg straight into the right gap!")
            break

        time.sleep(0.1)

    tank.stop()
    time.sleep(0.3)

    enter_bay_fuzzy(
        clientID,
        tank,
        handles,
        inside_dist=0.95,
        clear_thresh=3.36,
        side_thresh=0.55,
        depth_mode="rear_ref",
        overshoot_guard=False,
        label="right gap",
    )


def step3_align_parallel(clientID, tank: Tank, handles: dict[str, int]):
    """
    Step 3: Rotate left ~90 deg to align parallel with the lane using the 3-input
    ParallelHeadingFuzzyController(NE, NW, min(SE, SW)), then center longitudinally
    between the front and rear cars using ParallelAlignFuzzyController.
    """
    print("\n[Step 3] Aligning parallel and centering in the right spot...")
    heading_ctrl = ParallelHeadingFuzzyController(max_dist=MAX_DIST)
    align_ctrl = ParallelAlignFuzzyController()

    # 3a: Rotate left and straighten heading between front car (R3) and rear car (R2)
    aligned_ticks = 0
    t0 = time.time()
    while time.time() - t0 < 20.0:
        s = read_sensors(clientID, handles)
        turn_cmd = heading_ctrl.compute(
            ne_dist=s["NE"], nw_dist=s["NW"], se_dist=s["SE"], sw_dist=s["SW"]
        )
        action, is_stopped = apply_turn_cmd(tank, turn_cmd)
        aligned_ticks = aligned_ticks + 1 if is_stopped else 0

        print(
            f"  head   | NE={s['NE']:4.2f} NW={s['NW']:4.2f} SE={s['SE']:4.2f} "
            f"SW={s['SW']:4.2f} (diff={s['NE'] - s['NW']:+5.2f}) -> {action}"
        )

        if aligned_ticks >= 3:
            print("  -> Tank aligned parallel to the lane!")
            break

        time.sleep(0.1)

    tank.stop()
    time.sleep(0.3)

    # 3b: Center longitudinally between front car (NE/NW) and rear car (SE/SW)
    stopped_ticks = 0
    t0 = time.time()
    while time.time() - t0 < 15.0:
        s = read_sensors(clientID, handles)
        front_dist = min(s["NE"], s["NW"])
        rear_dist = min(s["SE"], s["SW"])
        cmd = align_ctrl.compute(front_dist, rear_dist)

        if abs(cmd) <= STOP_TOL:
            tank.stop()
            action = "STOP"
            stopped_ticks += 1
        elif cmd > 0:
            tank.forward(cmd)
            action = f"FWD({cmd:4.2f})"
            stopped_ticks = 0
        else:
            tank.backward(abs(cmd))
            action = f"BWD({abs(cmd):4.2f})"
            stopped_ticks = 0

        print(f"  center | F={front_dist:4.2f} R={rear_dist:4.2f} (diff={front_dist - rear_dist:+5.2f}) -> {action}")

        if stopped_ticks >= 3:
            print("\nDone! Tank parked in the right parallel spot.")
            break
        time.sleep(0.1)


def park_right(clientID, tank: Tank, handles: dict[str, int]):
    """3-stage fuzzy parallel parking into the right marked spot."""
    step1_approach(clientID, tank, handles, target_ne=1.22, spot_label="right parallel")
    step2_enter_right_gap(clientID, tank, handles)
    step3_align_parallel(clientID, tank, handles)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Exercise 2: Multi-input fuzzy parking controller for CoppeliaSim tank.")
    parser.add_argument(
        "--spot",
        choices=["left", "right"],
        default="left",
        help="Which marked parking spot to target: 'left' (perpendicular) or 'right' (parallel).",
    )
    args = parser.parse_args()

    log_path = os.path.join(EX2_DIR, f"logs_{args.spot}.md")
    tee = _TeeLogger(log_path)
    sys.stdout = tee
    tank = None
    try:
        vrep.simxFinish(-1)
        clientID = vrep.simxStart("127.0.0.1", 19999, True, True, 5000, 5)
        if clientID == -1:
            sys.exit("Could not connect to CoppeliaSim (make sure parking_tank.ttt is open and playing).")

        print(f"Connected to CoppeliaSim! Target spot: {args.spot} (logging to {log_path})\n")

        tank = Tank(clientID)
        handles = init_sensors(clientID)

        if args.spot == "left":
            park_left(clientID, tank, handles)
        else:
            park_right(clientID, tank, handles)

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        if tank is not None:
            tank.stop()
            time.sleep(0.1)
        if "clientID" in locals() and clientID != -1:
            vrep.simxFinish(clientID)
            print("Disconnected.")
        tee.close()


if __name__ == "__main__":
    main()
