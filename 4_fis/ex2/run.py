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
    ParallelAlignFuzzyController,
    TurnAlignFuzzyController,
)

SENSOR_NAMES = ["NE", "NW", "SE", "SW", "EN", "ES", "WN", "WS"]
MAX_DIST = 5.0
LOG_PATH = os.path.join(EX2_DIR, "logs.md")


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


def apply_turn_cmd(tank: Tank, cmd: float, stop_tol: float = 0.35) -> tuple[str, bool]:
    """Execute an in-place turn command from TurnAlignFuzzyController."""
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
    Step 1 (100% fuzzy): Drive forward and smoothly decelerate to the center
    of the target parking spot using ApproachFuzzyController.
    """
    print(f"[Step 1] Approaching the {spot_label} spot (target NE={target_ne:.2f}m)...")
    approach_ctrl = ApproachFuzzyController()
    stopped_ticks = 0
    in_gap_zone = False

    t0 = time.time()
    while time.time() - t0 < 20.0:
        s = read_sensors(clientID, handles)
        if s["NW"] >= MAX_DIST and s["EN"] >= MAX_DIST:
            in_gap_zone = True

        dist_to_spot = max(0.0, s["NE"] - target_ne) if in_gap_zone else 3.0
        cmd = approach_ctrl.compute(dist_to_spot)

        if cmd <= 0.55:
            tank.stop()
            action = "STOP"
            stopped_ticks += 1
        else:
            tank.forward(cmd)
            action = f"FWD({cmd:4.2f})"
            stopped_ticks = 0

        print(f"  approach | NE={s['NE']:4.2f} NW={s['NW']:4.2f} EN={s['EN']:4.2f} d={dist_to_spot:4.2f} -> {action}")

        if stopped_ticks >= 4:
            print(f"  -> Stopped opposite the {spot_label} spot!")
            break
        time.sleep(0.1)

    tank.stop()
    time.sleep(0.3)


# ---------------------------------------------------------------------------
# Shared Bay Entry: Drive into bay, center, and stop (BayEntryFuzzyController)
# ---------------------------------------------------------------------------


def _select_lateral_pair(s: dict[str, float], side_thresh: float) -> tuple[float, float]:
    """Choose (left_dist, right_dist) for BayEntryFuzzyController centering."""
    wn, en = s["WN"], s["EN"]

    if wn < side_thresh and en < side_thresh:
        return wn, en
    # Emergency dodge only if one side is dangerously close to a flanking car
    if wn < 0.55:
        return wn, min(en, 1.0)
    if en < 0.55:
        return min(wn, 1.0), en
    # Outside the bay, drive straight so bumper corners / wide front cones don't spin the tank
    return 1.5, 1.5


def enter_bay_fuzzy(
    clientID,
    tank: Tank,
    handles: dict[str, int],
    inside_dist: float,
    side_thresh: float = 1.5,
    wait_front_clear: bool = False,
    wait_en_clear: bool = False,
    label: str = "bay",
):
    """
    Drive into a gap between two flanking cars using BayEntryFuzzyController.
    Uses active centering inside the bay, a 3-sample median filter on the rear-side
    clearance to ignore wheel-well spikes, optional clearance checks for full depth,
    and an overshoot guard for open-backed perpendicular bays.
    """
    print(f"  Entering {label} with BayEntryFuzzyController (inside_dist={inside_dist:.2f}m)...")
    bay_ctrl = BayEntryFuzzyController(max_dist=MAX_DIST, inside_dist=inside_dist)
    rear_window: deque[float] = deque(maxlen=3)
    entered_bay = False
    stopped_ticks = 0

    t0 = time.time()
    while time.time() - t0 < 20.0:
        s = read_sensors(clientID, handles)
        front_side_dist = min(s["EN"], s["WN"])

        # Combine ES and WS when both detect; fall back to whichever detects (ES in left bay)
        if s["ES"] < MAX_DIST and s["WS"] < MAX_DIST:
            raw_rear = 0.5 * (s["ES"] + s["WS"])
        else:
            raw_rear = min(s["ES"], s["WS"])

        rear_window.append(raw_rear)
        rear_side_dist = float(np.median(rear_window))

        overshot = False
        if front_side_dist < inside_dist + 0.25:
            entered_bay = True
        elif wait_front_clear and entered_bay and front_side_dist >= 2.5:
            # Safety guard for open-backed perpendicular bay: nose exited -> force fuzzy STOP
            rear_side_dist = 0.0
            overshot = True

        # Keep creeping slowly via FIS until the tank reaches full depth on the marked spot:
        # - Left perpendicular bay: both front cones (NE & NW) clear the flanking cars' front bumpers.
        # - Right parallel gap: front-right sensor (EN) clears the far-right edge of the lower car.
        fis_rear_dist = rear_side_dist
        if wait_front_clear and not overshot and rear_side_dist <= inside_dist + 0.15:
            if not (s["NE"] >= 3.0 and s["NW"] >= 3.0):
                fis_rear_dist = inside_dist + 0.25
        elif wait_en_clear and rear_side_dist <= inside_dist + 0.15:
            if s["EN"] < 2.0:
                fis_rear_dist = inside_dist + 0.35

        left_dist, right_dist = _select_lateral_pair(s, side_thresh=side_thresh)
        fwd, steer = bay_ctrl.compute(left_dist, right_dist, front_side_dist, fis_rear_dist)

        if fwd <= 0.35:
            tank.stop()
            action = "STOP"
            stopped_ticks += 1
        else:
            drive_differential(tank, fwd, steer)
            action = f"FWD={fwd:4.2f} STEER={steer:+5.2f}"
            stopped_ticks = 0

        print(
            f"  entry | NE={s['NE']:4.2f} NW={s['NW']:4.2f} WN={s['WN']:4.2f} "
            f"EN={s['EN']:4.2f} ES={s['ES']:4.2f} WS={s['WS']:4.2f} rs={rear_side_dist:4.2f} -> {action}"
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
    Step 2 (100% fuzzy): Turn left 90 deg into the left perpendicular bay using
    TurnAlignFuzzyController.
    - Sub-phase 2a: Rotate left until NE clears the right-side cars and EN opens
      straight up the empty street (EN >= 3.5m).
    - Sub-phase 2b: Align to exact 90 deg using (EN vs WN):
        * Under-rotated (< 90 deg): EN open, WN sees left car  -> EN > WN -> TURN_L
        * Exact 90 deg:             both EN & WN see open road -> EN == WN -> STOP
        * Over-rotated (> 90 deg):  EN sees upper car, WN open -> EN < WN -> TURN_R
    """
    print("\n[Step 2] Turning left 90 deg into the bay with TurnAlignFuzzyController...")
    turn_ctrl = TurnAlignFuzzyController()
    cleared_right = False
    ready_to_align = False
    aligned_ticks = 0

    t0 = time.time()
    while time.time() - t0 < 20.0:
        s = read_sensors(clientID, handles)

        if not ready_to_align:
            if s["NE"] >= 3.5:
                cleared_right = True
            turn_cmd = turn_ctrl.compute(2.5, 0.0)
            action, _ = apply_turn_cmd(tank, turn_cmd)
            print(f"  sweep | {format_sensors(s)} -> {action}")
            if cleared_right and s["EN"] >= 3.5:
                ready_to_align = True
                print("  -> EN opened up the street! Fine-aligning 90 deg (EN vs WN)...")
        else:
            # Clamp to 2.6m so the fuzzy output stays smooth (~1.25) and self-corrects both ways
            en_c = min(s["EN"], 2.6)
            wn_c = min(s["WN"], 2.6)
            turn_cmd = turn_ctrl.compute(en_c, wn_c)
            action, is_stopped = apply_turn_cmd(tank, turn_cmd)
            aligned_ticks = aligned_ticks + 1 if (is_stopped and s["EN"] >= 3.5 and s["WN"] >= 3.5) else 0
            print(
                f"  align | EN={s['EN']:4.2f} WN={s['WN']:4.2f} NE={s['NE']:4.2f} "
                f"NW={s['NW']:4.2f} (diff={en_c-wn_c:+5.2f}) -> {action}"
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
        clientID, tank, handles, inside_dist=0.68, side_thresh=1.15, wait_front_clear=True, label="left bay"
    )
    print("\nDone! Tank parked in the left perpendicular spot.")


# ---------------------------------------------------------------------------
# RIGHT SPOT (Parallel) — 3 Stages
# ---------------------------------------------------------------------------


def step2_enter_right_gap(clientID, tank: Tank, handles: dict[str, int]):
    """
    Step 2 (100% fuzzy): Turn right ~90 deg into the right parallel gap using
    TurnAlignFuzzyController (wait until NW sweeps past the upper-right car R3
    and opens back into the East gap: NW < 2.2 then NW >= 3.5), then drive into
    the gap with BayEntryFuzzyController.
    """
    print("\n[Step 2] Turning right 90 deg and entering the right parallel gap...")
    turn_ctrl = TurnAlignFuzzyController()
    saw_nw_car = False
    facing_gap = False
    aligned_ticks = 0

    t0 = time.time()
    while time.time() - t0 < 20.0:
        s = read_sensors(clientID, handles)

        if not facing_gap:
            if s["NW"] < 2.2:
                saw_nw_car = True
            if saw_nw_car and s["NW"] >= 3.5:
                facing_gap = True
            turn_cmd = turn_ctrl.compute(0.0, 0.0) if facing_gap else turn_ctrl.compute(0.0, 2.5)
        else:
            turn_cmd = turn_ctrl.compute(0.0, 0.0)

        action, is_stopped = apply_turn_cmd(tank, turn_cmd)
        aligned_ticks = aligned_ticks + 1 if (facing_gap and is_stopped) else 0
        print(
            f"  turn_R | NE={s['NE']:4.2f} NW={s['NW']:4.2f} WN={s['WN']:4.2f} "
            f"EN={s['EN']:4.2f} ES={s['ES']:4.2f} -> {action}"
        )

        if aligned_ticks >= 3:
            print("  -> Tank aligned -90 deg straight into the right gap!")
            break

        time.sleep(0.1)

    tank.stop()
    time.sleep(0.3)

    # Drive straight East into the wide (3m) right gap until EN clears the far-right edge of the lower car
    enter_bay_fuzzy(
        clientID, tank, handles, inside_dist=0.95, side_thresh=0.0, wait_en_clear=True, label="right gap"
    )


def step3_align_parallel(clientID, tank: Tank, handles: dict[str, int]):
    """
    Step 3 (100% fuzzy): Rotate left ~90 deg to align parallel with the road
    (TurnAlignFuzzyController), then center longitudinally between the front
    and rear cars (ParallelAlignFuzzyController).
    """
    print("\n[Step 3] Aligning parallel and centering in the right spot...")
    turn_ctrl = TurnAlignFuzzyController()
    align_ctrl = ParallelAlignFuzzyController()

    # 3a: Turn left in place until facing North between front car R3 (NE & NW) and rear car R2 (SE)
    facing_cars = False
    aligned_ticks = 0
    t0 = time.time()
    while time.time() - t0 < 20.0:
        s = read_sensors(clientID, handles)

        if not facing_cars:
            turn_cmd = turn_ctrl.compute(2.5, 0.0)
            action, _ = apply_turn_cmd(tank, turn_cmd)
            print(f"  turn_L | {format_sensors(s)} -> {action}")
            if s["NE"] < 2.4 and s["NW"] < 2.4 and s["SE"] < 2.2:
                facing_cars = True
                print("  -> Front and rear cars detected! Straightening heading...")
        else:
            turn_cmd = turn_ctrl.compute(s["NE"], s["NW"])
            action, is_stopped = apply_turn_cmd(tank, turn_cmd, stop_tol=0.65)
            aligned_ticks = aligned_ticks + 1 if is_stopped else 0
            print(f"  head   | NE={s['NE']:4.2f} NW={s['NW']:4.2f} SE={s['SE']:4.2f} SW={s['SW']:4.2f} -> {action}")

            if aligned_ticks >= 3:
                print("  -> Tank aligned parallel to the lane!")
                break

        time.sleep(0.1)

    tank.stop()
    time.sleep(0.3)

    # 3b: Center longitudinally between front car (NE/NW) and rear car (SE)
    stopped_ticks = 0
    t0 = time.time()
    while time.time() - t0 < 15.0:
        s = read_sensors(clientID, handles)
        front_dist = min(s["NE"], s["NW"])
        rear_dist = s["SE"] if s["SE"] < MAX_DIST else min(s["SE"], s["SW"])
        cmd = align_ctrl.compute(front_dist, rear_dist)

        if abs(cmd) <= 0.72:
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

        print(f"  center | F={front_dist:4.2f} R={rear_dist:4.2f} (diff={front_dist-rear_dist:+5.2f}) -> {action}")

        if stopped_ticks >= 3:
            print("\nDone! Tank parked in the right parallel spot.")
            break
        time.sleep(0.1)


def park_right(clientID, tank: Tank, handles: dict[str, int]):
    """3-stage fuzzy parallel parking into the right marked spot."""
    step1_approach(clientID, tank, handles, target_ne=1.32, spot_label="right parallel")
    step2_enter_right_gap(clientID, tank, handles)
    step3_align_parallel(clientID, tank, handles)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Exercise 2: 100% fuzzy parking controller for CoppeliaSim tank.")
    parser.add_argument(
        "--spot",
        choices=["left", "right"],
        default="left",
        help="Which marked parking spot to target: 'left' (perpendicular) or 'right' (parallel).",
    )
    args = parser.parse_args()

    tee = _TeeLogger(LOG_PATH)
    sys.stdout = tee
    tank = None
    try:
        vrep.simxFinish(-1)
        clientID = vrep.simxStart("127.0.0.1", 19999, True, True, 5000, 5)
        if clientID == -1:
            sys.exit("Could not connect to CoppeliaSim (make sure parking_tank.ttt is open and playing).")

        print(f"Connected to CoppeliaSim! Target spot: {args.spot} (logging to {LOG_PATH})\n")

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
