import argparse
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
    TurnAlignFuzzyController,
)

SENSOR_NAMES = ["NE", "NW", "SE", "SW", "EN", "ES", "WN", "WS"]
MAX_DIST = 4.0


def init_sensors(clientID) -> dict[str, int]:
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
    readings = {}
    for name, handle in handles.items():
        err, detected, point, _, _ = vrep.simxReadProximitySensor(
            clientID, handle, vrep.simx_opmode_buffer
        )
        readings[name] = float(np.linalg.norm(point)) if (err == 0 and detected) else MAX_DIST
    return readings


def format_sensors(s: dict[str, float]) -> str:
    return " ".join(f"{k}={s[k]:4.2f}" if s[k] < MAX_DIST else f"{k}= ---" for k in SENSOR_NAMES)


def drive_differential(tank: Tank, forward: float, steer: float):
    tank.go()
    tank.leftvelocity = forward - steer
    tank.rightvelocity = forward + steer
    tank.setVelocity()


def step1_align_left(clientID, tank: Tank, handles: dict[str, int]):
    """
    Step 1 (100% fuzzy): Drive forward and smoothly decelerate to the center
    of the left perpendicular parking spot (NW & EN clear, NE -> 1.85m).
    """
    print("[Step 1] Approaching the left parking spot with ApproachFuzzyController...")
    approach_ctrl = ApproachFuzzyController()
    target_ne = 1.85
    stopped_ticks = 0
    in_gap_zone = False

    t0 = time.time()
    while time.time() - t0 < 20.0:
        s = read_sensors(clientID, handles)
        if s["NW"] >= MAX_DIST and s["EN"] >= MAX_DIST:
            in_gap_zone = True

        # Before reaching the gap zone, keep cruising; once in the gap zone, decelerate smoothly to target_ne
        dist_to_spot = max(0.0, s["NE"] - target_ne) if in_gap_zone else 3.0
        cmd = approach_ctrl.compute(dist_to_spot)

        if cmd <= 0.4:
            tank.stop()
            action = "STOP"
            stopped_ticks += 1
        else:
            tank.forward(cmd)
            action = f"FWD({cmd:4.2f})"
            stopped_ticks = 0

        print(f"  approach | NE={s['NE']:4.2f} NW={s['NW']:4.2f} EN={s['EN']:4.2f} d={dist_to_spot:4.2f} -> {action}")

        if stopped_ticks >= 4:
            print("  -> Smoothly stopped at the center of the left spot!")
            break
        time.sleep(0.1)

    tank.stop()
    time.sleep(0.3)


def step2_turn_left_fuzzy(clientID, tank: Tank, handles: dict[str, int]):
    """
    Step 2 (100% distance sensors + fuzzy logic, no timers):
    1. Turn left until NE clears the right-side cars (NE >= 3.5m).
    2. Use TurnAlignFuzzyController on (NE - NW) to align symmetrically with the two flanking cars.
    """
    print("\n[Step 2] Turning left using TurnAlignFuzzyController (NE vs NW)...")
    turn_ctrl = TurnAlignFuzzyController()

    # Sub-step 2a: Rotate left until NE clears the right-hand row of cars
    tank.turn_left(3.5)
    t0 = time.time()
    while time.time() - t0 < 15.0:
        s = read_sensors(clientID, handles)
        print(f"  clear | {format_sensors(s)}")
        if s["NE"] >= 3.5:
            print("  -> NE cleared the right-side cars! Switching to fuzzy alignment...")
            break
        time.sleep(0.1)

    # Sub-step 2b: Keep turning left until both NE and NW are close to the two flanking cars (< 1.55m, ~85-90 deg),
    # then let TurnAlignFuzzyController fine-align NE ~= NW
    aligned_ticks = 0
    t0 = time.time()
    while time.time() - t0 < 20.0:
        s = read_sensors(clientID, handles)
        turn_cmd = turn_ctrl.compute(s["NE"], s["NW"])

        if s["NE"] > 1.72 or s["NW"] > 1.72:
            # Still approaching 90 deg (around 45-75 deg both NE and NW are ~1.75-2.2m)
            cmd = max(turn_cmd, 1.8)
            tank.turn_left(cmd)
            action = f"TURN_L({cmd:4.2f})"
            aligned_ticks = 0
        elif abs(turn_cmd) <= 0.35:
            tank.stop()
            action = "STOP"
            aligned_ticks += 1
        elif turn_cmd > 0:
            tank.turn_left(turn_cmd)
            action = f"TURN_L({turn_cmd:4.2f})"
            aligned_ticks = 0
        else:
            tank.turn_right(abs(turn_cmd))
            action = f"TURN_R({abs(turn_cmd):4.2f})"
            aligned_ticks = 0

        print(f"  align | NE={s['NE']:4.2f} NW={s['NW']:4.2f} (diff={s['NE']-s['NW']:+5.2f}) -> {action}")

        if aligned_ticks >= 4:
            print("  -> Tank aligned straight into the left bay!")
            break
        time.sleep(0.1)

    tank.stop()
    time.sleep(0.3)


def step3_enter_left_bay(clientID, tank: Tank, handles: dict[str, int]):
    """Step 3: Drive into the left bay using BayEntryFuzzyController."""
    print("\n[Step 3] Entering left bay with BayEntryFuzzyController...")
    bay_ctrl = BayEntryFuzzyController(max_dist=MAX_DIST, inside_dist=0.85)
    stopped_ticks = 0
    t0 = time.time()
    while time.time() - t0 < 20.0:
        s = read_sensors(clientID, handles)
        front_side_dist = min(s["EN"], s["WN"])
        rear_side_dist = s["ES"]

        # Only apply lateral centering (WN vs EN) once the tank is actually between both cars (< 1.3m).
        # Outside the bay, drive straight so front 45-deg cones (NW/NE) don't induce opposite-sign steering.
        if s["WN"] < 1.3 and s["EN"] < 1.3:
            left_dist, right_dist = s["WN"], s["EN"]
        else:
            left_dist, right_dist = 1.5, 1.5

        fwd, steer = bay_ctrl.compute(left_dist, right_dist, front_side_dist, rear_side_dist)

        if fwd <= 0.4:
            tank.stop()
            action = "STOP"
            stopped_ticks += 1
        else:
            drive_differential(tank, fwd, steer)
            action = f"FWD={fwd:4.2f} STEER={steer:+5.2f}"
            stopped_ticks = 0

        print(
            f"  entry | NE={s['NE']:4.2f} NW={s['NW']:4.2f} WN={s['WN']:4.2f} "
            f"EN={s['EN']:4.2f} ES={s['ES']:4.2f} -> {action}"
        )
        if stopped_ticks >= 4:
            print("\nDone! Tank parked in the left spot.")
            break
        time.sleep(0.1)


def main():
    parser = argparse.ArgumentParser(description="Exercise 2: Left perpendicular parking (100% fuzzy).")
    parser.add_argument(
        "--only-entry",
        action="store_true",
        help="Run only Step 3 (bay entry) if the tank is already turned toward the spot.",
    )
    args = parser.parse_args()

    vrep.simxFinish(-1)
    clientID = vrep.simxStart("127.0.0.1", 19999, True, True, 5000, 5)
    if clientID == -1:
        sys.exit("Could not connect to CoppeliaSim (make sure parking_tank.ttt is open and playing).")

    print("Connected to CoppeliaSim!\n")

    tank = None
    try:
        tank = Tank(clientID)
        handles = init_sensors(clientID)

        if args.only_entry:
            step3_enter_left_bay(clientID, tank, handles)
        else:
            step1_align_left(clientID, tank, handles)
            step2_turn_left_fuzzy(clientID, tank, handles)
            step3_enter_left_bay(clientID, tank, handles)

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        if tank is not None:
            tank.stop()
            time.sleep(0.1)
        vrep.simxFinish(clientID)
        print("Disconnected.")


if __name__ == "__main__":
    main()
