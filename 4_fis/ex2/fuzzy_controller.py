import os
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


def _plot_vars(specs, save_path: str | None = None, show: bool = False):
    """Helper to plot membership functions for a list of (variable, title) pairs."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(specs), 1, figsize=(9, 2.6 * len(specs)))
    if len(specs) == 1:
        axes = [axes]
    for ax, (var, title) in zip(axes, specs):
        for term_name, term in var.terms.items():
            ax.plot(var.universe, term.mf, linewidth=2, label=term_name)
        ax.set_title(title)
        ax.set_ylabel("Membership")
        ax.set_ylim(-0.05, 1.08)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved plot to: {save_path}")
    if show:
        plt.show()
    plt.close(fig)


class ApproachFuzzyController:
    """
    2-input Mamdani FIS for approaching and stopping opposite a parking spot
    directly from proximity sensor readings (no boolean gap-zone flag).

    Inputs:
        - nw_dist: front-left sensor NW [m] in [0.0, max_dist]
                   (blocked by left-side cars before the gap, open once opposite the gap)
        - ne_dist: front-right sensor NE [m] in [0.0, max_dist]
                   (distance to the upper-right reference car)
    Output:
        - forward_speed: forward drive command in [-1.0, 5.5]
    """

    def __init__(self, target_ne: float = 1.48, max_dist: float = 5.0):
        self.target_ne = target_ne
        self.max_dist = max_dist

        self.nw_dist = ctrl.Antecedent(np.linspace(0.0, max_dist, 101), "nw_dist")
        self.ne_dist = ctrl.Antecedent(np.linspace(0.0, max_dist, 251), "ne_dist")
        self.forward_speed = ctrl.Consequent(np.linspace(-1.0, 5.5, 131), "forward_speed")

        self.nw_dist["blocked"] = fuzz.trapmf(self.nw_dist.universe, [0.0, 0.0, 3.6, 4.3])
        self.nw_dist["open"] = fuzz.trapmf(self.nw_dist.universe, [3.9, 4.5, max_dist, max_dist])

        t = self.target_ne
        self.ne_dist["at_spot"] = fuzz.trapmf(self.ne_dist.universe, [0.0, 0.0, t + 0.05, t + 0.13])
        self.ne_dist["close"] = fuzz.trimf(self.ne_dist.universe, [t + 0.09, t + 0.35, t + 0.80])
        self.ne_dist["far"] = fuzz.trapmf(self.ne_dist.universe, [t + 0.55, t + 1.00, max_dist, max_dist])

        self.forward_speed["stop"] = fuzz.trimf(self.forward_speed.universe, [-1.0, 0.0, 1.0])
        self.forward_speed["slow"] = fuzz.trimf(self.forward_speed.universe, [0.6, 2.0, 3.4])
        self.forward_speed["medium"] = fuzz.trapmf(self.forward_speed.universe, [2.8, 4.2, 5.5, 5.5])

        nw, ne, v = self.nw_dist, self.ne_dist, self.forward_speed
        self.rules = [
            ctrl.Rule(nw["blocked"], v["medium"]),
            ctrl.Rule(nw["open"] & ne["far"], v["medium"]),
            ctrl.Rule(nw["open"] & ne["close"], v["slow"]),
            ctrl.Rule(nw["open"] & ne["at_spot"], v["stop"]),
        ]
        self.sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(self.rules))

    def compute(self, nw_dist: float, ne_dist: float) -> float:
        """Return forward drive command directly from NW and NE sensor readings [m]."""
        self.sim.input["nw_dist"] = float(np.clip(nw_dist, 0.0, self.max_dist))
        self.sim.input["ne_dist"] = float(np.clip(ne_dist, 0.0, self.max_dist))
        self.sim.compute()
        return float(self.sim.output["forward_speed"])

    def plot(self, save_path: str | None = None, show: bool = False):
        _plot_vars(
            [
                (self.nw_dist, "Front-Left Clearance NW (nw_dist) [m]"),
                (self.ne_dist, f"Front-Right Reference Distance NE (target={self.target_ne:.2f}m) [m]"),
                (self.forward_speed, "Forward Speed Command (forward_speed)"),
            ],
            save_path=save_path,
            show=show,
        )


class LeftTurnFuzzyController:
    """
    3-input Mamdani FIS for turning left 90 deg and aligning straight into the
    left perpendicular bay directly from SE, EN, and WN proximity sensors
    (unidirectional left turn to prevent limit-cycle oscillation while staying
    robust to lateral lane drift during the in-place turn).

    Inputs:
        - se_dist: rear-right sensor SE [m] in [0.0, max_dist]
                   (blocked by right-side cars during 0..65 deg sweep, open near 65..90 deg)
        - en_dist: front-right side sensor EN [m] in [0.0, max_dist]
                   (open down the street during 68..89 deg, detects upper flanking car at ~90 deg)
        - side_diff: min(EN, 3.5) - min(WN, 3.5) [m] in [-3.5, 3.5]
                     (positive while under-rotated as EN clears right-side cars; <= 0 once
                      EN reaches the upper flanking car at ~90 deg)
    Output:
        - turn_cmd: in-place rotation speed in [-1.0, 4.0]
                    (positive -> turn left, 0 -> stop)
    """

    def __init__(self, max_dist: float = 5.0, side_cap: float = 3.5):
        self.max_dist = max_dist
        self.side_cap = side_cap
        self.se_dist = ctrl.Antecedent(np.linspace(0.0, max_dist, 101), "se_dist")
        self.en_dist = ctrl.Antecedent(np.linspace(0.0, max_dist, 101), "en_dist")
        self.side_diff = ctrl.Antecedent(np.linspace(-side_cap, side_cap, 141), "side_diff")
        self.turn_cmd = ctrl.Consequent(np.linspace(-1.0, 4.0, 101), "turn_cmd")

        self.se_dist["blocked"] = fuzz.trapmf(self.se_dist.universe, [0.0, 0.0, 1.65, 1.85])
        self.se_dist["open"] = fuzz.trapmf(self.se_dist.universe, [1.78, 1.90, max_dist, max_dist])

        self.en_dist["detected"] = fuzz.trapmf(self.en_dist.universe, [0.0, 0.0, 3.05, 3.35])
        self.en_dist["open"] = fuzz.trapmf(self.en_dist.universe, [3.20, 3.60, max_dist, max_dist])

        self.side_diff["aligned_or_past"] = fuzz.trapmf(
            self.side_diff.universe, [-side_cap, -side_cap, -0.02, 0.06]
        )
        self.side_diff["under_rotated"] = fuzz.trapmf(
            self.side_diff.universe, [0.01, 0.12, side_cap, side_cap]
        )

        self.turn_cmd["stop"] = fuzz.trimf(self.turn_cmd.universe, [-0.35, 0.0, 0.35])
        self.turn_cmd["slow_left"] = fuzz.trimf(self.turn_cmd.universe, [0.9, 1.8, 2.5])
        self.turn_cmd["fast_left"] = fuzz.trapmf(self.turn_cmd.universe, [2.1, 2.9, 4.0, 4.0])

        se, en, sd, tc = self.se_dist, self.en_dist, self.side_diff, self.turn_cmd
        self.rules = [
            ctrl.Rule(se["blocked"], tc["fast_left"]),
            ctrl.Rule(se["open"] & en["open"], tc["slow_left"]),
            ctrl.Rule(se["open"] & en["detected"] & sd["under_rotated"], tc["slow_left"]),
            ctrl.Rule(se["open"] & en["detected"] & sd["aligned_or_past"], tc["stop"]),
        ]
        self.sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(self.rules))

    def compute(self, se_dist: float, en_dist: float, wn_dist: float) -> float:
        """Return in-place left-turn command directly from SE, EN, and WN sensor readings [m]."""
        en_c = min(en_dist, self.side_cap)
        wn_c = min(wn_dist, self.side_cap)
        self.sim.input["se_dist"] = float(np.clip(se_dist, 0.0, self.max_dist))
        self.sim.input["en_dist"] = float(np.clip(en_dist, 0.0, self.max_dist))
        self.sim.input["side_diff"] = float(np.clip(en_c - wn_c, -self.side_cap, self.side_cap))
        self.sim.compute()
        return float(self.sim.output["turn_cmd"])

    def plot(self, save_path: str | None = None, show: bool = False):
        _plot_vars(
            [
                (self.se_dist, "Rear-Right Clearance SE (se_dist) [m]"),
                (self.en_dist, "Front-Right Side Distance EN (en_dist) [m]"),
                (
                    self.side_diff,
                    f"Side Symmetry Error min(EN, {self.side_cap:.1f}) - min(WN, {self.side_cap:.1f}) [m]",
                ),
                (self.turn_cmd, "In-Place Left-Turn Command (turn_cmd)"),
            ],
            save_path=save_path,
            show=show,
        )


class RightTurnFuzzyController:
    """
    2-input Mamdani FIS for turning right ~90 deg into the right parallel gap
    directly from ES and NW proximity sensors (no boolean saw_nw_car flag or dummy inputs).

    Inputs:
        - es_dist: rear-right side sensor ES [m] in [0.0, max_dist]
                   (blocked by lower-right car R2 during 0..55 deg, open down the street near -90 deg)
        - nw_dist: front-left sensor NW [m] in [0.0, max_dist]
                   (sweeps across upper-right car R3, then opens into the East gap at -90 deg)
    Output:
        - turn_cmd: in-place rotation speed in [-4.0, 1.0]
                    (negative -> turn right, 0 -> stop)
    """

    def __init__(self, max_dist: float = 5.0):
        self.max_dist = max_dist
        self.es_dist = ctrl.Antecedent(np.linspace(0.0, max_dist, 101), "es_dist")
        self.nw_dist = ctrl.Antecedent(np.linspace(0.0, max_dist, 101), "nw_dist")
        self.turn_cmd = ctrl.Consequent(np.linspace(-4.0, 1.0, 101), "turn_cmd")

        self.es_dist["blocked"] = fuzz.trapmf(self.es_dist.universe, [0.0, 0.0, 1.70, 1.95])
        self.es_dist["open"] = fuzz.trapmf(self.es_dist.universe, [1.80, 2.10, max_dist, max_dist])

        self.nw_dist["blocked"] = fuzz.trapmf(self.nw_dist.universe, [0.0, 0.0, 2.2, 2.7])
        self.nw_dist["clearing"] = fuzz.trimf(self.nw_dist.universe, [2.4, 2.95, 3.5])
        self.nw_dist["open"] = fuzz.trapmf(self.nw_dist.universe, [3.2, 3.5, max_dist, max_dist])

        self.turn_cmd["fast_right"] = fuzz.trapmf(self.turn_cmd.universe, [-4.0, -4.0, -2.9, -2.1])
        self.turn_cmd["slow_right"] = fuzz.trimf(self.turn_cmd.universe, [-2.5, -1.8, -0.9])
        self.turn_cmd["stop"] = fuzz.trimf(self.turn_cmd.universe, [-0.35, 0.0, 0.35])

        es, nw, tc = self.es_dist, self.nw_dist, self.turn_cmd
        self.rules = [
            ctrl.Rule(es["blocked"], tc["fast_right"]),
            ctrl.Rule(es["open"] & nw["blocked"], tc["fast_right"]),
            ctrl.Rule(es["open"] & nw["clearing"], tc["slow_right"]),
            ctrl.Rule(es["open"] & nw["open"], tc["stop"]),
        ]
        self.sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(self.rules))

    def compute(self, es_dist: float, nw_dist: float) -> float:
        """Return in-place right-turn command directly from ES and NW readings [m]."""
        self.sim.input["es_dist"] = float(np.clip(es_dist, 0.0, self.max_dist))
        self.sim.input["nw_dist"] = float(np.clip(nw_dist, 0.0, self.max_dist))
        self.sim.compute()
        return float(self.sim.output["turn_cmd"])

    def plot(self, save_path: str | None = None, show: bool = False):
        _plot_vars(
            [
                (self.es_dist, "Rear-Right Side Clearance ES (es_dist) [m]"),
                (self.nw_dist, "Front-Left Gap Clearance NW (nw_dist) [m]"),
                (self.turn_cmd, "In-Place Right-Turn Command (turn_cmd)"),
            ],
            save_path=save_path,
            show=show,
        )


class BayEntryFuzzyController:
    """
    Multi-input Mamdani FIS for entering, centering, and stopping inside a parking bay
    or parallel gap using distance sensors only (no faked rear distances or dummy lateral pairs).

    Speed FIS Inputs:
        - front_side_dist: min(EN, WN) [m] in [0.0, max_dist]
        - rear_side_dist: rear side clearance [m] in [0.0, max_dist]
        - depth_clearance: full-depth sensor clearance [m] in [0.0, max_dist]
                           (min(NE, NW) for left bay, EN for right gap)
    Speed FIS Output:
        - forward_speed: forward drive command in [-1.0, 4.0]

    Steer FIS Inputs:
        - side_diff: WN - EN [m] in [-2.5, 2.5]
        - min_side: min(WN, EN) [m] in [0.0, max_dist] (emergency proximity guard)
        - max_side: max(WN, EN) [m] in [0.0, max_dist] (activates centering only inside bay)
    Steer FIS Output:
        - steer: differential steering command in [-1.1, 1.1]
                 (positive -> steer left, negative -> steer right)
    """

    def __init__(
        self,
        max_dist: float = 5.0,
        inside_dist: float = 0.68,
        clear_thresh: float = 3.0,
        side_thresh: float = 1.15,
        overshoot_guard: bool = True,
    ):
        self.max_dist = max_dist
        self.inside_dist = inside_dist
        self.clear_thresh = clear_thresh
        self.side_thresh = side_thresh
        self.overshoot_guard = overshoot_guard
        self._build_speed_fis()
        self._build_steer_fis()

    def _build_speed_fis(self):
        self.front_side_dist = ctrl.Antecedent(np.linspace(0.0, self.max_dist, 101), "front_side_dist")
        self.rear_side_dist = ctrl.Antecedent(np.linspace(0.0, self.max_dist, 101), "rear_side_dist")
        self.depth_clearance = ctrl.Antecedent(np.linspace(0.0, self.max_dist, 101), "depth_clearance")
        self.forward_speed = ctrl.Consequent(np.linspace(-1.0, 4.0, 101), "forward_speed")

        d_in = self.inside_dist
        c_th = self.clear_thresh

        self.front_side_dist["inside"] = fuzz.trapmf(
            self.front_side_dist.universe,
            [0.0, 0.0, min(2.0, d_in + 0.55), min(2.6, d_in + 1.15)],
        )
        self.front_side_dist["outside"] = fuzz.trapmf(
            self.front_side_dist.universe,
            [min(2.2, d_in + 0.65), min(2.8, d_in + 1.35), self.max_dist, self.max_dist],
        )

        self.rear_side_dist["inside"] = fuzz.trapmf(
            self.rear_side_dist.universe, [0.0, 0.0, d_in, min(self.max_dist, d_in + 0.25)]
        )
        self.rear_side_dist["entering"] = fuzz.trimf(
            self.rear_side_dist.universe,
            [d_in + 0.02, min(self.max_dist - 0.3, d_in + 0.55), min(self.max_dist, d_in + 1.25)],
        )
        self.rear_side_dist["outside"] = fuzz.trapmf(
            self.rear_side_dist.universe,
            [min(self.max_dist - 0.5, d_in + 0.85), min(self.max_dist - 0.1, d_in + 1.45), self.max_dist, self.max_dist],
        )

        self.depth_clearance["blocked"] = fuzz.trapmf(
            self.depth_clearance.universe,
            [0.0, 0.0, max(0.2, c_th - 0.6), max(0.4, c_th - 0.05)],
        )
        self.depth_clearance["clear"] = fuzz.trapmf(
            self.depth_clearance.universe,
            [max(0.3, c_th - 0.3), min(self.max_dist - 0.1, c_th), self.max_dist, self.max_dist],
        )

        self.forward_speed["stop"] = fuzz.trimf(self.forward_speed.universe, [-1.0, 0.0, 1.0])
        self.forward_speed["slow"] = fuzz.trimf(self.forward_speed.universe, [0.5, 1.6, 2.7])
        self.forward_speed["medium"] = fuzz.trapmf(self.forward_speed.universe, [2.2, 3.0, 4.0, 4.0])

        fs, rs, dc, v = self.front_side_dist, self.rear_side_dist, self.depth_clearance, self.forward_speed
        overshoot_target = v["stop"] if self.overshoot_guard else v["slow"]
        self.speed_rules = [
            ctrl.Rule(rs["outside"] & fs["outside"], v["medium"]),
            ctrl.Rule(rs["outside"] & fs["inside"], v["slow"]),
            ctrl.Rule(rs["entering"], v["slow"]),
            ctrl.Rule(rs["inside"] & dc["clear"], v["stop"]),
            ctrl.Rule(rs["inside"] & dc["blocked"] & fs["inside"], v["slow"]),
            ctrl.Rule(rs["inside"] & dc["blocked"] & fs["outside"], overshoot_target),
        ]
        self.speed_sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(self.speed_rules))

    def _build_steer_fis(self):
        self.side_diff = ctrl.Antecedent(np.linspace(-2.5, 2.5, 251), "side_diff")
        self.min_side = ctrl.Antecedent(np.linspace(0.0, self.max_dist, 101), "min_side")
        self.max_side = ctrl.Antecedent(np.linspace(0.0, self.max_dist, 101), "max_side")
        self.steer = ctrl.Consequent(np.linspace(-1.1, 1.1, 221), "steer")

        self.side_diff["much_closer_left"] = fuzz.trapmf(self.side_diff.universe, [-2.5, -2.5, -0.7, -0.35])
        self.side_diff["closer_left"] = fuzz.trimf(self.side_diff.universe, [-0.55, -0.22, -0.05])
        self.side_diff["centered"] = fuzz.trimf(self.side_diff.universe, [-0.12, 0.0, 0.12])
        self.side_diff["closer_right"] = fuzz.trimf(self.side_diff.universe, [0.05, 0.22, 0.55])
        self.side_diff["much_closer_right"] = fuzz.trapmf(self.side_diff.universe, [0.35, 0.7, 2.5, 2.5])

        self.min_side["danger_close"] = fuzz.trapmf(self.min_side.universe, [0.0, 0.0, 0.40, 0.58])
        self.min_side["safe"] = fuzz.trapmf(self.min_side.universe, [0.45, 0.65, self.max_dist, self.max_dist])

        st_low = max(0.05, self.side_thresh - 0.15)
        st_mid = max(0.15, self.side_thresh - 0.05)
        st_hi = min(self.max_dist - 0.2, self.side_thresh + 0.15)
        st_top = min(self.max_dist - 0.05, self.side_thresh + 0.25)
        self.max_side["both_in_bay"] = fuzz.trapmf(self.max_side.universe, [0.0, 0.0, st_low, st_hi])
        self.max_side["outside_bay"] = fuzz.trapmf(
            self.max_side.universe, [st_mid, st_top, self.max_dist, self.max_dist]
        )

        self.steer["hard_right"] = fuzz.trapmf(self.steer.universe, [-1.1, -1.1, -0.80, -0.45])
        self.steer["right"] = fuzz.trimf(self.steer.universe, [-0.60, -0.32, -0.05])
        self.steer["straight"] = fuzz.trimf(self.steer.universe, [-0.12, 0.0, 0.12])
        self.steer["left"] = fuzz.trimf(self.steer.universe, [0.05, 0.32, 0.60])
        self.steer["hard_left"] = fuzz.trapmf(self.steer.universe, [0.45, 0.80, 1.1, 1.1])

        sd, mn, mx, st = self.side_diff, self.min_side, self.max_side, self.steer
        engaged = mx["both_in_bay"] | mn["danger_close"]
        self.steer_rules = [
            ctrl.Rule(engaged & sd["much_closer_left"], st["hard_right"]),
            ctrl.Rule(engaged & sd["closer_left"], st["right"]),
            ctrl.Rule(engaged & sd["centered"], st["straight"]),
            ctrl.Rule(engaged & sd["closer_right"], st["left"]),
            ctrl.Rule(engaged & sd["much_closer_right"], st["hard_left"]),
            ctrl.Rule(mx["outside_bay"] & mn["safe"], st["straight"]),
        ]
        self.steer_sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(self.steer_rules))

    def compute(
        self, wn_dist: float, en_dist: float, rear_side_dist: float, depth_clearance: float
    ) -> tuple[float, float]:
        """Return (forward_speed, steer) directly from proximity sensor measurements."""
        front_side_dist = min(wn_dist, en_dist)
        self.speed_sim.input["front_side_dist"] = float(np.clip(front_side_dist, 0.0, self.max_dist))
        self.speed_sim.input["rear_side_dist"] = float(np.clip(rear_side_dist, 0.0, self.max_dist))
        self.speed_sim.input["depth_clearance"] = float(np.clip(depth_clearance, 0.0, self.max_dist))
        self.speed_sim.compute()
        fwd = float(self.speed_sim.output["forward_speed"])

        self.steer_sim.input["side_diff"] = float(np.clip(wn_dist - en_dist, -2.5, 2.5))
        self.steer_sim.input["min_side"] = float(np.clip(min(wn_dist, en_dist), 0.0, self.max_dist))
        self.steer_sim.input["max_side"] = float(np.clip(max(wn_dist, en_dist), 0.0, self.max_dist))
        self.steer_sim.compute()
        steer = float(self.steer_sim.output["steer"])
        return fwd, steer

    def plot(self, save_path: str | None = None, show: bool = False):
        _plot_vars(
            [
                (self.front_side_dist, "Front Side Distance min(EN, WN) [m]"),
                (self.rear_side_dist, "Rear Side Distance (rear_side_dist) [m]"),
                (self.depth_clearance, f"Full-Depth Clearance (clear_thresh={self.clear_thresh:.1f}m) [m]"),
                (self.forward_speed, "Forward Speed Command (forward_speed)"),
                (self.side_diff, "Side Balance Error WN - EN (side_diff) [m]"),
                (self.min_side, "Closest Side Distance min(WN, EN) [m]"),
                (self.max_side, f"Farthest Side Distance max(WN, EN) (side_thresh={self.side_thresh:.2f}m) [m]"),
                (self.steer, "Differential Steering Command (steer)"),
            ],
            save_path=save_path,
            show=show,
        )


class ParallelHeadingFuzzyController:
    """
    3-input Mamdani FIS for rotating left ~90 deg inside the right parallel gap
    to align parallel with the lane between the front car (R3) and rear car (R2).

    Inputs:
        - front_max: max(NE, NW) [m] in [0.0, max_dist]
        - rear_min: min(SE, SW) [m] in [0.0, max_dist]
        - front_diff: NE - NW [m] in [-2.5, 2.5]
    Output:
        - turn_cmd: in-place rotation speed in [-4.0, 4.0]
                    (positive -> turn left, negative -> turn right)
    """

    def __init__(self, max_dist: float = 5.0):
        self.max_dist = max_dist
        self.front_max = ctrl.Antecedent(np.linspace(0.0, max_dist, 101), "front_max")
        self.rear_min = ctrl.Antecedent(np.linspace(0.0, max_dist, 101), "rear_min")
        self.front_diff = ctrl.Antecedent(np.linspace(-2.5, 2.5, 251), "front_diff")
        self.turn_cmd = ctrl.Consequent(np.linspace(-4.0, 4.0, 161), "turn_cmd")

        self.front_max["close"] = fuzz.trapmf(self.front_max.universe, [0.0, 0.0, 2.3, 2.7])
        self.front_max["open"] = fuzz.trapmf(self.front_max.universe, [2.4, 2.9, max_dist, max_dist])

        self.rear_min["close"] = fuzz.trapmf(self.rear_min.universe, [0.0, 0.0, 2.2, 2.6])
        self.rear_min["open"] = fuzz.trapmf(self.rear_min.universe, [2.3, 2.8, max_dist, max_dist])

        self.front_diff["much_left"] = fuzz.trapmf(self.front_diff.universe, [-2.5, -2.5, -0.70, -0.28])
        self.front_diff["slightly_left"] = fuzz.trimf(self.front_diff.universe, [-0.45, -0.20, -0.06])
        self.front_diff["aligned"] = fuzz.trimf(self.front_diff.universe, [-0.14, 0.0, 0.14])
        self.front_diff["slightly_right"] = fuzz.trimf(self.front_diff.universe, [0.06, 0.20, 0.45])
        self.front_diff["much_right"] = fuzz.trapmf(self.front_diff.universe, [0.28, 0.70, 2.5, 2.5])

        self.turn_cmd["fast_right"] = fuzz.trapmf(self.turn_cmd.universe, [-4.0, -4.0, -2.9, -2.1])
        self.turn_cmd["slow_right"] = fuzz.trimf(self.turn_cmd.universe, [-2.5, -1.8, -0.9])
        self.turn_cmd["stop"] = fuzz.trimf(self.turn_cmd.universe, [-0.35, 0.0, 0.35])
        self.turn_cmd["slow_left"] = fuzz.trimf(self.turn_cmd.universe, [0.9, 1.8, 2.5])
        self.turn_cmd["fast_left"] = fuzz.trapmf(self.turn_cmd.universe, [2.1, 2.9, 4.0, 4.0])

        fm, rm, fd, tc = self.front_max, self.rear_min, self.front_diff, self.turn_cmd
        self.rules = [
            ctrl.Rule(fm["open"], tc["fast_left"]),
            ctrl.Rule(fm["close"] & rm["open"], tc["slow_left"]),
            ctrl.Rule(fm["close"] & rm["close"] & fd["much_right"], tc["fast_left"]),
            ctrl.Rule(fm["close"] & rm["close"] & fd["slightly_right"], tc["slow_left"]),
            ctrl.Rule(fm["close"] & rm["close"] & fd["aligned"], tc["stop"]),
            ctrl.Rule(fm["close"] & rm["close"] & fd["slightly_left"], tc["slow_right"]),
            ctrl.Rule(fm["close"] & rm["close"] & fd["much_left"], tc["fast_right"]),
        ]
        self.sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(self.rules))

    def compute(self, ne_dist: float, nw_dist: float, se_dist: float, sw_dist: float) -> float:
        """Return in-place rotation command from NE, NW, SE, and SW sensor readings [m]."""
        self.sim.input["front_max"] = float(np.clip(max(ne_dist, nw_dist), 0.0, self.max_dist))
        self.sim.input["rear_min"] = float(np.clip(min(se_dist, sw_dist), 0.0, self.max_dist))
        self.sim.input["front_diff"] = float(np.clip(ne_dist - nw_dist, -2.5, 2.5))
        self.sim.compute()
        return float(self.sim.output["turn_cmd"])

    def plot(self, save_path: str | None = None, show: bool = False):
        _plot_vars(
            [
                (self.front_max, "Front Car Detection max(NE, NW) [m]"),
                (self.rear_min, "Rear Car Detection min(SE, SW) [m]"),
                (self.front_diff, "Front Symmetry Error NE - NW (front_diff) [m]"),
                (self.turn_cmd, "In-Place Turn Command (turn_cmd)"),
            ],
            save_path=save_path,
            show=show,
        )


class ParallelAlignFuzzyController:
    """
    Mamdani FIS for centering a tank longitudinally between a front car
    and a rear car inside a parallel parking spot.

    Input:
        - fb_diff: front_dist - rear_dist [m] in [-2.5, 2.5]
    Output:
        - move_cmd: longitudinal drive command in [-4.0, 4.0]
                    (positive -> forward, negative -> backward)
    """

    def __init__(self):
        self.fb_diff = ctrl.Antecedent(np.linspace(-2.5, 2.5, 251), "fb_diff")
        self.move_cmd = ctrl.Consequent(np.linspace(-4.0, 4.0, 161), "move_cmd")

        self.fb_diff["rear_much_more"] = fuzz.trapmf(self.fb_diff.universe, [-2.5, -2.5, -0.7, -0.3])
        self.fb_diff["rear_more"] = fuzz.trimf(self.fb_diff.universe, [-0.50, -0.24, -0.07])
        self.fb_diff["balanced"] = fuzz.trimf(self.fb_diff.universe, [-0.14, 0.0, 0.14])
        self.fb_diff["front_more"] = fuzz.trimf(self.fb_diff.universe, [0.07, 0.24, 0.50])
        self.fb_diff["front_much_more"] = fuzz.trapmf(self.fb_diff.universe, [0.3, 0.7, 2.5, 2.5])

        self.move_cmd["backward"] = fuzz.trapmf(self.move_cmd.universe, [-4.0, -4.0, -2.5, -1.5])
        self.move_cmd["slow_backward"] = fuzz.trimf(self.move_cmd.universe, [-2.0, -1.0, -0.1])
        self.move_cmd["stop"] = fuzz.trimf(self.move_cmd.universe, [-0.4, 0.0, 0.4])
        self.move_cmd["slow_forward"] = fuzz.trimf(self.move_cmd.universe, [0.1, 1.0, 2.0])
        self.move_cmd["forward"] = fuzz.trapmf(self.move_cmd.universe, [1.5, 2.5, 4.0, 4.0])

        d, m = self.fb_diff, self.move_cmd
        self.rules = [
            ctrl.Rule(d["rear_much_more"], m["backward"]),
            ctrl.Rule(d["rear_more"], m["slow_backward"]),
            ctrl.Rule(d["balanced"], m["stop"]),
            ctrl.Rule(d["front_more"], m["slow_forward"]),
            ctrl.Rule(d["front_much_more"], m["forward"]),
        ]
        self.sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(self.rules))

    def compute(self, front_dist: float, rear_dist: float) -> float:
        """Return longitudinal drive command from front and rear distances [m]."""
        diff = float(np.clip(front_dist - rear_dist, -2.5, 2.5))
        self.sim.input["fb_diff"] = diff
        self.sim.compute()
        return float(self.sim.output["move_cmd"])

    def plot(self, save_path: str | None = None, show: bool = False):
        _plot_vars(
            [
                (self.fb_diff, "Front - Rear Distance Error (fb_diff) [m]"),
                (self.move_cmd, "Longitudinal Drive Command (move_cmd)"),
            ],
            save_path=save_path,
            show=show,
        )


if __name__ == "__main__":
    ex2_dir = os.path.dirname(os.path.abspath(__file__))
    ApproachFuzzyController().plot(save_path=os.path.join(ex2_dir, "approach_mf.png"))
    LeftTurnFuzzyController().plot(save_path=os.path.join(ex2_dir, "left_turn_mf.png"))
    RightTurnFuzzyController().plot(save_path=os.path.join(ex2_dir, "right_turn_mf.png"))
    BayEntryFuzzyController().plot(save_path=os.path.join(ex2_dir, "bay_entry_mf.png"))
    ParallelHeadingFuzzyController().plot(save_path=os.path.join(ex2_dir, "parallel_heading_mf.png"))
    ParallelAlignFuzzyController().plot(save_path=os.path.join(ex2_dir, "parallel_align_mf.png"))
