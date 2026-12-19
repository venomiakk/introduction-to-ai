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
    Mamdani FIS for smoothly approaching and stopping opposite a parking spot.

    Input:
        - dist_to_spot: remaining distance [m] in [0.0, max_err]
    Output:
        - forward_speed: forward drive command in [-1.0, 5.5]
    """

    def __init__(self, max_err: float = 3.0):
        self.max_err = max_err
        self.dist_to_spot = ctrl.Antecedent(np.linspace(0.0, max_err, 151), "dist_to_spot")
        self.forward_speed = ctrl.Consequent(np.linspace(-1.0, 5.5, 131), "forward_speed")

        self.dist_to_spot["at_spot"] = fuzz.trapmf(self.dist_to_spot.universe, [0.0, 0.0, 0.02, 0.12])
        self.dist_to_spot["close"] = fuzz.trimf(self.dist_to_spot.universe, [0.06, 0.35, 0.80])
        self.dist_to_spot["far"] = fuzz.trapmf(self.dist_to_spot.universe, [0.55, 1.00, max_err, max_err])

        self.forward_speed["stop"] = fuzz.trimf(self.forward_speed.universe, [-1.0, 0.0, 1.0])
        self.forward_speed["slow"] = fuzz.trimf(self.forward_speed.universe, [0.6, 2.0, 3.4])
        self.forward_speed["medium"] = fuzz.trapmf(self.forward_speed.universe, [2.8, 4.2, 5.5, 5.5])

        d, v = self.dist_to_spot, self.forward_speed
        self.rules = [
            ctrl.Rule(d["at_spot"], v["stop"]),
            ctrl.Rule(d["close"], v["slow"]),
            ctrl.Rule(d["far"], v["medium"]),
        ]
        self.sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(self.rules))

    def compute(self, dist_to_spot: float) -> float:
        """Return forward drive command from remaining distance to target spot [m]."""
        self.sim.input["dist_to_spot"] = float(np.clip(dist_to_spot, 0.0, self.max_err))
        self.sim.compute()
        return float(self.sim.output["forward_speed"])

    def plot(self, save_path: str | None = None, show: bool = False):
        _plot_vars(
            [
                (self.dist_to_spot, "Remaining Distance to Spot (dist_to_spot) [m]"),
                (self.forward_speed, "Forward Speed Command (forward_speed)"),
            ],
            save_path=save_path,
            show=show,
        )


class TurnAlignFuzzyController:
    """
    Mamdani FIS for in-place turning and heading alignment using front sensor difference.

    Input:
        - front_diff: sensor difference [m] in [-2.5, 2.5]
                      (positive -> turn left, negative -> turn right)
    Output:
        - turn_cmd: in-place rotation speed in [-4.0, 4.0]
                    (positive -> turn left, negative -> turn right)
    """

    def __init__(self):
        self.front_diff = ctrl.Antecedent(np.linspace(-2.5, 2.5, 251), "front_diff")
        self.turn_cmd = ctrl.Consequent(np.linspace(-4.0, 4.0, 161), "turn_cmd")

        self.front_diff["much_left"] = fuzz.trapmf(self.front_diff.universe, [-2.5, -2.5, -0.7, -0.28])
        self.front_diff["slightly_left"] = fuzz.trimf(self.front_diff.universe, [-0.45, -0.20, -0.05])
        self.front_diff["aligned"] = fuzz.trimf(self.front_diff.universe, [-0.12, 0.0, 0.12])
        self.front_diff["slightly_right"] = fuzz.trimf(self.front_diff.universe, [0.05, 0.20, 0.45])
        self.front_diff["much_right"] = fuzz.trapmf(self.front_diff.universe, [0.28, 0.7, 2.5, 2.5])

        self.turn_cmd["fast_right"] = fuzz.trapmf(self.turn_cmd.universe, [-4.0, -4.0, -2.8, -1.6])
        self.turn_cmd["slow_right"] = fuzz.trimf(self.turn_cmd.universe, [-2.0, -1.0, -0.1])
        self.turn_cmd["stop"] = fuzz.trimf(self.turn_cmd.universe, [-0.35, 0.0, 0.35])
        self.turn_cmd["slow_left"] = fuzz.trimf(self.turn_cmd.universe, [0.1, 1.0, 2.0])
        self.turn_cmd["fast_left"] = fuzz.trapmf(self.turn_cmd.universe, [1.6, 2.8, 4.0, 4.0])

        fd, tc = self.front_diff, self.turn_cmd
        self.rules = [
            ctrl.Rule(fd["much_left"], tc["fast_right"]),
            ctrl.Rule(fd["slightly_left"], tc["slow_right"]),
            ctrl.Rule(fd["aligned"], tc["stop"]),
            ctrl.Rule(fd["slightly_right"], tc["slow_left"]),
            ctrl.Rule(fd["much_right"], tc["fast_left"]),
        ]
        self.sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(self.rules))

    def compute(self, pos_dist: float, neg_dist: float) -> float:
        """Return in-place rotation command from (pos_dist - neg_dist) [m]."""
        diff = float(np.clip(pos_dist - neg_dist, -2.5, 2.5))
        self.sim.input["front_diff"] = diff
        self.sim.compute()
        return float(self.sim.output["turn_cmd"])

    def plot(self, save_path: str | None = None, show: bool = False):
        _plot_vars(
            [
                (self.front_diff, "Front Symmetry Error (front_diff) [m]"),
                (self.turn_cmd, "In-Place Turn Command (turn_cmd)"),
            ],
            save_path=save_path,
            show=show,
        )


class BayEntryFuzzyController:
    """
    Mamdani FIS for entering, centering, and stopping inside a parking bay
    between two flanking cars using distance sensors only.

    Inputs:
        - front_side_dist: min(EN, WN) [m] in [0.0, max_dist]
        - rear_side_dist: rear side clearance [m] in [0.0, max_dist]
        - side_diff: left_dist - right_dist [m] in [-2.5, 2.5]

    Outputs:
        - forward_speed: forward drive command in [-1.0, 4.0]
        - steer: differential steering command in [-1.1, 1.1]
                 (positive -> steer left, negative -> steer right)
    """

    def __init__(self, max_dist: float = 5.0, inside_dist: float = 0.85):
        self.max_dist = max_dist
        self.inside_dist = inside_dist
        self._build_speed_fis()
        self._build_steer_fis()

    def _build_speed_fis(self):
        self.front_side_dist = ctrl.Antecedent(np.linspace(0.0, self.max_dist, 101), "front_side_dist")
        self.rear_side_dist = ctrl.Antecedent(np.linspace(0.0, self.max_dist, 101), "rear_side_dist")
        self.forward_speed = ctrl.Consequent(np.linspace(-1.0, 4.0, 101), "forward_speed")

        d_in = self.inside_dist

        self.front_side_dist["inside"] = fuzz.trapmf(
            self.front_side_dist.universe, [0.0, 0.0, max(0.2, d_in), min(self.max_dist, d_in + 0.50)]
        )
        self.front_side_dist["outside"] = fuzz.trapmf(
            self.front_side_dist.universe,
            [min(self.max_dist - 0.5, d_in + 0.15), min(self.max_dist - 0.1, d_in + 0.75), self.max_dist, self.max_dist],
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

        self.forward_speed["stop"] = fuzz.trimf(self.forward_speed.universe, [-1.0, 0.0, 1.0])
        self.forward_speed["slow"] = fuzz.trimf(self.forward_speed.universe, [0.5, 1.6, 2.7])
        self.forward_speed["medium"] = fuzz.trapmf(self.forward_speed.universe, [2.2, 3.0, 4.0, 4.0])

        fs, rs, v = self.front_side_dist, self.rear_side_dist, self.forward_speed
        self.speed_rules = [
            ctrl.Rule(rs["inside"], v["stop"]),
            ctrl.Rule(rs["entering"], v["slow"]),
            ctrl.Rule(fs["inside"] & rs["outside"], v["slow"]),
            ctrl.Rule(fs["outside"] & rs["outside"], v["medium"]),
        ]
        self.speed_sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(self.speed_rules))

    def _build_steer_fis(self):
        self.side_diff = ctrl.Antecedent(np.linspace(-2.5, 2.5, 251), "side_diff")
        self.steer = ctrl.Consequent(np.linspace(-1.1, 1.1, 221), "steer")

        # side_diff = left_dist - right_dist
        # Negative -> closer to left car (steer right, negative)
        # Positive -> closer to right car (steer left, positive)
        self.side_diff["much_closer_left"] = fuzz.trapmf(self.side_diff.universe, [-2.5, -2.5, -0.7, -0.35])
        self.side_diff["closer_left"] = fuzz.trimf(self.side_diff.universe, [-0.55, -0.22, -0.05])
        self.side_diff["centered"] = fuzz.trimf(self.side_diff.universe, [-0.12, 0.0, 0.12])
        self.side_diff["closer_right"] = fuzz.trimf(self.side_diff.universe, [0.05, 0.22, 0.55])
        self.side_diff["much_closer_right"] = fuzz.trapmf(self.side_diff.universe, [0.35, 0.7, 2.5, 2.5])

        self.steer["hard_right"] = fuzz.trapmf(self.steer.universe, [-1.1, -1.1, -0.80, -0.45])
        self.steer["right"] = fuzz.trimf(self.steer.universe, [-0.60, -0.32, -0.05])
        self.steer["straight"] = fuzz.trimf(self.steer.universe, [-0.12, 0.0, 0.12])
        self.steer["left"] = fuzz.trimf(self.steer.universe, [0.05, 0.32, 0.60])
        self.steer["hard_left"] = fuzz.trapmf(self.steer.universe, [0.45, 0.80, 1.1, 1.1])

        sd, st = self.side_diff, self.steer
        self.steer_rules = [
            ctrl.Rule(sd["much_closer_left"], st["hard_right"]),
            ctrl.Rule(sd["closer_left"], st["right"]),
            ctrl.Rule(sd["centered"], st["straight"]),
            ctrl.Rule(sd["closer_right"], st["left"]),
            ctrl.Rule(sd["much_closer_right"], st["hard_left"]),
        ]
        self.steer_sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(self.steer_rules))

    def compute(
        self, left_dist: float, right_dist: float, front_side_dist: float, rear_side_dist: float
    ) -> tuple[float, float]:
        """Return (forward_speed, steer) from distance sensor measurements."""
        self.speed_sim.input["front_side_dist"] = float(np.clip(front_side_dist, 0.0, self.max_dist))
        self.speed_sim.input["rear_side_dist"] = float(np.clip(rear_side_dist, 0.0, self.max_dist))
        self.speed_sim.compute()
        fwd = float(self.speed_sim.output["forward_speed"])

        diff = float(np.clip(left_dist - right_dist, -2.5, 2.5))
        self.steer_sim.input["side_diff"] = diff
        self.steer_sim.compute()
        steer = float(self.steer_sim.output["steer"])
        return fwd, steer

    def plot(self, save_path: str | None = None, show: bool = False):
        _plot_vars(
            [
                (self.front_side_dist, "Front Side Distance (front_side_dist) [m]"),
                (self.rear_side_dist, "Rear Side Distance (rear_side_dist) [m]"),
                (self.forward_speed, "Forward Speed Command (forward_speed)"),
                (self.side_diff, "Side Balance Error (left - right) [m]"),
                (self.steer, "Differential Steering Command (steer)"),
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
        self.fb_diff["rear_more"] = fuzz.trimf(self.fb_diff.universe, [-0.5, -0.22, -0.04])
        self.fb_diff["balanced"] = fuzz.trimf(self.fb_diff.universe, [-0.12, 0.0, 0.12])
        self.fb_diff["front_more"] = fuzz.trimf(self.fb_diff.universe, [0.04, 0.22, 0.5])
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
    TurnAlignFuzzyController().plot(save_path=os.path.join(ex2_dir, "turn_align_mf.png"))
    BayEntryFuzzyController().plot(save_path=os.path.join(ex2_dir, "bay_entry_mf.png"))
    ParallelAlignFuzzyController().plot(save_path=os.path.join(ex2_dir, "parallel_align_mf.png"))
