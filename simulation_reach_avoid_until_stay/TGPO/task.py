"""TGPO baseline for simulation_reach_avoid_until_stay.
Task: (not G1) U G0, G1 reached and held 5 s, G2; circular obstacles.
This file is the configuration's own part: RLtrain scenario, training dynamics and STL evaluator, the MPPI plant and CBF, start
set, the decomposition of its STL, and its robustness, goal check, summary extras and plots as rl.py has them.
TGPO/core.py and rl_tgpo.py are the same in every configuration."""
import os
import sys
import numpy as np
import jax.numpy as jnp
from TGPO.core import Builder

DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = os.path.basename(DIR)

# RLtrain and MPPI both define a module named config: imported one after the other, as rlmppi.py does
rltrain_path = os.path.join(DIR, "RLtrain")
sys.path.insert(0, rltrain_path)
try:
    sys.modules.pop("config", None)
    from config import TGPOConfig as C
    from envs.scenarios import get_scenario
    from envs.dynamics import unicycle_step                 # training dynamics, action in [-1, 1]
    from utils.stljax_evaluator import STLEvaluator
finally:
    sys.path.remove(rltrain_path)
    sys.modules.pop("config", None)
mppi_path = os.path.join(DIR, "MPPI")
sys.path.insert(0, mppi_path)
try:
    import config as mppi_cfg
    from model import jax_dynamics as plant_step            # deployment plant, as rl.py
    from cbf_functions_rl import h_x_jax, INIT_REACH_FLAGS  # the CBF that rl.py logs, its reach flags at time 0
finally:
    sys.path.remove(mppi_path)

scenario = get_scenario("reach_avoid_simple")
evaluator = STLEvaluator(scenario.obstacles, scenario.subgoals)    # as our training (train.py): last-step reward, elite ranking
T, DT = int(round(float(C.TIME_SCALE))), float(C.DT)
# start set (x, y, heading, speed), as rl.py
INIT_RANGES = ((-6.0, -5.0), (-6.0, -5.0), (-np.pi, np.pi), 0.0)


def build_spec():
    """(not G1) U G0: t_U(G0), not G1 on [0, t_U(G0)]; F G_[0, HOLD_STEPS] G1: in G1 at t_F(G1) and t_F(G1) + HOLD_STEPS;
    F G2; circular obstacles and the circular workspace on [0, T]"""
    g, obs, R = np.asarray(scenario.subgoals, np.float32), np.asarray(scenario.obstacles, np.float32), float(C.X_LIMIT)
    b = Builder(T)
    until, avoid, hold = C.UNTIL_GOAL, C.AVOID_GOAL, C.HOLD_GOAL
    for i, row in enumerate(g):     # time variable i belongs to goal i
        lo, hi = C.CUSTOM_TIME_WINDOWS[int(row[3])]
        j = b.tvar(f"t_U(G{i})" if i == until else f"t_F(G{i})", lo, hi)
        b.subgoal(f"G{i}", (j, 0), (j, C.HOLD_STEPS if i == hold else 0))
    b.invariant("obstacles", (None, 0), (None, T))
    b.invariant("workspace", (None, 0), (None, T))
    b.invariant(f"not G{avoid}", (None, 0), (until, 0))
    gc, gr, oc, orad = jnp.array(g[:, :2]), jnp.array(g[:, 2]), jnp.array(obs[:, :2]), jnp.array(obs[:, 2])

    def ap(phys, k):
        p = phys[:2]
        dist = jnp.linalg.norm(p - gc, axis=-1)
        inv = [jnp.min(jnp.linalg.norm(p - oc, axis=-1) - orad - 0.2), R - jnp.linalg.norm(p) - 0.2, dist[avoid] - gr[avoid] - 0.2]
        return jnp.concatenate([gr - dist, jnp.stack(inv)])
    return b.build(ap)


def robustness(stl_traj):
    """the STL robustness of the 0.2 s samples, as rl.py computes it (the RLtrain evaluator); no parts"""
    return float(evaluator.evaluate(jnp.asarray(stl_traj)[None])[0]), None


# ---------------- deployment as rl.py (rl_tgpo.py): goal check, summary extras, plots ----------------
# as rl.py's controller.subgoals and .obstacles
GOALS, OBSTACLES = np.array(scenario.subgoals), np.array(scenario.obstacles)
PLOT_NAMES = ("v_t.pdf", "v_c.pdf")    # trajectory, CBF
# goals that count only after HOLD_STEPS RL steps in them (rl.py's stay check); goal names of rl.py's reach line (None: "Goal i")
HOLD_GOALS, HOLD_STEPS, GOAL_NAMES = (C.HOLD_GOAL,), C.HOLD_STEPS, None


def goal_dist(xy, k):
    """distances of the positions xy at the plant steps k (0.02 s) to each goal centre, as rl.py's goal check"""
    return np.stack([np.linalg.norm(xy - g[:2], axis=1) for g in GOALS], axis=1)


def report(stl_traj, rho_parts):
    """rl.py's extra summary line: the first stay in the hold goal ([first, last] s of the run)"""
    import animation        # this folder's plotting module (matplotlib), needed only at deployment
    stay = animation.first_stay(stl_traj[:, :2], GOALS[C.HOLD_GOAL], *np.array(C.CUSTOM_TIME_WINDOWS[C.HOLD_GOAL]) * C.DT, C.DT)
    return [f"G{C.HOLD_GOAL} Stay [s]                      : {stay}"]


def plot_extras(goal_times):
    """rl.py's extra arguments of plot_static_trajectory: none here"""
    return {}
