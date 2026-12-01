"""TGPO baseline for simulation_reach_avoid_disordered.
Task: reach-avoid, three goals, each reached within its window; circular obstacles (paper column Three).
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
    from cbf_functions_rl import h_x_jax                    # the CBF that rl.py logs
finally:
    sys.path.remove(mppi_path)

scenario = get_scenario("reach_avoid_simple")
evaluator = STLEvaluator(scenario.obstacles, scenario.subgoals)    # as our training (train.py): last-step reward, elite ranking
T, DT = int(round(float(C.TIME_SCALE))), float(C.DT)
# start set (x, y, heading, speed), as rl.py
INIT_RANGES = ((-6.0, -5.0), (-6.0, -5.0), (-np.pi, np.pi), 0.0)


def build_spec():
    """F G_i in its window for each goal; circular obstacles and the circular workspace on [0, T]"""
    g, obs, R = np.asarray(scenario.subgoals, np.float32), np.asarray(scenario.obstacles, np.float32), float(C.X_LIMIT)
    b = Builder(T)
    for i, row in enumerate(g):
        lo, hi = C.CUSTOM_TIME_WINDOWS[int(row[3])]
        j = b.tvar(f"t_F(G{i})", lo, hi)
        b.subgoal(f"G{i}", (j, 0), (j, 0))
    b.invariant("obstacles", (None, 0), (None, T))
    b.invariant("workspace", (None, 0), (None, T))
    gc, gr, oc, orad = jnp.array(g[:, :2]), jnp.array(g[:, 2]), jnp.array(obs[:, :2]), jnp.array(obs[:, 2])

    def ap(phys, k):
        p = phys[:2]
        dist = jnp.linalg.norm(p - gc, axis=-1)
        inv = [jnp.min(jnp.linalg.norm(p - oc, axis=-1) - orad - 0.2), R - jnp.linalg.norm(p) - 0.2]
        return jnp.concatenate([gr - dist, jnp.stack(inv)])
    return b.build(ap)


def robustness(stl_traj):
    """the STL robustness of the 0.2 s samples, as rl.py computes it (the RLtrain evaluator); no parts"""
    return float(evaluator.evaluate(jnp.asarray(stl_traj)[None])[0]), None


# ---------------- deployment as rl.py (rl_tgpo.py): goal check, summary extras, plots ----------------
# as rl.py's controller.subgoals and .obstacles
GOALS, OBSTACLES = np.array(scenario.subgoals), np.array(scenario.obstacles)
INIT_REACH_FLAGS = jnp.zeros(len(GOALS), dtype=bool)    # CBF reach flags at time 0, as rl.py
PLOT_NAMES = ("v_t.pdf", "v_c.pdf")    # trajectory, CBF
# goals that count only after HOLD_STEPS RL steps in them (rl.py's stay check); goal names of rl.py's reach line (None: "Goal i")
HOLD_GOALS, HOLD_STEPS, GOAL_NAMES = (), 0, None


def goal_dist(xy, k):
    """distances of the positions xy at the plant steps k (0.02 s) to each goal centre, as rl.py's goal check"""
    return np.stack([np.linalg.norm(xy - g[:2], axis=1) for g in GOALS], axis=1)


def report(stl_traj, rho_parts):
    """rl.py's extra summary lines: none here"""
    return []


def plot_extras(goal_times):
    """rl.py's extra arguments of plot_static_trajectory: none here"""
    return {}
