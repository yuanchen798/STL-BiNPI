"""TGPO baseline for simulation_maze_until_stay.
Task: (not G1) U G0, G1 reached and held 5 s, G2; walls, one moving obstacle.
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
    from utils.stljax_evaluator import STLEvaluator, DYN_OBS_PARAMS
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

scenario = get_scenario("local_minima_trap")
evaluator = STLEvaluator(scenario.obstacles, scenario.subgoals)    # as our training (train.py): last-step reward, elite ranking
T, DT = int(round(float(C.TIME_SCALE))), float(C.DT)
# start set (x, y, heading, speed), as rl.py
INIT_RANGES = ((9.0, 11.5), (0.5, 1.5), (-np.pi, np.pi), 0.0)


def build_spec():
    """(not G1) U G0: t_U(G0), not G1 on [0, t_U(G0)]; F G_[0, HOLD_STEPS] G1: in G1 at t_F(G1) and t_F(G1) + HOLD_STEPS;
    F G2; walls (boxes), the moving obstacle (triangle wave in y) and the rectangular workspace on [0, T]"""
    g, boxes = np.asarray(scenario.subgoals, np.float32), np.asarray(scenario.obstacles, np.float32)
    dyn = np.asarray(DYN_OBS_PARAMS, np.float32)     # x, y_min, y_max, speed, radius, offset
    b = Builder(T)
    until, avoid, hold = C.UNTIL_GOAL, C.AVOID_GOAL, C.HOLD_GOAL
    for i, row in enumerate(g):     # time variable i belongs to goal i
        lo, hi = C.CUSTOM_TIME_WINDOWS[int(row[3])]
        j = b.tvar(f"t_U(G{i})" if i == until else f"t_F(G{i})", lo, hi)
        b.subgoal(f"G{i}", (j, 0), (j, C.HOLD_STEPS if i == hold else 0))
    for name in ("walls", "moving obstacles", "workspace"):
        b.invariant(name, (None, 0), (None, T))
    b.invariant(f"not G{avoid}", (None, 0), (until, 0))
    gc, gr = jnp.array(g[:, :2]), jnp.array(g[:, 2])
    bc, bh = jnp.array(boxes[:, :2]), jnp.array(boxes[:, 2:] / 2.0)
    dx, dy0, dy1, dsp, drad, doff = (jnp.array(dyn[:, i]) for i in range(6))
    ws = jnp.array([12.0, 10.0])     # workspace [0, 12] x [0, 10]

    def ap(phys, k):
        p = phys[:2]
        dist = jnp.linalg.norm(p - gc, axis=-1)
        d = jnp.abs(p - bc) - bh
        sdf = jnp.linalg.norm(jnp.maximum(d, 0.0), axis=-1) + jnp.minimum(jnp.max(d, axis=-1), 0.0)
        length = dy1 - dy0
        mod = (k * DT * dsp + doff) % (2.0 * length)
        y_dyn = jnp.where(mod <= length, dy0 + mod, dy1 - (mod - length))
        dyn_margin = jnp.min(jnp.hypot(p[0] - dx, p[1] - y_dyn) - (0.2 + drad))
        inv = [jnp.min(sdf) - 0.2, dyn_margin, jnp.minimum(jnp.min(p), jnp.min(ws - p)) - 0.2, dist[avoid] - gr[avoid] - 0.2]
        return jnp.concatenate([gr - dist, jnp.stack(inv)])
    return b.build(ap)


def robustness(stl_traj):
    """the STL robustness of the 0.2 s samples, as rl.py computes it (the RLtrain evaluator); no parts"""
    return float(evaluator.evaluate(jnp.asarray(stl_traj)[None])[0]), None


# ---------------- deployment as rl.py (rl_tgpo.py): goal check, summary extras, plots ----------------
# as rl.py's controller.subgoals and .obstacles
GOALS, OBSTACLES = np.array(scenario.subgoals), np.array(scenario.obstacles)
PLOT_NAMES = ("tt.pdf", "tc.pdf")    # trajectory, CBF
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
