"""TGPO baseline for simulation_overtake_normal.
Task: overtaking, four goals that move with their vehicles; right-lane keeping in the last 5 s (paper column Five).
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

scenario = get_scenario("dynamic_overtaking")
evaluator = STLEvaluator(scenario.dynamic_obs_params, scenario.subgoals)    # as our training (train.py): last-step reward, elite ranking
T, DT = int(round(float(C.TIME_SCALE))), float(C.DT)
# start set (x, y, heading, speed), as rl.py
INIT_RANGES = ((0.0, 1.0), (0.6, 1.4), (0.0, np.pi / 4.0), 1.0)


def build_spec():
    """F G_i in its window for each goal (the goals move with their vehicles); right-lane keeping on the fixed LANE_KEEP_WINDOW
    (a region G: in the lane at both ends of the window); road and vehicles on [0, T]"""
    g, veh = np.asarray(scenario.subgoals, np.float32), np.asarray(scenario.dynamic_obs_params, np.float32)
    b = Builder(T)
    for i, row in enumerate(g):
        lo, hi = C.CUSTOM_TIME_WINDOWS[int(row[3])]
        j = b.tvar(f"t_F(G{i})", lo, hi)
        b.subgoal(f"G{i}", (j, 0), (j, 0))
    lo, hi = C.LANE_KEEP_WINDOW
    b.subgoal("right lane", (None, int(round(lo))), (None, min(int(round(hi)), T - 1)))
    b.invariant("road", (None, 0), (None, T))
    b.invariant("vehicles", (None, 0), (None, T))
    off, gy, gr, ref = jnp.array(g[:, 0]), jnp.array(g[:, 1]), jnp.array(g[:, 2]), jnp.array(g[:, 4].astype(np.int32))
    vx0, vy, vvx = jnp.array(veh[:, 0]), jnp.array(veh[:, 1]), jnp.array(veh[:, 2])

    def ap(phys, k):
        p, t = phys[:2], k * DT
        vx = vx0 + vvx * t
        goals = gr - jnp.hypot(p[0] - vx[ref] - off, p[1] - gy)
        lane = 0.5 - jnp.abs(p[1] - 1.0)     # right lane, y in [0.5, 1.5]
        inv = [1.5 - jnp.abs(p[1] - 2.0), jnp.min(jnp.hypot(p[0] - vx, p[1] - vy) - 1.0)]
        return jnp.concatenate([goals, lane[None], jnp.stack(inv)])
    return b.build(ap)


def robustness(stl_traj):
    """the STL robustness of the 0.2 s samples, exactly as rl.py computes it: road, vehicles, each goal within its window
    (relative to its vehicle), the right lane on LANE_KEEP_WINDOW; no parts"""
    obs = np.array(scenario.dynamic_obs_params)
    i = np.arange(len(stl_traj))
    obs_x = obs[:, 0] + obs[:, 2] * DT * i[:, None]
    rho = [np.min(1.5 - np.abs(stl_traj[:, 1] - 2.0)), np.min(np.hypot(stl_traj[:, None, 0] - obs_x, stl_traj[:, None, 1] - obs[:, 1]) - 1.0)]
    for g in np.array(scenario.subgoals):
        lo, hi = C.CUSTOM_TIME_WINDOWS[int(g[3])]
        w, ref = (i >= lo) & (i <= hi), int(g[4])
        rho.append(np.max(g[2] - np.hypot(stl_traj[w, 0] - obs_x[w, ref] - g[0], stl_traj[w, 1] - g[1])))
    lo, hi = C.LANE_KEEP_WINDOW
    rho.append(np.min(0.5 - np.abs(stl_traj[(i >= lo) & (i <= hi), 1] - 1.0)))
    return float(min(rho)), None


# ---------------- deployment as rl.py (rl_tgpo.py): goal check, summary extras, plots ----------------
# as rl.py's controller.subgoals and .obs_params
GOALS, OBSTACLES = np.array(scenario.subgoals), np.array(scenario.dynamic_obs_params)
INIT_REACH_FLAGS = jnp.zeros(len(GOALS), dtype=bool)    # CBF reach flags at time 0, as rl.py
PLOT_NAMES = ("tt.pdf", "tc.pdf")    # trajectory, CBF
# goals that count only after HOLD_STEPS RL steps in them (rl.py's stay check); goal names of rl.py's reach line (None: "Goal i")
HOLD_GOALS, HOLD_STEPS, GOAL_NAMES = (), 0, None


def goal_dist(xy, k):
    """distances of the positions xy at the plant steps k (0.02 s) to each goal centre, as rl.py's goal check
    (the goals move with their vehicles)"""
    return np.stack([np.hypot(xy[:, 0] - OBSTACLES[int(g[4]), 0] - OBSTACLES[int(g[4]), 2] * mppi_cfg.dt * k - g[0], xy[:, 1] - g[1])
                     for g in GOALS], axis=1)


def report(stl_traj, rho_parts):
    """rl.py's extra summary lines: none here"""
    return []


def plot_extras(goal_times):
    """rl.py's extra arguments of plot_static_trajectory: the goal times and the lane keeping window"""
    return dict(goal_times=goal_times, lane_window=np.array(C.LANE_KEEP_WINDOW) * C.DT)
