"""TGPO baseline for simulation_overtake_until_stay.
Task: (right lane) U N0, G0 held 2 s, G1 then (right lane) U N2, G2 held 2 s, G3; right-lane keeping
in the last 5 s.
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
import spec as stl_spec                                     # spec.py of this folder: rl.py's robustness

scenario = get_scenario("dynamic_overtaking")
evaluator = STLEvaluator(scenario.dynamic_obs_params, scenario.subgoals)    # as our training (train.py): last-step reward, elite ranking
T, DT = int(round(float(C.TIME_SCALE))), float(C.DT)
# start set (x, y, heading, speed), as rl.py: y and heading START_Y / START_THETA of RLtrain/config.py
INIT_RANGES = ((0.0, 1.0), C.START_Y, C.START_THETA, 1.0)


def build_spec():
    """(R U N0), F G_[0, HOLD_STEPS] G0, F (G1 and (R U N2)), F G_[0, HOLD_STEPS] G2, F G3 (R = right lane): a time variable per
    goal (t_U for N0 and N2), the right lane on [0, t_U(N0)] and on [t_F(G1), t_U(N2)] as invariants; right-lane keeping on
    the fixed LANE_KEEP_WINDOW (a region G: in the lane at both ends of the window); road and vehicles on [0, T]"""
    g, veh = np.asarray(scenario.subgoals, np.float32), np.asarray(scenario.dynamic_obs_params, np.float32)
    names = list(C.GOAL_NAMES)
    untils = dict(zip(C.UNTIL_GOALS, C.UNTIL_FROM))     # until goal -> goal whose time starts its lane window (-1: time 0)
    holds = set(C.HOLD_GOALS)
    lane_c, lane_w = C.RIGHT_LANE
    b = Builder(T)
    tv = {}
    for i, row in enumerate(g):
        lo, hi = C.CUSTOM_TIME_WINDOWS[int(row[3])]
        tv[i] = b.tvar(f"t_U({names[i]})" if i in untils else f"t_F({names[i]})", lo, hi)
        b.subgoal(names[i], (tv[i], 0), (tv[i], C.HOLD_STEPS if i in holds else 0))
    lo, hi = C.LANE_KEEP_WINDOW
    b.subgoal("right lane", (None, int(round(lo))), (None, min(int(round(hi)), T - 1)))
    b.invariant("road", (None, 0), (None, T))
    b.invariant("vehicles", (None, 0), (None, T))
    for i, start in untils.items():
        b.invariant(f"right lane until {names[i]}", (None, 0) if start < 0 else (tv[start], 0), (tv[i], 0))
    off, gy, gr, ref = jnp.array(g[:, 0]), jnp.array(g[:, 1]), jnp.array(g[:, 2]), jnp.array(g[:, 4].astype(np.int32))
    vx0, vy, vvx = jnp.array(veh[:, 0]), jnp.array(veh[:, 1]), jnp.array(veh[:, 2])
    n_until = len(untils)

    def ap(phys, k):
        p, t = phys[:2], k * DT
        vx = vx0 + vvx * t
        goals = gr - jnp.hypot(p[0] - vx[ref] - off, p[1] - gy)
        lane = lane_w - jnp.abs(p[1] - lane_c)
        inv = [1.5 - jnp.abs(p[1] - 2.0), jnp.min(jnp.hypot(p[0] - vx, p[1] - vy) - 1.0)] + [lane] * n_until
        return jnp.concatenate([goals, lane[None], jnp.stack(inv)])
    return b.build(ap)


def robustness(stl_traj):
    """the STL robustness of the 0.2 s samples and its parts, as rl.py computes them (spec.py of this folder)"""
    return stl_spec.robustness(stl_traj[:, :2], np.array(scenario.dynamic_obs_params), np.array(scenario.subgoals), C, DT)


# ---------------- deployment as rl.py (rl_tgpo.py): goal check, summary extras, plots ----------------
# as rl.py's controller.subgoals and .obs_params
GOALS, OBSTACLES = np.array(scenario.subgoals), np.array(scenario.dynamic_obs_params)
PLOT_NAMES = ("tt.pdf", "tc.pdf")    # trajectory, CBF
# goals that count only after HOLD_STEPS RL steps in them (rl.py's stay check); goal names of rl.py's reach line (None: "Goal i")
HOLD_GOALS, HOLD_STEPS, GOAL_NAMES = tuple(C.HOLD_GOALS), C.HOLD_STEPS, list(C.GOAL_NAMES)


def goal_dist(xy, k):
    """distances of the positions xy at the plant steps k (0.02 s) to each goal centre, as rl.py's goal check
    (the goals move with their vehicles)"""
    return np.stack([np.hypot(xy[:, 0] - OBSTACLES[int(g[4]), 0] - OBSTACLES[int(g[4]), 2] * mppi_cfg.dt * k - g[0], xy[:, 1] - g[1])
                     for g in GOALS], axis=1)


def report(stl_traj, rho_parts):
    """rl.py's extra summary lines: the stays in the held goals ([first, last] s of their run) and
    the robustness terms"""
    stays = {C.GOAL_NAMES[j]: stl_spec.stay_interval(stl_spec.goal_margin(stl_traj[:, :2], OBSTACLES, GOALS[j], C.DT),
                                                     *(int(round(v)) for v in C.CUSTOM_TIME_WINDOWS[j]), C.HOLD_STEPS, C.DT)
             for j in C.HOLD_GOALS}
    lines = [f"Stays [s]                         : {stays}",
             f"Robustness terms                  : {', '.join(f'{n} {v:+.3f}' for n, v in rho_parts.items())}"]
    return lines


def plot_extras(goal_times):
    """rl.py's extra arguments of plot_static_trajectory: the goal times and the lane keeping window"""
    return dict(goal_times=goal_times, lane_window=np.array(C.LANE_KEEP_WINDOW) * C.DT)
