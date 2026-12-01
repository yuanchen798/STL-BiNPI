"""STL-RT-RRT* baseline for simulation_reach_avoid_disordered.
Task: reach-avoid, three goals, each reached within its window; circular obstacles (paper column Three).
This file is the configuration's own part: RLtrain scenario and STL evaluator, the MPPI plant, start set, parameters, X_free, the
specification, and the robustness, goal check and plots as logmppi.py has them. RRT/core.py and rrt.py are the same in every configuration."""
import math
import os
import random
import sys
import numpy as np
import jax.numpy as jnp

DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# RLtrain and MPPI both define a module named config: imported one after the other, as rlmppi.py does
rltrain_path = os.path.join(DIR, "RLtrain")
sys.path.insert(0, rltrain_path)
try:
    sys.modules.pop("config", None)
    from config import TGPOConfig as C
    from envs.scenarios import get_scenario
    from utils.stljax_evaluator import STLEvaluator
finally:
    sys.path.remove(rltrain_path)
    sys.modules.pop("config", None)
mppi_path = os.path.join(DIR, "MPPI")
sys.path.insert(0, mppi_path)
try:
    import config as mppi_cfg
    from simulation import _simulation_step
finally:
    sys.path.remove(mppi_path)

scenario = get_scenario("reach_avoid_simple")
evaluator = STLEvaluator(scenario.obstacles, scenario.subgoals)
GOALS, OBSTACLES = np.array(scenario.subgoals), np.array(scenario.obstacles)
WINDOWS = [tuple(w * C.DT for w in C.CUSTOM_TIME_WINDOWS[int(g[3])]) for g in GOALS]
INIT_RANGES = ((-6.0, -5.0), (-6.0, -5.0), (-np.pi, np.pi), 0.0)      # start set (x, y, heading, speed), as logmppi.py
PLOT_NAME, STOP_AT_END = "v_t.pdf", True
ROBOT_RADIUS, WALL = 0.2, 0.5                                         # samples up to 0.5 m from the walls (paper, Sect. V-B)
PARAMS = dict(v_nom=1.0, expand_dis=0.8, path_resolution=0.1, goal_sample_rate=0.1)
_goals, _obs = [tuple(map(float, g[:3])) for g in GOALS], [tuple(map(float, o)) for o in OBSTACLES]


# the low-level CBF's safe distances (MPPI/cbf_functions_rl.py): obstacle centres and workspace
_SAFE, _WS, DYN_MARGIN = [1.7, 1.3, 1.3, 1.2, 1.2, 1.2, 1.2, 1.3, 1.2], math.sqrt(95.8441), 0.0


def clearance(x, y):
    """X_free of the planner: the margins of the low-level CBF"""
    m = _WS - math.hypot(x, y)
    for (ox, oy, _), d in zip(_obs, _SAFE):
        m = min(m, math.hypot(x - ox, y - oy) - d)
    return m


def static_margin(x, y):
    """the STL safety margin of the static obstacles and the workspace"""
    m = C.X_LIMIT - ROBOT_RADIUS - math.hypot(x, y)
    for ox, oy, r in _obs:
        m = min(m, math.hypot(x - ox, y - oy) - r - ROBOT_RADIUS)
    return m


def safety(x, y, t):
    return static_margin(x, y)


def dynamic_obstacles(t):
    return ()


def sample():
    r, th = (C.X_LIMIT - WALL) * math.sqrt(random.random()), random.uniform(-math.pi, math.pi)
    return r * math.cos(th), r * math.sin(th)


def goal_at(i, t):
    return _goals[i][:2]


def build_spec():
    """eventually each goal in its window; the obstacles are X_obs, not part of the specification, as in the paper"""
    return [("F", a, b, lambda x, y, t, g=g: g[2] - math.hypot(x - g[0], y - g[1])) for g, (a, b) in zip(_goals, WINDOWS)]


def robustness(stl_traj):
    return float(evaluator.evaluate(jnp.asarray(stl_traj)[None])[0])


def goal_dist(xy, k):
    """distances of the positions xy at the plant steps k (0.02 s) to each goal centre"""
    return np.stack([np.linalg.norm(xy - g[:2], axis=1) for g in GOALS], axis=1)


def plot_extras(goal_times):
    return {}
