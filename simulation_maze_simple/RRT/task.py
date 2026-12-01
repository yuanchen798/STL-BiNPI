"""STL-RT-RRT* baseline for simulation_maze_simple.
Task: maze, two goals, each reached within its window; walls, the moving obstacle outside the maze (paper column Seven).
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
    from utils.stljax_evaluator import STLEvaluator, DYN_OBS_PARAMS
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

scenario = get_scenario("local_minima_trap")
evaluator = STLEvaluator(scenario.obstacles, scenario.subgoals)
GOALS, OBSTACLES = np.array(scenario.subgoals), np.array(scenario.obstacles)
WINDOWS = [tuple(w * C.DT for w in C.CUSTOM_TIME_WINDOWS[int(g[3])]) for g in GOALS]
INIT_RANGES = ((9.0, 11.5), (0.5, 1.5), (-np.pi, np.pi), 0.0)         # start set (x, y, heading, speed), as logmppi.py
PLOT_NAME, STOP_AT_END = "tt.pdf", True
ROBOT_RADIUS, WALL, WS = 0.2, 0.5, (12.0, 10.0)                       # samples up to 0.5 m from the walls (paper, Sect. V-B); workspace [0, 12] x [0, 10]
PARAMS = dict(v_nom=1.5, expand_dis=0.8, path_resolution=0.1, goal_sample_rate=0.1)
_goals = [tuple(map(float, g[:3])) for g in GOALS]
_box = [(float(b[0]), float(b[1]), float(b[2]) / 2.0, float(b[3]) / 2.0) for b in OBSTACLES]    # centre, half sizes
_dyn = [tuple(map(float, d)) for d in np.asarray(DYN_OBS_PARAMS)]     # x, y_min, y_max, speed, radius, offset


# the low-level CBF's margins (MPPI/cbf_functions_rl.py): walls 0.001 m, workspace 0.01 m, moving obstacles none
_M_WALL, _M_WS, DYN_MARGIN = 0.001, 0.01, 0.0


def _sd_walls(x, y):
    m = float("inf")
    for cx, cy, hx, hy in _box:
        dx, dy = abs(x - cx) - hx, abs(y - cy) - hy
        m = min(m, math.hypot(max(dx, 0.0), max(dy, 0.0)) + min(max(dx, dy), 0.0))
    return m


def clearance(x, y):
    """X_free of the planner: the margins of the low-level CBF"""
    return min(_sd_walls(x, y) - _M_WALL, min(x, y, WS[0] - x, WS[1] - y) - _M_WS) - ROBOT_RADIUS


def static_margin(x, y):
    """the STL safety margin of the walls (signed distance to the boxes) and the workspace"""
    return min(_sd_walls(x, y), min(x, y, WS[0] - x, WS[1] - y)) - ROBOT_RADIUS


def dynamic_obstacles(t):
    """the moving obstacles at time t: a triangle wave in y, as compute_single_dyn_pos"""
    out = []
    for x, y0, y1, speed, r, off in _dyn:
        mod = (t * speed + off) % (2.0 * (y1 - y0))
        out.append((x, y0 + mod if mod <= y1 - y0 else y1 - (mod - (y1 - y0)), r))
    return out


def safety(x, y, t):
    return min(static_margin(x, y), min(math.hypot(x - ox, y - oy) - r - ROBOT_RADIUS for ox, oy, r in dynamic_obstacles(t)))


def sample():
    return random.uniform(WALL, WS[0] - WALL), random.uniform(WALL, WS[1] - WALL)


def goal_at(i, t):
    return _goals[i][:2]


def build_spec():
    """eventually each goal in its window; the walls and the moving obstacles are X_obs, not part of the specification, as in the paper"""
    return [("F", a, b, lambda x, y, t, g=g: g[2] - math.hypot(x - g[0], y - g[1])) for g, (a, b) in zip(_goals, WINDOWS)]


def robustness(stl_traj):
    return float(evaluator.evaluate(jnp.asarray(stl_traj)[None])[0])


def goal_dist(xy, k):
    """distances of the positions xy at the plant steps k (0.02 s) to each goal centre"""
    return np.stack([np.linalg.norm(xy - g[:2], axis=1) for g in GOALS], axis=1)


def plot_extras(goal_times):
    return {}
