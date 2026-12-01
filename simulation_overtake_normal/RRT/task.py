"""STL-RT-RRT* baseline for simulation_overtake_normal.
Task: overtaking, four goals that move with their vehicles; right-lane keeping in the last 5 s (paper column Five).
This file is the configuration's own part: RLtrain scenario, the MPPI plant, start set, parameters, X_free, the specification, and the
robustness, goal check and plots as logmppi.py has them. RRT/core.py and rrt.py are the same in every configuration."""
import math
import os
import random
import sys
import numpy as np

DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# RLtrain and MPPI both define a module named config: imported one after the other, as rlmppi.py does
rltrain_path = os.path.join(DIR, "RLtrain")
sys.path.insert(0, rltrain_path)
try:
    sys.modules.pop("config", None)
    from config import TGPOConfig as C
    from envs.scenarios import get_scenario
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

scenario = get_scenario("dynamic_overtaking")
GOALS, OBSTACLES = np.array(scenario.subgoals), np.array(scenario.dynamic_obs_params)
WINDOWS = [tuple(w * C.DT for w in C.CUSTOM_TIME_WINDOWS[int(g[3])]) for g in GOALS]
INIT_RANGES = ((0.0, 1.0), (0.6, 1.4), (0.0, np.pi / 4.0), 1.0)       # start set (x, y, heading, speed), as logmppi.py
PLOT_NAME, STOP_AT_END = "tt.pdf", False                     # after the last goal the robot goes on following it: a vehicle behind would run into it
ROBOT_RADIUS = 0.5                                                    # vehicle radius 0.5 + robot 0.5: the STL margin hypot - 1.0
PARAMS = dict(v_nom=3.0, expand_dis=1.0, path_resolution=0.2, goal_sample_rate=0.2)
_veh = [tuple(map(float, v)) for v in OBSTACLES]                      # x0, y, vx, radius
_goals = [(float(g[0]), float(g[1]), float(g[2]), int(g[4])) for g in GOALS]    # offset from the vehicle, y, radius, vehicle


def goal_at(i, t):
    off, y, _, ref = _goals[i]
    return _veh[ref][0] + _veh[ref][2] * t + off, y


_x_max = max(goal_at(i, WINDOWS[i][1])[0] for i in range(len(_goals))) + 2.0


# the low-level CBF's limits (MPPI/cbf_functions_rl.py): b_lane = 1.95 - (y - 2)^2, b_safe = -1.22 + dist^2
_ROAD, DYN_MARGIN = math.sqrt(1.95), math.sqrt(1.22) - 1.0


def clearance(x, y):
    """X_free of the planner: the road with the margin of the low-level CBF"""
    return _ROAD - abs(y - 2.0)


def static_margin(x, y):
    """the STL margin of the road"""
    return 1.5 - abs(y - 2.0)


def dynamic_obstacles(t):
    return [(v[0] + v[2] * t, v[1], v[3]) for v in _veh]


def safety(x, y, t):
    return min(static_margin(x, y), min(math.hypot(x - ox, y - oy) - r - ROBOT_RADIUS for ox, oy, r in dynamic_obstacles(t)))


def sample():
    return random.uniform(-0.5, _x_max), random.uniform(0.6, 3.4)


def build_spec():
    """eventually each moving goal in its window, always in the right lane on the lane keeping window; the road and the vehicles are
    X_obs, not part of the specification, as in the paper"""
    spec = [("F", a, b, lambda x, y, t, i=i, r=g[2]: r - math.hypot(x - goal_at(i, t)[0], y - goal_at(i, t)[1])) for i, (g, (a, b)) in enumerate(zip(_goals, WINDOWS))]
    a, b = (w * C.DT for w in C.LANE_KEEP_WINDOW)
    return spec + [("G", a, b, lambda x, y, t: 0.5 - abs(y - 1.0))]


def robustness(stl_traj):
    """the STL robustness of the 0.2 s samples, as logmppi.py: road, vehicles, each goal within its window, the right lane"""
    i = np.arange(len(stl_traj))
    obs_x = OBSTACLES[:, 0] + OBSTACLES[:, 2] * C.DT * i[:, None]
    rho = [np.min(1.5 - np.abs(stl_traj[:, 1] - 2.0)), np.min(np.hypot(stl_traj[:, None, 0] - obs_x, stl_traj[:, None, 1] - OBSTACLES[:, 1]) - 1.0)]
    for g in GOALS:
        lo, hi = C.CUSTOM_TIME_WINDOWS[int(g[3])]
        w, ref = (i >= lo) & (i <= hi), int(g[4])
        rho.append(np.max(g[2] - np.hypot(stl_traj[w, 0] - obs_x[w, ref] - g[0], stl_traj[w, 1] - g[1])))
    lo, hi = C.LANE_KEEP_WINDOW
    rho.append(np.min(0.5 - np.abs(stl_traj[(i >= lo) & (i <= hi), 1] - 1.0)))
    return float(min(rho))


def goal_dist(xy, k):
    """distances of the positions xy at the plant steps k (0.02 s) to each goal centre (the goals move with their vehicles)"""
    return np.stack([np.hypot(xy[:, 0] - OBSTACLES[int(g[4]), 0] - OBSTACLES[int(g[4]), 2] * mppi_cfg.dt * k - g[0], xy[:, 1] - g[1]) for g in GOALS], axis=1)


def plot_extras(goal_times):
    """the extra arguments of plot_static_trajectory: the goal times and the lane keeping window"""
    return dict(goal_times=goal_times, lane_window=np.array(C.LANE_KEEP_WINDOW) * C.DT)
