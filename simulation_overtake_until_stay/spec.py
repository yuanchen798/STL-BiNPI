"""STL robustness of the until + stay overtaking task on the 0.2 s samples (Eq. 29 with hard windows, as the runners report it).

  (R U N0) ∧ F G_[0,H] G0 ∧ F (G1 ∧ (R U N2)) ∧ F G_[0,H] G2 ∧ F G3 ∧ G safe ∧ G road ∧ G_lane R
  R = 0.5 - |y - 1| (right lane, as the final lane keeping); goal regions move with their vehicles (scenarios.py).
The first until starts at t = 0, the second at the time G1 is reached (it replaces the Eventually of G1); windows are inclusive
sample ranges [lo, hi] of TGPOConfig.CUSTOM_TIME_WINDOWS. Goal indices and constants come from TGPOConfig (cfg)."""
import numpy as np


def goal_margin(p, obs, g, dt):
    # goal predicate radius - distance of subgoal g = [offset_x, y, r, t_idx, ref_vehicle] on the samples p (time k * dt)
    t, o = np.arange(len(p)) * dt, int(g[4])
    return g[2] - np.hypot(p[:, 0] - obs[o, 0] - obs[o, 2] * t - g[0], p[:, 1] - g[1])


def right_lane(p, cfg):
    return cfg.RIGHT_LANE[1] - np.abs(p[:, 1] - cfg.RIGHT_LANE[0])


def until(right, near, lo, hi, start):
    # max_{t' in [max(lo, start), hi]} min(near(t'), min_{s in [start, t']} right(s)) and the t' that attains it
    if start > hi:
        return -np.inf, None
    run = np.minimum.accumulate(right[start:hi + 1])
    val = np.minimum(near[start:hi + 1], run)[max(lo, start) - start:]
    j = int(np.argmax(val))
    return float(val[j]), max(lo, start) + j


def stay(margin, lo, hi, hold):
    # max_{t' in [lo, hi]} min_{s in [t', t' + hold]} margin(s) and the t' that attains it
    vals = np.array([margin[k:k + hold + 1].min() for k in range(lo, hi + 1)])
    j = int(np.argmax(vals))
    return float(vals[j]), lo + j


def robustness(p, obs, subgoals, cfg, dt):
    """components of the robustness on the samples p (N, 2) and their minimum; obs = dynamic_obs_params [x0, y, vx, r]"""
    obs, subgoals = np.asarray(obs), np.asarray(subgoals)
    t = np.arange(len(p)) * dt
    win = [(int(round(lo)), int(round(hi))) for lo, hi in np.array(cfg.CUSTOM_TIME_WINDOWS)[subgoals[:, 3].astype(int)]]
    m = [goal_margin(p, obs, g, dt) for g in subgoals]
    right = right_lane(p, cfg)
    veh_x = obs[None, :, 0] + obs[None, :, 2] * t[:, None]
    lo, hi = (int(round(v)) for v in cfg.LANE_KEEP_WINDOW)
    rho = {"road": float(np.min(1.5 - np.abs(p[:, 1] - 2.0))),
           "vehicles": float(np.min(np.hypot(p[:, None, 0] - veh_x, p[:, None, 1] - obs[:, 1]) - 1.0)),
           "lane": float(np.min(right[lo:hi + 1]))}
    hold, untils = dict.fromkeys(cfg.HOLD_GOALS), dict(zip(cfg.UNTIL_GOALS, cfg.UNTIL_FROM))
    for i, g in enumerate(subgoals):
        name = cfg.GOAL_NAMES[i]
        if i in untils and untils[i] < 0:
            rho[f"{name} until"] = until(right, m[i], *win[i], 0)[0]
        elif i in untils:
            continue    # inside the term of the goal that starts it
        elif i in hold:
            rho[f"{name} stay"] = stay(m[i], *win[i], cfg.HOLD_STEPS)[0]
        elif i in untils.values():
            n = [k for k, f in untils.items() if f == i][0]
            # F (G_i ∧ (R U N_n)): max over the arrival t1 in G_i's window
            rho[f"{name} + {cfg.GOAL_NAMES[n]} until"] = max(min(m[i][t1], until(right, m[n], *win[n], t1)[0]) for t1 in range(win[i][0], win[i][1] + 1))
        else:
            rho[name] = float(np.max(m[i][win[i][0]:win[i][1] + 1]))
    return float(min(rho.values())), rho


def stay_interval(margin, lo, hi, hold, dt):
    # [first, last] s of the run of samples in the goal that contains the first stay of hold samples starting in [lo, hi]
    idx = np.flatnonzero(margin > 0)
    for r in (np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []):
        if max(r[0], lo) <= min(r[-1] - hold, hi):
            return [round(float(r[0] * dt), 2), round(float(r[-1] * dt), 2)]
    return None
