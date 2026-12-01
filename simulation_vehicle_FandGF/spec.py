"""STL robustness of simulation_vehicle_FandGF on the 0.2 s samples (Eq. 29 with hard windows, as the runners report it).

  F_[w1](φ1 ∧ φ2) ∧ F_[w2](φ3 ∧ φ4) ∧ F_[w3](φ5 ∧ φ6) ∧ F_[w4](φ7 ∧ φ8) ∧ G_[a,b] F_[c,d] φ9 ∧ G vehicles ∧ G road

Subgoal rows (envs/scenarios.py): [x, y, r, time index, amplitude, period, phase, axis] of region a, then the seven of region b; a
subgoal holds inside both (the visits M1-M3 of φ9 have b = a). Vehicles (dynamic_obs_params) go back and forth along a track. The F windows are inclusive sample ranges [lo, hi] of
TGPOConfig.CUSTOM_TIME_WINDOWS, the GF windows a ... d (TGPOConfig.GF, RL steps) are absolute. Constants come from TGPOConfig (cfg)."""
import numpy as np


def tri(u):
    # triangle wave, tri(0) = 0 rising, period 1, values in [-1, 1]
    return 1.0 - 4.0 * np.abs(np.mod(u + 0.25, 1.0) - 0.5)


def regions(g):
    # the two regions (x, y, r, amplitude, period, phase, axis) of subgoal row g
    g = np.asarray(g, float)
    return (g[0], g[1], g[2], g[4], g[5], g[6], g[7]), tuple(g[8:15])


def region_center(reg, t):
    # the centre moves along its axis (0: x, 1: y) by amplitude * tri((t - phase) / period)
    x, y, _, amp, period, phase, axis = reg
    t = np.asarray(t, float)
    off = amp * tri((t - phase) / period)
    return (x + off, np.full_like(t, y)) if axis == 0 else (np.full_like(t, x), y + off)


def region_margin(p, reg, t):
    x, y = region_center(reg, t)
    return reg[2] - np.hypot(p[:, 0] - x, p[:, 1] - y)


def goal_margin_t(p, g, t):
    # radius - distance, inside both regions of subgoal g (the smaller margin), at the points p and times t
    ra, rb = regions(g)
    return np.minimum(region_margin(p, ra, t), region_margin(p, rb, t))


def goal_margin(p, g, dt):
    # goal_margin_t on the samples p (time k * dt)
    return goal_margin_t(p, g, np.arange(len(p)) * dt)


def road_margin(p, cfg, clear):
    # signed distance of the robot centre to the outside of the map minus clear: drivable is the square [0, S]^2 without the blocks
    # (cfg.BLOCKS [x0, x1, y0, y1]). The outside is the complement of the square and the blocks, so its distance is the smallest of
    # the distance to the square's edges and those to the blocks (negative inside one of them)
    x, y, size = p[:, 0], p[:, 1], cfg.MAP_SIZE
    sd = [x, size - x, y, size - y]
    for x0, x1, y0, y1 in cfg.BLOCKS:
        qx, qy = np.abs(x - (x0 + x1) / 2) - (x1 - x0) / 2, np.abs(y - (y0 + y1) / 2) - (y1 - y0) / 2
        sd.append(np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0))
    return np.minimum.reduce(sd) - clear


def vehicle_xy(obs, t):
    # positions (len(t), n, 2) of the vehicles [start x, start y, dir x, dir y, length, speed, s0, r] going back and forth on their track
    obs, t = np.asarray(obs, float), np.asarray(t, float)
    L = obs[None, :, 4]
    u = np.mod(obs[None, :, 6] + obs[None, :, 5] * t[:, None], 2 * L)
    s = np.where(u <= L, u, 2 * L - u)
    return np.stack([obs[None, :, 0] + obs[None, :, 2] * s, obs[None, :, 1] + obs[None, :, 3] * s], -1)


def vehicle_dir(obs, t):
    # unit direction of travel (n, 2) of each vehicle at time t
    obs = np.asarray(obs, float)
    u = np.mod(obs[:, 6] + obs[:, 5] * t, 2 * obs[:, 4])
    return obs[:, 2:4] * np.where(u < obs[:, 4], 1.0, -1.0)[:, None]


def vehicle_margin(p, obs, cfg, dt, safe=1.0):
    # distance to each vehicle (the first cfg.N_VEH rows of dynamic_obs_params) minus safe, per sample and vehicle
    xy = vehicle_xy(np.asarray(obs)[:cfg.N_VEH], np.arange(len(p)) * dt)
    return np.hypot(p[:, None, 0] - xy[..., 0], p[:, None, 1] - xy[..., 1]) - safe


def gf(m, a, b, c, d):
    # G_[a,b] F_[c,d]: min_{t in [a, b]} max_{s in [t + c, t + d]} m(s); windows past the last sample count as unsatisfiable (-inf)
    n = len(m)
    return float(min(m[t + c:t + d + 1].max() if t + d < n else -np.inf for t in range(a, b + 1)))


def gf_parts(m, a, b, c, d):
    """greedy cover of [a, b]: from t = a, the latest visit (m > 0) v in [t + c, t + d], then t = v - c + 1, until t > b. Returns
    the visits used (samples; the fewest possible) and the first window [t + c, t + d] without a visit (None: the term holds; it
    holds exactly when every t in [a, b] lies in some [v - d, v - c])"""
    inside, t, used = np.flatnonzero(m > 0), a, []
    while t <= b:
        cand = inside[(inside >= t + c) & (inside <= t + d)]
        if not len(cand):
            return used, (t + c, t + d)
        used.append(int(cand[-1]))
        t = used[-1] - c + 1
    return used, None


def gf_events(p, subgoals, cfg, dt):
    """the GF term for the logs and plots, in s: value; visits, the visits it uses (gf_parts: the latest one in each window), and
    the gaps between them (limit (d - c + 1) dt: the windows are inclusive); gap, the first window without a visit, with the visits
    around it (last, back). If the term fails: reason and fail_at (the end of that window, from where the failure is certain)"""
    G = cfg.GF
    a, b, c, d = (G[k] for k in "abcd")
    m = goal_margin(p, np.asarray(subgoals)[G["visits"][0]], dt)
    used, gap = gf_parts(m, a, b, c, d)
    s = lambda k: None if k is None else round(float(k * dt), 2)
    out = {"value": gf(m, a, b, c, d), "visits": [s(v) for v in used], "gaps": [s(v - u) for u, v in zip(used, used[1:])],
           "gap_limit": s(d - c + 1), "window": [s(a + c), s(b + d)], "gap": None, "last": None, "back": None, "reason": None, "fail_at": None}
    if gap is not None:
        inside = np.flatnonzero(m > 0)
        before, after = inside[inside < gap[0]], inside[inside > gap[1]]
        out.update(gap=[s(gap[0]), s(gap[1])], last=s(before[-1]) if len(before) else None, back=s(after[0]) if len(after) else None,
                   reason=f"no GF visit in [{gap[0] * dt:.1f}, {gap[1] * dt:.1f}] s", fail_at=s(gap[1]))
    return out


def f_goals(cfg):
    # the subgoals that are F goals (all but the GF visits)
    return [i for i in range(len(cfg.GOAL_NAMES)) if i not in cfg.GF["visits"]]


def f_witness(m, lo, hi):
    # the sample of an F goal that attains its value max_{t in [lo, hi]} m(t)
    return lo + int(np.argmax(m[lo:hi + 1]))


def robustness(p, obs, subgoals, cfg, dt):
    """components of the robustness on the samples p (N, 2) and their minimum; obs = dynamic_obs_params [x0, y, vx, r]"""
    subgoals = np.asarray(subgoals)
    win = [(int(round(lo)), int(round(hi))) for lo, hi in np.array(cfg.CUSTOM_TIME_WINDOWS)[subgoals[:, 3].astype(int)]]
    rho = {"road": float(np.min(road_margin(p, cfg, 0.5))), "vehicles": float(np.min(vehicle_margin(p, obs, cfg, dt)))}
    for i in f_goals(cfg):
        m = goal_margin(p, subgoals[i], dt)
        rho[cfg.GOAL_NAMES[i]] = float(np.max(m[win[i][0]:win[i][1] + 1]))
    G = cfg.GF
    rho["GF"] = gf(goal_margin(p, subgoals[G["visits"][0]], dt), G["a"], G["b"], G["c"], G["d"])
    return float(min(rho.values())), rho
