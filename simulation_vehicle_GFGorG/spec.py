"""STL robustness of simulation_vehicle_GFGorG on the 0.2 s samples (as the runners report it).

  G_[w1] P_SE ∧ G_[w2] P_C ∧ G_[w3] P_NW ∧ G_[0,T] F_[0,D] G_[0,H] (C_S ∨ C_E ∨ C_N ∨ C_W) ∧ G vehicles ∧ G road

Work points (cfg.WORK) and chargers (cfg.CHARGERS) are static discs; the work windows and T, D, H (cfg.CHARGE) are inclusive sample
ranges in RL steps. The endurance term acts on the margin of the disjunction, the largest charger margin. Vehicles
(dynamic_obs_params) go back and forth along a track. Constants come from TGPOConfig (cfg)."""
import numpy as np


def disc_margin(p, x, y, r):
    # radius - distance at the points p (N, 2)
    return r - np.hypot(p[:, 0] - x, p[:, 1] - y)


def work_margin(p, cfg, i):
    _, x, y, _, _ = cfg.WORK[i]
    return disc_margin(p, x, y, cfg.R_WORK)


def charger_margins(p, cfg):
    # (N, number of chargers), in the order of cfg.CHARGERS
    return np.stack([disc_margin(p, x, y, cfg.R_CHARGER) for _, x, y in cfg.CHARGERS], 1)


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


def stay(m, h):
    # G_[0,h] m at every start sample: the smallest margin in [s, s + h]; -inf where the window passes the last sample
    n = len(m)
    return np.array([m[s:s + h + 1].min() if s + h < n else -np.inf for s in range(n)])


def endurance(m, T, D, H):
    # G_[0,T] F_[0,D] G_[0,H] m = min_{t in [0, T]} max_{s in [t, t + D]} stay(s)
    st = stay(m, H)
    return float(min(st[t:t + D + 1].max() if t + D < len(m) else -np.inf for t in range(T + 1)))


def charge_runs(m, H):
    # the charges: maximal runs [a, b] of start samples whose stay of H holds (stay > 0); the robot is inside from a to b + H
    ok = np.flatnonzero(stay(m, H) > 0)
    if not len(ok):
        return []
    cut = np.flatnonzero(np.diff(ok) > 1)
    return [(int(ok[i]), int(ok[j])) for i, j in zip(np.r_[0, cut + 1], np.r_[cut, len(ok) - 1])]


def charge_gap(runs, T, D):
    """the first window [t, t + D] of G_[0,T] F_[0,D] without a start of a charge (None: the term holds). Greedy cover of [0, T] as
    simulation_vehicle_FandGF's GF: from t = 0, the latest start s of a charge in [t, t + D], then t = s + 1, until t > T"""
    starts, t = np.concatenate([np.arange(a, b + 1) for a, b in runs]) if runs else np.zeros(0, int), 0
    while t <= T:
        cand = starts[(starts >= t) & (starts <= t + D)]
        if not len(cand):
            return t, t + D
        t = int(cand[-1]) + 1
    return None


def charge_events(p, cfg, dt):
    """the endurance term for the logs and plots, in s: value; sessions, every charge as [charger, first start, end of its stay]
    (inside from the first start to the end); gaps from the latest start of a charge to the first start of the next (limit
    (D + 1) dt); gap, the first window without a start (term fails), and fail_at, its end + H (from where the failure is certain)"""
    C, mc = cfg.CHARGE, charger_margins(p, cfg)
    m = mc.max(1)
    runs = charge_runs(m, C["H"])
    s = lambda k: round(float(k * dt), 2)
    names = [c[0] for c in cfg.CHARGERS]
    gap = charge_gap(runs, C["T"], C["D"])
    out = {"value": endurance(m, C["T"], C["D"], C["H"]), "sessions": [[names[int(np.argmax(mc[a]))], s(a), s(b + C["H"])] for a, b in runs],
           "gaps": [s(a2 - b1) for (_, b1), (a2, _) in zip(runs, runs[1:])], "gap_limit": s(C["D"] + 1), "first_by": s(C["D"]),
           "last_from": s(C["T"]), "stay": s(C["H"]), "gap": None, "reason": None, "fail_at": None}
    if gap is not None:
        out.update(gap=[s(gap[0]), s(gap[1])], reason=f"no charge of {C['H'] * dt:g} s starts in [{gap[0] * dt:.1f}, {gap[1] * dt:.1f}] s",
                   fail_at=s(min(gap[1] + C["H"], len(p) - 1)))
    return out


def work_events(p, cfg, dt):
    """the work terms, per work point: value (smallest margin in its window), worst (s, the sample that attains it), and arrival (s,
    the first sample of the stay in the disc that covers the window's start; None if the robot is outside then)"""
    out = {}
    for i, (name, _, _, lo, hi) in enumerate(cfg.WORK):
        m = work_margin(p, cfg, i)
        k = lo + int(np.argmin(m[lo:hi + 1]))
        a = lo
        while a > 0 and m[a - 1] > 0:
            a -= 1
        out[name] = {"value": float(m[k]), "worst": round(float(k * dt), 2), "arrival": round(float(a * dt), 2) if m[lo] > 0 else None}
    return out


def robustness(p, obs, cfg, dt):
    """components of the robustness on the samples p (N, 2) and their minimum; obs = dynamic_obs_params"""
    rho = {"road": float(np.min(road_margin(p, cfg, 0.5))), "vehicles": float(np.min(vehicle_margin(p, obs, cfg, dt)))}
    for i, (name, _, _, lo, hi) in enumerate(cfg.WORK):
        rho[name] = float(np.min(work_margin(p, cfg, i)[lo:hi + 1]))
    C = cfg.CHARGE
    rho["charge"] = endurance(charger_margins(p, cfg).max(1), C["T"], C["D"], C["H"])
    return float(min(rho.values())), rho
