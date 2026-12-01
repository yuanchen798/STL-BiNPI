"""STL robustness of simulation_vehicle_GorFGor on the 0.2 s samples (as the runners report it).

  G_[8,12](P_SE ∨ P_NW) ∧ F_[14,20] G_[0,4](C) ∧ G_[26,30](P_C ∨ P_SW) ∧ F_[32,38] G_[0,4](C) ∧ G_[42,46](P_NW ∨ P_NE)
  ∧ G vehicles ∧ G road,   C = C_S ∨ C_E ∨ C_N ∨ C_W

The regions (cfg.REGIONS) are static discs; a disjunction's margin is the largest margin of its regions. The terms (cfg.TASKS) and
cfg.HOLD are inclusive sample ranges in RL steps: G, the smallest disjunction margin over the window; FG, the largest over the starts
s in the window of the smallest disjunction margin over [s, s + HOLD]. Vehicles (dynamic_obs_params) go back and forth along a track.
Constants come from TGPOConfig (cfg)."""
import numpy as np


def region_margins(p, cfg):
    # (N, number of regions) radius - distance at the points p (N, 2), in the order of cfg.REGIONS
    return np.stack([cfg.R_REGION - np.hypot(p[:, 0] - x, p[:, 1] - y) for _, x, y in cfg.REGIONS], 1)


def set_index(cfg, names):
    order = [r[0] for r in cfg.REGIONS]
    return [order.index(n) for n in names]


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


def term_value(mr, cfg, task):
    # robustness of one term on the region margins mr (N, regions)
    _, kind, regs, lo, hi = task
    m = mr[:, set_index(cfg, regs)].max(1)
    return float(m[lo:hi + 1].min()) if kind == "G" else float(stay(m, cfg.HOLD)[lo:hi + 1].max())


def term_events(p, cfg, dt):
    """per term, for the logs and plots (times in s): value; region, the disjunct used (G: the one with the largest smallest margin
    over the window; FG: the one with the largest stay at the best start); G: worst (the sample of the smallest disjunction margin) and
    arrival (the first sample of the stay in that region that covers the window's start, None if outside then); FG: start (the best
    start), and inside [first, last], the samples of the continuous presence in that region around the stay (None if it fails)"""
    mr = region_margins(p, cfg)
    names = [r[0] for r in cfg.REGIONS]
    s = lambda k: round(float(k * dt), 2)
    out = {}
    for task in cfg.TASKS:
        name, kind, regs, lo, hi = task
        idx = set_index(cfg, regs)
        m = mr[:, idx].max(1)
        ev = {"value": term_value(mr, cfg, task)}
        if kind == "G":
            j = idx[int(np.argmax([mr[lo:hi + 1, i].min() for i in idx]))]
            k, a = lo + int(np.argmin(m[lo:hi + 1])), lo
            while a > 0 and mr[a - 1, j] > 0:
                a -= 1
            ev.update(region=names[j], worst=s(k), arrival=s(a) if mr[lo, j] > 0 else None)
        else:
            st = stay(m, cfg.HOLD)
            b = lo + int(np.argmax(st[lo:hi + 1]))
            j = idx[int(np.argmax([mr[b:b + cfg.HOLD + 1, i].min() for i in idx]))]
            inside = None
            if ev["value"] > 0:
                a, e = b, b + cfg.HOLD
                while a > 0 and mr[a - 1, j] > 0:
                    a -= 1
                while e + 1 < len(p) and mr[e + 1, j] > 0:
                    e += 1
                inside = [s(a), s(e)]
            ev.update(region=names[j], start=s(b), inside=inside)
        out[name] = ev
    return out


def goal_times(events, cfg):
    # one time per term [s]: G the arrival, FG the first sample inside the charger (None if the term fails / outside)
    return [events[t[0]]["arrival"] if t[1] == "G" else (events[t[0]]["inside"][0] if events[t[0]]["inside"] else None) for t in cfg.TASKS]


def robustness(p, obs, cfg, dt):
    """components of the robustness on the samples p (N, 2) and their minimum; obs = dynamic_obs_params"""
    rho = {"road": float(np.min(road_margin(p, cfg, 0.5))), "vehicles": float(np.min(vehicle_margin(p, obs, cfg, dt)))}
    mr = region_margins(p, cfg)
    for task in cfg.TASKS:
        rho[task[0]] = term_value(mr, cfg, task)
    return float(min(rho.values())), rho
