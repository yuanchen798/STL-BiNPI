"""STL robustness of the FUFG overtaking task on the 0.2 s samples (Eq. 29 with hard windows, as the runners report it).

  (R U N0) ∧ F G_[0,H] G0 ∧ F (G1 ∧ (F_[a,b] N2) U_[c,d] (F_[e,f] G_[0,H] G2)) ∧ F G3 ∧ G safe ∧ G road ∧ G_lane R
  R = 0.5 - |y - 1| (right lane, as the final lane keeping); goal regions move with their vehicles, the slot N2 with an off-road
virtual reference (scenarios.py; N2a / N2b are its two visits, one region). The until of N0 starts at t = 0. The FUFG until is
evaluated at the time t1 G1 is reached, its windows a ... f (TGPOConfig.FUFG, RL steps) relative to t1. The other windows are
inclusive sample ranges [lo, hi] of TGPOConfig.CUSTOM_TIME_WINDOWS. Goal indices and constants come from TGPOConfig (cfg)."""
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


def fufg(m_start, m_slot, m_goal, cfg, t1_window):
    """F_[t1_window] (start ∧ (F_[a,b] slot) U_[c,d] (F_[e,f] G_[0,H] goal)), windows a ... f relative to t1 (cfg.FUFG):
      max_{t1} min( start(t1), max_{t' in t1 + [c, d]} min( right(t'), min_{s in [t1, t']} left(s) ) ),
      left(s) = max_{u in s + [a, b]} slot(u), right(t') = max_{tG in t' + [e, f]} min_{v in [tG, tG + H]} goal(v).
    Windows reaching past the last sample count as unsatisfiable (-inf). Returns the value and its witness (t1, t', tG)."""
    F, H, n = cfg.FUFG, cfg.HOLD_STEPS, len(m_slot)
    left = np.array([m_slot[s + F["a"]:s + F["b"] + 1].max() if s + F["b"] < n else -np.inf for s in range(n)])
    held = np.array([m_goal[k:k + H + 1].min() if k + H < n else -np.inf for k in range(n)])
    right = np.array([held[k + F["e"]:k + F["f"] + 1].max() if k + F["f"] < n else -np.inf for k in range(n)])
    best, wit = -np.inf, (None, None, None)
    for t1 in range(t1_window[0], t1_window[1] + 1):
        lo, hi = t1 + F["c"], min(t1 + F["d"], n - 1)
        if lo > hi:
            continue
        val = np.minimum(right[lo:hi + 1], np.minimum.accumulate(left[t1:hi + 1])[lo - t1:])
        j = int(np.argmax(val))
        v = min(float(m_start[t1]), float(val[j]))
        if v > best:
            best, wit = v, (t1, lo + j, None)
    if wit[1] is not None:
        ts = wit[1]
        wit = (wit[0], ts, ts + F["e"] + int(np.argmax(held[ts + F["e"]:ts + F["f"] + 1])))
    return best, wit


def fufg_parts(m_start, m_slot, m_goal, cfg, t1_window):
    """the FUFG term by task, in samples. It holds exactly when t1 and tg exist and gap does not:
      t1      the arrival in G1 that does best (None: G1 not reached; then all others are None too)
      window  the starts a G2 stay can have, t1 + [c + e, d + f]
      tg      the first of them with a full stay (None: no such stay)
      tp      the earliest switch this stay allows; without a stay t1 + c, the earliest of all
      gap     the first window [s + a, s + b], s in [t1, tp], without a slot visit (None: all have one). Every failure of the left
              operand has this form; without a stay only the windows that any switch needs are checked"""
    F, H, n = cfg.FUFG, cfg.HOLD_STEPS, len(m_slot)
    a, b, c, d, e, f = (F[k] for k in "abcdef")
    in_g1 = [t for t in range(t1_window[0], t1_window[1] + 1) if m_start[t] > 0]
    if not in_g1:
        return dict(t1=None, window=None, tg=None, tp=None, gap=None)
    t1 = max(in_g1, key=lambda t: fufg(m_start, m_slot, m_goal, cfg, (t, t))[0])
    lo, hi = t1 + c + e, t1 + d + f
    starts = [k for k in range(lo, hi + 1) if k + H < n and m_goal[k:k + H + 1].min() > 0]
    tg = starts[0] if starts else None
    tp = t1 + c if tg is None else max(t1 + c, tg - f)
    empty = [s for s in range(t1, tp + 1) if not (m_slot[s + a:s + b + 1] > 0).any()]
    return dict(t1=t1, window=(lo, hi), tg=tg, tp=tp, gap=(empty[0] + a, empty[0] + b) if empty else None)


def fufg_events(p, obs, subgoals, cfg, dt):
    """the FUFG term for the logs and plots, in s, None where absent: G1 (t1), switch (t'), G2_stay [tG, tG + H], G2_window (the starts
    a stay can have), N2a / N2b (the last slot sample before N2_split, the first after it: the stay, else the longest run in G2, else
    N2_gap), excursion (time of the samples outside the slot between them, N2b - N2a - dt; limit (b - a) dt: the windows are
    inclusive, so the term allows visits b - a + 1 samples apart), N2_gap (first window without a visit, fufg_parts) with the visits
    around it, N2_last / N2_back. If the term fails (value <= 0): reason, one clause per failed task, and fail_at, the time from which
    the first of them is certain. G1 not reached: only value, reason and fail_at, the until never started"""
    obs, subgoals, F, H = np.asarray(obs), np.asarray(subgoals), cfg.FUFG, cfg.HOLD_STEPS
    m_g1, m_slot, m_g2 = (goal_margin(p, obs, subgoals[k], dt) for k in (F["start"], F["slot"][0], F["goal"]))
    lo, hi = (int(round(v)) for v in cfg.CUSTOM_TIME_WINDOWS[F["start"]])
    v, (_, ts, tg) = fufg(m_g1, m_slot, m_g2, cfg, (lo, hi))
    P = fufg_parts(m_g1, m_slot, m_g2, cfg, (lo, hi))
    t1, gap = P["t1"], P["gap"]
    if v <= 0:
        ts, tg = P["tp"] if P["tg"] is not None else None, P["tg"]
    s = lambda k: None if k is None else round(float(k * dt), 2)
    out = {"value": v, "G1": s(t1), "switch": s(ts), "G2_stay": None if tg is None else [s(tg), s(tg + H)], "G2_window": None,
           "N2a": None, "N2b": None, "N2_split": None, "excursion": None, "excursion_limit": s(F["b"] - F["a"]),
           "N2_gap": None if gap is None else [s(gap[0]), s(gap[1])], "N2_last": None, "N2_back": None, "reason": None, "fail_at": None}
    fails = [("G1 not reached in its window", hi)] if t1 is None else []
    if t1 is not None:
        lo_s, hi_s = P["window"]
        out["G2_window"] = [s(lo_s), s(hi_s)]
        inside, in_g2 = np.flatnonzero(m_slot > 0), np.flatnonzero(m_g2 > 0)
        inside, in_g2 = inside[inside >= t1], in_g2[in_g2 >= t1]
        def around(first, last):    # the visits before first and after last
            before, after = inside[inside < first], inside[inside > last]
            return (before[-1] if len(before) else None), (after[0] if len(after) else None)
        runs = np.split(in_g2, np.flatnonzero(np.diff(in_g2) > 1) + 1) if len(in_g2) else []
        run = max(runs, key=len) if runs else None
        split = (tg, tg + H) if tg is not None else (run[0], run[-1]) if run is not None else gap if gap is not None else (t1 + F["b"], t1 + F["b"])
        ua, ub = around(*split)
        out.update(N2a=s(ua), N2b=s(ub), N2_split=[s(split[0]), s(split[1])], excursion=None if ua is None or ub is None else s(ub - ua - 1))
        if tg is None:
            # certain once every start of the window has lost its stay
            fails.append((f"no {H * dt:g} s hold in G2 starting in [{lo_s * dt:.1f}, {hi_s * dt:.1f}] s",
                          max(q + int(np.argmax(m_g2[q:q + H + 1] <= 0)) for q in range(lo_s, hi_s + 1))))
        if gap is not None:
            ua, ub = around(*gap)
            out.update(N2_last=s(ua), N2_back=s(ub))
            fails.append((f"no N2 visit in [{gap[0] * dt:.1f}, {gap[1] * dt:.1f}] s", gap[1]))
    if fails:
        out["reason"], out["fail_at"] = "; ".join(t for t, _ in fails), s(min(k for _, k in fails))
    return out


def robustness(p, obs, subgoals, cfg, dt):
    """components of the robustness on the samples p (N, 2) and their minimum; obs = dynamic_obs_params [x0, y, vx, r] (the first
    cfg.N_VEH rows are vehicles, the rest virtual references)"""
    obs, subgoals = np.asarray(obs), np.asarray(subgoals)
    t = np.arange(len(p)) * dt
    win = [(int(round(lo)), int(round(hi))) for lo, hi in np.array(cfg.CUSTOM_TIME_WINDOWS)[subgoals[:, 3].astype(int)]]
    m = [goal_margin(p, obs, g, dt) for g in subgoals]
    right = right_lane(p, cfg)
    veh = obs[:cfg.N_VEH]
    veh_x = veh[None, :, 0] + veh[None, :, 2] * t[:, None]
    lo, hi = (int(round(v)) for v in cfg.LANE_KEEP_WINDOW)
    rho = {"road": float(np.min(1.5 - np.abs(p[:, 1] - 2.0))),
           "vehicles": float(np.min(np.hypot(p[:, None, 0] - veh_x, p[:, None, 1] - veh[:, 1]) - 1.0)),
           "lane": float(np.min(right[lo:hi + 1]))}
    F, untils = cfg.FUFG, dict(zip(cfg.UNTIL_GOALS, cfg.UNTIL_FROM))
    assert all(f < 0 for f in untils.values()), "untils start at t = 0 here"
    inner = set(F["slot"]) | {F["goal"]}
    for i, g in enumerate(subgoals):
        name = cfg.GOAL_NAMES[i]
        if i in inner:
            continue    # inside the FUFG term of its start goal
        if i in untils:
            rho[f"{name} until"] = until(right, m[i], *win[i], 0)[0]
        elif i == F["start"]:
            rho[f"{name} + FUFG"] = fufg(m[i], m[F["slot"][0]], m[F["goal"]], cfg, win[i])[0]
        elif i in cfg.HOLD_GOALS:
            rho[f"{name} stay"] = stay(m[i], *win[i], cfg.HOLD_STEPS)[0]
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
