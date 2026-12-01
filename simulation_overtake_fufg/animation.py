import os
import sys
from types import SimpleNamespace
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import LineCollection
from matplotlib.animation import FuncAnimation, FFMpegWriter

VIDEO_DPI, VIDEO_CRF = 100, 28   # MP4 resolution and x264 quality (higher CRF = smaller file)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # spec.py next to this file
import spec

# FUFG task (RLtrain/config.py): goal names, untils (approach goal, goal that starts the invariant, -1: t = 0), stays, the FUFG
# until (start goal, the slot's two visits, held goal, windows in RL steps relative to the start) and the number of vehicles
# (obstacle rows after them are virtual references, not drawn)
TASK = SimpleNamespace(GOAL_NAMES=("N0", "G0", "G1", "N2a", "G2", "N2b", "G3"), RIGHT_LANE=(1.0, 0.5), UNTIL_GOALS=(0,), UNTIL_FROM=(-1,),
                       HOLD_GOALS=(1, 4), HOLD_STEPS=10, FUFG=dict(start=2, slot=(3, 5), goal=4, a=20, b=60, c=55, d=70, e=0, f=10), N_VEH=4)

def _runs(margin):
    # runs of consecutive STL samples with a negative margin
    idx = np.flatnonzero(margin < 0)
    return np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []


def _mark(ax, labels, xy, radius, color, text, label, text_y=None):
    # dashed robot circle and a note at a failure (at height text_y if given); one legend entry per failure type
    ax.add_patch(patches.Circle(xy, radius, fill=False, edgecolor=color, linestyle='--', linewidth=1.5, zorder=11, label=None if label in labels else label))
    labels.add(label)
    # robot in the left lane: text above the road edge y = 4 (else it lies on it)
    ax.text(xy[0], text_y if text_y is not None else 4.15 if xy[1] > 2.0 else xy[1] + radius + 0.15, text, ha='center', va='bottom', fontsize=10, color=color, fontweight='bold', zorder=12)

def plot_static_trajectory(
    history_states, 
    rl_ref_trajs, 
    obstacles, 
    subgoals, 
    map_limit, 
    save_path,
    goal_times,
    goal_windows,
    stl_traj,
    stl_dt,
    lane_window
):
    
    print(f"📊 Static trajectory mapping is being drawn: {save_path} ...")
    
    
    final_x = history_states[-1, 0]
    view_min_x = -2.0
    view_max_x = max(map_limit, final_x) + 5.0
    view_range_x = view_max_x - view_min_x
    
    view_min_y = -1.0
    view_max_y = 5.0
    view_range_y = view_max_y - view_min_y
    
    
    fig_height = 4.0

    fig_width = fig_height * (view_range_x / view_range_y)
    

    fig_width = min(fig_width, 24.0)
    
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    
   
    ax.set_aspect('equal')
    
  
    ax.set_xlim(view_min_x, view_max_x)
    ax.set_ylim(view_min_y, view_max_y)
    

    ax.axhline(0, color='black', linewidth=3)
    ax.axhline(4, color='black', linewidth=3)
    ax.axhline(2, color='white', linestyle='--', linewidth=2) 
    ax.set_facecolor('#d9d9d9') 
    

    ROBOT_RADIUS = 0.5
    # failures on the STL samples (as in stl_robustness, Eq. 29)
    p, labels, veh = np.asarray(stl_traj)[:, :2], set(), np.asarray(obstacles)
    idx = np.arange(len(p))
    veh_x = veh[None, :, 0] + veh[None, :, 2] * stl_dt * idx[:, None]
    win = [(round(lo / stl_dt), round(hi / stl_dt)) for lo, hi in goal_windows]
    F = TASK.FUFG
    ev = spec.fufg_events(p, veh, subgoals, SimpleNamespace(FUFG=F, HOLD_STEPS=TASK.HOLD_STEPS, CUSTOM_TIME_WINDOWS=win), stl_dt)
    # each vehicle and its subgoal at the time the subgoal is reached; failed: dashed, with the robot (a missing slot visit: the
    # slot dashed at its closest approach before / after the G2 stay, no note of its own; G1 not reached: no slot, the until never started)
    for i, (offset_x, goal_y, goal_r, _, ref_idx) in enumerate(np.asarray(subgoals)):
        slot = i in TASK.FUFG["slot"]
        if slot and ev["G1"] is None:
            continue
        o = int(ref_idx)
        val = goal_r - np.hypot(p[:, 0] - veh_x[:, o] - offset_x, p[:, 1] - goal_y)
        a, b = round(goal_windows[i][0] / stl_dt), round(goal_windows[i][1] / stl_dt)
        win, out = (idx >= a) & (idx <= b), np.flatnonzero(val > 0)
        # slot visits: the last slot sample before the G2 stay, the first after it (spec.fufg_events)
        visit = (ev["N2a"] if i == F["slot"][0] else ev["N2b"]) if slot else None
        reached = visit is not None if slot else (val[win] > 0).any()
        if reached:
            t = visit if slot else goal_times[i]
        elif slot:
            lo_k, hi_k, st = a, b, ev["N2_split"]
            if st is not None and i == F["slot"][0]:
                hi_k = min(b, round(st[0] / stl_dt) - 1)
            elif st is not None:
                lo_k = max(a, round(st[1] / stl_dt) + 1)
            k = lo_k + int(np.argmax(val[lo_k:hi_k + 1])) if lo_k <= hi_k else a
            t = k * stl_dt
        else:
            k = out[np.argmin(np.minimum(np.abs(out - a), np.abs(out - b)))] if len(out) else np.flatnonzero(win)[np.argmax(val[win])]
            t = k * stl_dt
        vx_t, ls = veh[o, 0] + veh[o, 2] * t, '-' if reached else '--'
        name, near = TASK.GOAL_NAMES[i], i in TASK.UNTIL_GOALS or slot
        if not near:    # approach regions and the slot without their (virtual) vehicle (drawn at the overtake)
            ax.add_patch(patches.Circle((vx_t, veh[o, 1]), veh[o, 3], color='red', alpha=0.5, label='Vehicle at goal time' if i == 1 else None))
            ax.text(vx_t, veh[o, 1], f"O{o}", ha='center', va='center', fontsize=8, color='white', fontweight='bold')
        c = 'olive' if near else 'purple'
        near_label = 'Approach region at goal time (until)' if i == TASK.UNTIL_GOALS[0] else 'N2 at its visits (FUFG)' if i == TASK.FUFG["slot"][0] else None
        ax.add_patch(patches.Circle((vx_t + offset_x, goal_y), goal_r, facecolor=c, edgecolor=c, alpha=0.25, linestyle=ls,
                                    label=near_label if near else ('Subgoal at goal time' if i == 1 else None)))
        ax.text(vx_t + offset_x, goal_y, name, ha='center', va='center', color=c, fontweight='bold', fontsize=8)
        if slot:
            pass
        elif not reached and len(out):
            _mark(ax, labels, p[k], ROBOT_RADIUS, 'purple', f"{name} reached at t = {t:.1f} s (window {goal_windows[i][0]:g}-{goal_windows[i][1]:g} s)", 'Goal reached outside its window')
        elif not reached:
            _mark(ax, labels, p[k], ROBOT_RADIUS, 'purple', f"{name} not reached (closest at t = {t:.1f} s)", 'Goal not reached: closest approach')
    # stays: the first stay that counts, else the longest one started within the window, in cyan with its times (teal; red with
    # "< T s" if too short). The G2 stay counts in the window of the FUFG until, once G1 is reached (red: the note names that window).
    # Untils: leaving the right lane before the approach region is reached (magenta, deepest point)
    margins = [spec.goal_margin(p, veh, g, stl_dt) for g in np.asarray(subgoals)]
    win = [(round(lo / stl_dt), round(hi / stl_dt)) for lo, hi in goal_windows]    # (the goal loop reused the name for its mask)
    T = TASK.HOLD_STEPS * stl_dt
    for j in TASK.HOLD_GOALS:
        a, b = win[j]
        w = ev["G2_window"] if j == F["goal"] else None
        st = spec.stay_interval(margins[j], *((round(w[0] / stl_dt), round(w[1] / stl_dt)) if w else win[j]), TASK.HOLD_STEPS, stl_dt)
        ok, runs = st is not None, [r for r in _runs(-margins[j]) if r[0] <= b]
        if not ok and runs:
            r = max(runs, key=len)
            st = [r[0] * stl_dt, r[-1] * stl_dt]
        if st is not None:
            k0, k1 = round(st[0] / stl_dt), round(st[1] / stl_dt)
            ax.plot(p[k0:k1 + 1, 0], p[k0:k1 + 1, 1], color='cyan', linewidth=2.0, zorder=9, label=None if 'Stay' in labels else 'Stay')
            labels.add('Stay')
            note = "" if ok else f", no {T:g} s hold starting in [{w[0]:.1f}, {w[1]:.1f}] s" if w else f" < {T:g}s"
            ax.text(p[k0:k1 + 1, 0].mean(), 4.15, f"{TASK.GOAL_NAMES[j]} stay {st[0]:.1f}-{st[1]:.1f} s" + note,
                    ha='center', va='bottom', fontsize=10, color='teal' if ok else 'red', fontweight='bold', zorder=12)
    right = spec.right_lane(p, TASK)
    for n, f in zip(TASK.UNTIL_GOALS, TASK.UNTIL_FROM):
        start = 0
        if f >= 0:
            hit = np.flatnonzero(margins[f][win[f][0]:win[f][1] + 1] > 0)
            if not len(hit):
                continue
            start = win[f][0] + hit[0]
        lo, hi = max(win[n][0], start), win[n][1]
        hit = np.flatnonzero(margins[n][lo:hi + 1] > 0)
        seg = np.where((idx >= start) & (idx <= (lo + hit[0] if len(hit) else hi)), right, np.inf)
        for r in _runs(seg):
            k = r[np.argmin(seg[r])]
            _mark(ax, labels, p[k], ROBOT_RADIUS, 'magenta', f"left the right lane before {TASK.GOAL_NAMES[n]}", 'Left the right lane before the approach region (until)')
    # N2 (spec.fufg_events on the windows of this plot), below the road: the excursion from the last visit before the G2 stay to the
    # first after it, dotted, with its length (olive); red if a window has no visit: that window and the visits around it, the robot
    # at its end, from where the failure is certain. G1 and G2 failures are noted at G1 and in the G2 stay line
    gap, seg = ev["N2_gap"], None
    if ev["N2a"] is not None and ev["N2b"] is not None:
        seg = p[round(ev["N2a"] / stl_dt):round(ev["N2b"] / stl_dt) + 1]
        ax.plot(seg[:, 0], seg[:, 1], color='red' if gap else 'olive', linewidth=2.0, linestyle=':', zorder=9, label='Excursion out of N2')
    if gap is not None:
        a, b = ev["N2_last"], ev["N2_back"]
        where = (f"last in {a:.1f} s, back {b:.1f} s" if b is not None else f"last in {a:.1f} s, no return") if a is not None else f"first in {b:.1f} s" if b is not None else ""
        _mark(ax, labels, p[min(round(gap[1] / stl_dt), len(p) - 1)], ROBOT_RADIUS, 'red', f"N2: no visit in [{gap[0]:.1f}, {gap[1]:.1f}] s" + (f" ({where})" if where else ""),
              'N2 window without a visit', text_y=-0.95)
    elif seg is not None:
        ax.text(seg[:, 0].mean(), -0.95, f"N2: last in {ev['N2a']:.1f} s, back {ev['N2b']:.1f} s, {ev['excursion']:.1f} s outside (limit {ev['excursion_limit']:g} s)",
                ha='center', va='bottom', fontsize=10, color='olive', fontweight='bold', zorder=12)
    in_lane = (idx >= round(lane_window[0] / stl_dt)) & (idx <= round(lane_window[1] / stl_dt))
    road = np.where(in_lane, np.inf, 1.5 - np.abs(p[:, 1] - 2.0))  # off road inside the final window shows as a lane violation
    for r in _runs(road):
        k = r[np.argmin(road[r])]
        _mark(ax, labels, p[k], ROBOT_RADIUS, 'darkorange', f"off road, t = {k * stl_dt:.1f} s ({-road[k]:.2f} m)", 'Off road')
    mv = np.hypot(p[:, None, 0] - veh_x[:, :TASK.N_VEH], p[:, None, 1] - veh[None, :TASK.N_VEH, 1]) - 1.0    # vehicles only
    for r in _runs(mv.min(1)):
        k = r[np.argmin(mv[r].min(1))]
        o = mv[k].argmin()
        ax.add_patch(patches.Circle((veh_x[k, o], veh[o, 1]), veh[o, 3], fill=False, edgecolor='red', linestyle='--', linewidth=1.5, zorder=11))
        _mark(ax, labels, p[k], ROBOT_RADIUS, 'red', f"collision with O{o}, t = {k * stl_dt:.1f} s ({-mv[k, o]:.2f} m)", 'Collision (deepest point)')
    lane = np.where(in_lane, 0.5 - np.abs(p[:, 1] - 1.0), np.inf)
    for r in _runs(lane):
        ax.plot(p[r, 0], p[r, 1], color='teal', linewidth=6, alpha=0.4, zorder=8)
        k = r[np.argmin(lane[r])]
        _mark(ax, labels, p[k], ROBOT_RADIUS, 'teal', f"left right lane, t = {k * stl_dt:.1f} s (|y-1| = {0.5 - lane[k]:.2f} m)", 'Left right lane (final window)')


    if rl_ref_trajs and len(rl_ref_trajs) > 0:
        lc = LineCollection(rl_ref_trajs, colors='limegreen', linewidths=1.0, alpha=0.5)
        ax.add_collection(lc)
        ax.plot([], [], color='limegreen', linewidth=1.5, label='RL Guidance')

    ax.plot(history_states[:, 0], history_states[:, 1], 
            color='blue', linewidth=3.0, alpha=0.9, label='Actual Trajectory') 


    ax.add_patch(patches.Circle(history_states[0, :2], ROBOT_RADIUS, facecolor='lime', edgecolor='k', zorder=10))
    ax.plot([], [], 'o', mfc='lime', mec='k', ms=10, label=f'Start (r={ROBOT_RADIUS})')
    ax.add_patch(patches.Circle(history_states[-1, :2], ROBOT_RADIUS, facecolor='red', edgecolor='k', zorder=10))
    ax.plot([], [], 'o', mfc='red', mec='k', ms=10, label='End')
    
    ax.set_title(f"Simulation Summary: Dynamic Overtaking", fontsize=14)
    ax.grid(True, alpha=0.3)
    

    ax.legend(loc='upper right', framealpha=0.9, ncol=2)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"✅ saved: {save_path}")


def plot_cbf_safety(time_axis, cbf_values, save_path):
  
    print(f"📊 CBF safety mapping is being drawn: {save_path} ...")
    fig, ax = plt.subplots(figsize=(10, 5))
    cbf_values = np.array(cbf_values)
    ax.plot(time_axis, cbf_values, 'k-', linewidth=2.0, label='h(x) Value')
    ax.axhline(0, color='r', linestyle='--', linewidth=2, label='Safety Boundary (h=0)')
    ax.fill_between(time_axis, cbf_values, 0, where=(cbf_values < 0), color='red', alpha=0.3, label='Unsafe')
    ax.fill_between(time_axis, cbf_values, 0, where=(cbf_values >= 0), color='green', alpha=0.1, label='Safe')
    ax.set_title("Safety Verification (CBF)", fontsize=14)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("h(x)")
    ax.grid(True, alpha=0.5)
    ax.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"✅ saved: {save_path}")


def generate_mppi_animation(
    history_states,       
    rl_ref_trajs,         
    mppi_sampled_trajs,   
    obstacles,            
    subgoals,             
    map_limit,            
    steps_per_rl,         
    dt,                   
    save_path,
    goal_windows=None
):
    
    print(f"🎬 Initializing animation generation: {save_path}")
    
    real_time_fps = int(1.0 / dt)
    
 
    final_x = history_states[-1, 0]
    view_min_x = -2.0
    view_max_x = max(map_limit, final_x) + 10.0
    view_range_x = view_max_x - view_min_x
    
    view_min_y = -1.0
    view_max_y = 5.0
    view_range_y = view_max_y - view_min_y
    
  
    fig_height = 4.0
  
    fig_width = fig_height * (view_range_x / view_range_y)
    
   
    fig_width = max(10.0, min(fig_width, 24.0))
    
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    

    ax.set_aspect('equal')
    
  
    if obstacles.shape[1] >= 4:
        obs_vxs = obstacles[:, 2]
    else:
        obs_vxs = np.array([0.4, 0.6, 0.8, 1.0])
        
    obs_start_xs = obstacles[:, 0]
    obs_ys = obstacles[:, 1]
    
  
    def init_environment():
        ax.set_ylim(view_min_y, view_max_y)
        ax.set_xlim(view_min_x, view_max_x)
        
       
        ax.axhline(0, color='black', linewidth=3)
        ax.axhline(4, color='black', linewidth=3)
        ax.axhline(2, color='white', linestyle='--', linewidth=2)
        ax.set_facecolor('#d9d9d9')
        
        ax.set_title("Guided MPPI Simulation (Fixed Global View)")
        return []

   
    
  
    obs_patches = []
    obs_texts = []
    for i in range(min(len(obstacles), TASK.N_VEH)):    # vehicles only (the rest are virtual references)
        c = patches.Circle((0, 0), 0.5, color='darkred', alpha=0.6, zorder=5)
        t = ax.text(0, 0, f"O{i}", color='white', ha='center', va='center', fontsize=8, fontweight='bold', zorder=6)
        ax.add_patch(c)
        obs_patches.append(c)
        obs_texts.append(t)
        
  
    colors = ['olive' if i in TASK.UNTIL_GOALS or i in TASK.FUFG['slot'] else 'purple' for i in range(len(subgoals))]
    goal_patches = [patches.Circle((0, 0), g[2], color=c, alpha=0.3, linestyle='--', linewidth=2, zorder=4) for g, c in zip(subgoals, colors)]
    goal_texts = [ax.text(0, 0, TASK.GOAL_NAMES[i], color=c, ha='center', fontweight='bold', zorder=4) for i, c in enumerate(colors)]
    for c in goal_patches:
        ax.add_patch(c)
    # the slot is one region: drawn once as N2 (its two visits N2a / N2b are separate subgoals only for the planner)
    s0, s1 = TASK.FUFG["slot"]
    goal_texts[s0].set_text("N2")
    goal_patches[s1].set_visible(False)
    goal_texts[s1].set_visible(False)

   
    max_samples = 30
    mppi_lines = [
        ax.plot([], [], color='darkorange', linewidth=1.0, alpha=0.4)[0] 
        for _ in range(max_samples)
    ]
    
    
    ref_line, = ax.plot([], [], 'g--', linewidth=2.5, label='RL Guidance', alpha=0.9, zorder=8)
    
    
    traj_line, = ax.plot([], [], 'b-', linewidth=3.0, label='Actual Traj', alpha=0.8, zorder=9)
    
    robot_marker = patches.Circle((0, 0), 0.5, color='blue', zorder=10)
    ax.add_patch(robot_marker)
    
    # time at the left edge of the map, the task status above the map aligned with it
    time_text = ax.text(0.006, 0.9, '', transform=ax.transAxes, ha='left', fontsize=12, fontweight='bold', zorder=20,
                        bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', pad=2))


    total_frames = len(history_states)

    # task status above the map, left (needs goal_windows [s]): an until while it runs ("until: right lane -> N0", olive), its
    # violation (red, shown until DONE_SHOW s after the until ends), the stay timer of a held goal (teal), "done" for DONE_SHOW s, a
    # stay left too early, else not started by the end of its window (red, DONE_SHOW s), G1 not reached (red, DONE_SHOW s). The G2 stay
    # counts in the window of the FUFG until (spec.fufg_events), once G1 is reached; history_states starts one step after t = 0
    DONE_SHOW = 3.0
    status_text = ax.text(0.006, 1.02, '', transform=ax.transAxes, ha='left', va='bottom', fontsize=11, fontweight='bold')    # above the map
    status = [('', 'black')] * total_frames
    if goal_windows is not None:
        ts, pos, sg, win = (np.arange(total_frames) + 1) * dt, history_states[:, :2], np.asarray(subgoals), np.asarray(goal_windows)
        m = [g[2] - np.hypot(pos[:, 0] - obs_start_xs[int(g[4])] - obs_vxs[int(g[4])] * ts - g[0], pos[:, 1] - g[1]) for g in sg]
        right = TASK.RIGHT_LANE[1] - np.abs(pos[:, 1] - TASK.RIGHT_LANE[0])
        first_in = lambda i, a: next((k for k in range(total_frames) if a - 1e-9 <= ts[k] <= win[i][1] + 1e-9 and m[i][k] > 0), None)
        stl_dt = dt * steps_per_rl
        p_stl = np.concatenate([history_states[:1, :2], history_states[steps_per_rl - 1::steps_per_rl, :2]])
        cfg = SimpleNamespace(FUFG=TASK.FUFG, HOLD_STEPS=TASK.HOLD_STEPS, CUSTOM_TIME_WINDOWS=[(lo / stl_dt, hi / stl_dt) for lo, hi in win])
        ev = spec.fufg_events(p_stl, obstacles, subgoals, cfg, stl_dt)
        for n, f in zip(TASK.UNTIL_GOALS, TASK.UNTIL_FROM):
            k_from = None if f < 0 else first_in(f, win[f][0])
            if f >= 0 and k_from is None:
                continue
            a = 0.0 if f < 0 else ts[k_from]
            k_end = first_in(n, max(win[n][0], a))
            b, viol = (ts[k_end] if k_end is not None else win[n][1]), None
            for k in range(total_frames):
                if a - 1e-9 <= ts[k] <= b + 1e-9 and viol is None and right[k] < 0:
                    viol = ts[k]
                if a - 1e-9 <= ts[k] <= b + 1e-9 and viol is None:
                    status[k] = (f"until: right lane -> {TASK.GOAL_NAMES[n]}", 'olive')
                elif viol is not None and viol - 1e-9 <= ts[k] <= b + DONE_SHOW:
                    status[k] = (f"until violated: left the right lane before {TASK.GOAL_NAMES[n]}", 'red')
        T = TASK.HOLD_STEPS * dt * steps_per_rl
        for j in TASK.HOLD_GOALS:
            in_fufg = j == TASK.FUFG["goal"] and ev["G2_window"] is not None
            lo, hi = ev["G2_window"] if in_fufg else win[j]
            start, held = None, np.zeros(total_frames)
            for k in range(total_frames):
                inside = m[j][k] > 0
                start = None if not inside else start if start is not None else max(ts[k], lo) if ts[k] <= hi + 1e-9 else None
                held[k] = 0.0 if start is None else ts[k] - start
            if in_fufg and ev["G2_stay"] is not None:    # the verdict on the STL samples decides
                held = np.where((ts >= ev["G2_stay"][0] - 1e-9) & (ts <= ev["G2_stay"][1] + 1e-9), ts - ev["G2_stay"][0], 0.0)
            k_done = int(np.argmax(held >= T - 1e-9)) if (held >= T - 1e-9).any() else total_frames
            if in_fufg and ev["G2_stay"] is None:
                k_done = total_frames
            left = False
            for k in range(1, k_done):
                if held[k - 1] > 0 and held[k] == 0:
                    left = True
                    for q in range(k, min(k + round(DONE_SHOW / dt), total_frames)):
                        status[q] = (f"stay in {TASK.GOAL_NAMES[j]}: left after {held[k - 1]:.1f} s (< {T:g} s)", 'red')
            for k in range(total_frames):
                if k < k_done and held[k] > 0:
                    status[k] = (f"stay in {TASK.GOAL_NAMES[j]}: {held[k]:.1f} / {T:g} s", 'teal')
                elif k_done <= k < k_done + round(DONE_SHOW / dt):
                    status[k] = (f"stay in {TASK.GOAL_NAMES[j]}: done", 'teal')
            k_hi = next((k for k in range(total_frames) if ts[k] >= hi - 1e-9), None)
            if k_done == total_frames and not left and k_hi is not None and m[j][k_hi] <= 0:
                for k in range(k_hi, min(k_hi + round(DONE_SHOW / dt), total_frames)):
                    status[k] = status[k] if status[k][0] else (f"stay in {TASK.GOAL_NAMES[j]}: not started by {hi:.1f} s", 'red')
        if ev["G1"] is None:
            end_g1 = win[TASK.FUFG["start"]][1]
            for k in range(total_frames):
                if end_g1 - 1e-9 <= ts[k] <= end_g1 + DONE_SHOW:
                    status[k] = (f"G1 not reached by {end_g1:.1f} s", 'red')
    # N2 status above the map, right (spec.fufg_events on the frames at the STL sample times): the time outside N2 from the last visit
    # before the G2 stay, as a timer (olive), "back in N2" for DONE_SHOW s; if a window has no visit, the timer runs from the last visit
    # to the end of that window and "no N2 visit in [x, y] s" (red) follows for DONE_SHOW s. N2 itself is drawn only while the FUFG until is
    # in effect: from the arrival in G1 (it starts the until; not reached: never) to the return to N2 after the G2 stay (else that
    # window's end, else the last time a visit can count), plus DONE_SHOW s
    slot_text = ax.text(0.994, 1.02, '', transform=ax.transAxes, ha='right', va='bottom', fontsize=11, fontweight='bold')
    slot_status = [('', 'black')] * total_frames
    n2_on = np.ones(total_frames, bool) if goal_windows is None else np.zeros(total_frames, bool)
    if goal_windows is not None:
        gap, lim = ev["N2_gap"], ev["excursion_limit"]
        a, b = (ev["N2_last"], None) if gap is not None else (ev["N2a"], ev["N2b"])
        for k in range(total_frames if a is not None else 0):
            if ts[k] <= a + 1e-9:
                continue
            if b is None or ts[k] < b - 1e-9:
                out = max(ts[k] - a - stl_dt, 0.0)    # time outside N2 as counted by the term (from the next sample on)
                if out <= lim + 1e-9:
                    slot_status[k] = (f"outside N2: {out:.1f} / {lim:g} s", 'olive')
            elif ts[k] <= b + DONE_SHOW:
                slot_status[k] = (f"back in N2 after {ev['excursion']:.1f} s", 'olive')
        if gap is not None:
            for k in range(total_frames):
                if gap[1] - 1e-9 <= ts[k] <= gap[1] + DONE_SHOW:
                    slot_status[k] = (f"no N2 visit in [{gap[0]:.1f}, {gap[1]:.1f}] s", 'red')
        F = TASK.FUFG
        k_g1 = first_in(F["start"], win[F["start"]][0])
        if ev["G1"] is not None and k_g1 is not None:
            end = gap[1] if gap is not None else ev["N2b"] if ev["N2b"] is not None else ts[k_g1] + (F["d"] + F["b"]) * stl_dt
            n2_on = (ts >= ts[k_g1] - 1e-9) & (ts <= end + DONE_SHOW)

    def update(frame):
        t = (frame + 1) * dt  # history_states[frame] is the state after step frame + 1
        ego_state = history_states[frame]
        ego_x = ego_state[0]
        ego_y = ego_state[1]
        
        artists = []
        
      
        curr_obs_xs = obs_start_xs + obs_vxs * t
        for i, (c, txt) in enumerate(zip(obs_patches, obs_texts)):
            c.center = (curr_obs_xs[i], obs_ys[i])
            txt.set_position((curr_obs_xs[i], obs_ys[i]))
            artists.append(c)
            artists.append(txt)
            
      
        for g, c, txt in zip(subgoals, goal_patches, goal_texts):
            gx = curr_obs_xs[int(g[4])] + g[0]
            c.center = (gx, g[1])
            txt.set_position((gx, g[1] + 0.8))
            artists += [c, txt]
        goal_patches[s0].set_visible(bool(n2_on[frame]))    # N2 only while the FUFG until is in effect
        goal_texts[s0].set_visible(bool(n2_on[frame]))
            
      
        traj_line.set_data(history_states[:frame+1, 0], history_states[:frame+1, 1])
        artists.append(traj_line)
        
        robot_marker.center = (ego_x, ego_y)
        artists.append(robot_marker)
        
     
        rl_idx = frame // steps_per_rl
        if rl_ref_trajs and rl_idx < len(rl_ref_trajs):
            ref = rl_ref_trajs[rl_idx]
            ref_line.set_data(ref[:, 0], ref[:, 1])
            artists.append(ref_line)
        else:
            ref_line.set_data([], [])


        if mppi_sampled_trajs and frame < len(mppi_sampled_trajs):
            samples = mppi_sampled_trajs[frame]
            if samples is not None:
                for i, line in enumerate(mppi_lines):
                    if i < len(samples) and i < max_samples:
                        line.set_data(samples[i, :, 0], samples[i, :, 1])
                        artists.append(line)
                    else:
                        line.set_data([], [])
            else:
                for line in mppi_lines: line.set_data([], [])
        
        time_text.set_text(f"Time: {t:.1f}s")
        artists.append(time_text)
        # cleared explicitly when empty: saving the video redraws the whole figure
        status_text.set_text(status[frame][0])
        status_text.set_color(status[frame][1])
        artists.append(status_text)
        slot_text.set_text(slot_status[frame][0])
        slot_text.set_color(slot_status[frame][1])
        artists.append(slot_text)
        
        return artists

  
    ani = FuncAnimation(fig, update, frames=total_frames, init_func=init_environment, 
                        blit=True, interval=20)
    
    print("\n   -> Using FFmpeg encoding (fixed global view, equal scale)...")
    try:
        ani.save(save_path, writer=FFMpegWriter(fps=real_time_fps, codec='libx264', extra_args=['-crf', str(VIDEO_CRF), '-preset', 'medium', '-pix_fmt', 'yuv420p', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2']), dpi=VIDEO_DPI)
        print(f"\n✅ The animation is generated: {save_path}")
    except Exception as e:
        print(f"\n❌ Error: Failed to generate MP4. Cause: {e}")
        
    plt.close(fig)