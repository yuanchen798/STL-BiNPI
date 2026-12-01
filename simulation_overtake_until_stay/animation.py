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

# until + stay task (RLtrain/config.py): goal names, untils (approach goal, goal that starts the invariant, -1: t = 0), stays
TASK = SimpleNamespace(GOAL_NAMES=("N0", "G0", "G1", "N2", "G2", "G3"), RIGHT_LANE=(1.0, 0.5), UNTIL_GOALS=(0, 3), UNTIL_FROM=(-1, 2),
                       HOLD_GOALS=(1, 4), HOLD_STEPS=10)

def _runs(margin):
    # runs of consecutive STL samples with a negative margin
    idx = np.flatnonzero(margin < 0)
    return np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []


def _mark(ax, labels, xy, radius, color, text, label):
    # dashed robot circle and a note at a failure; one legend entry per failure type
    ax.add_patch(patches.Circle(xy, radius, fill=False, edgecolor=color, linestyle='--', linewidth=1.5, zorder=11, label=None if label in labels else label))
    labels.add(label)
    # robot in the left lane: text above the road edge y = 4 (else it lies on it)
    ax.text(xy[0], 4.15 if xy[1] > 2.0 else xy[1] + radius + 0.15, text, ha='center', va='bottom', fontsize=10, color=color, fontweight='bold', zorder=12)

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
    # each vehicle and its subgoal at the time the subgoal is reached; failed: dashed, with the robot
    for i, (offset_x, goal_y, goal_r, _, ref_idx) in enumerate(np.asarray(subgoals)):
        o = int(ref_idx)
        val = goal_r - np.hypot(p[:, 0] - veh_x[:, o] - offset_x, p[:, 1] - goal_y)
        a, b = round(goal_windows[i][0] / stl_dt), round(goal_windows[i][1] / stl_dt)
        win, out = (idx >= a) & (idx <= b), np.flatnonzero(val > 0)
        reached = (val[win] > 0).any()
        if reached:
            t = goal_times[i]
        else:
            k = out[np.argmin(np.minimum(np.abs(out - a), np.abs(out - b)))] if len(out) else np.flatnonzero(win)[np.argmax(val[win])]
            t = k * stl_dt
        vx_t, ls = veh[o, 0] + veh[o, 2] * t, '-' if reached else '--'
        name, near = TASK.GOAL_NAMES[i], i in TASK.UNTIL_GOALS
        if not near:    # approach regions without their vehicle (drawn at the overtake)
            ax.add_patch(patches.Circle((vx_t, veh[o, 1]), veh[o, 3], color='red', alpha=0.5, label='Vehicle at goal time' if i == 1 else None))
            ax.text(vx_t, veh[o, 1], f"O{o}", ha='center', va='center', fontsize=8, color='white', fontweight='bold')
        c = 'olive' if near else 'purple'
        ax.add_patch(patches.Circle((vx_t + offset_x, goal_y), goal_r, facecolor=c, edgecolor=c, alpha=0.25, linestyle=ls,
                                    label=('Approach region at goal time (until)' if i == TASK.UNTIL_GOALS[0] else None) if near else ('Subgoal at goal time' if i == 1 else None)))
        ax.text(vx_t + offset_x, goal_y, name, ha='center', va='center', color=c, fontweight='bold', fontsize=8)
        if not reached and len(out):
            _mark(ax, labels, p[k], ROBOT_RADIUS, 'purple', f"{name} reached at t = {t:.1f} s (window {goal_windows[i][0]:g}-{goal_windows[i][1]:g} s)", 'Goal reached outside its window')
        elif not reached:
            _mark(ax, labels, p[k], ROBOT_RADIUS, 'purple', f"{name} not reached (closest at t = {t:.1f} s)", 'Goal not reached: closest approach')
    # stays: the first stay that counts, else the longest one started within the window, in cyan with its times (teal; red with
    # "< T s" if too short); untils: leaving the right lane before the approach region is reached (magenta, deepest point)
    margins = [spec.goal_margin(p, veh, g, stl_dt) for g in np.asarray(subgoals)]
    win = [(round(lo / stl_dt), round(hi / stl_dt)) for lo, hi in goal_windows]
    T = TASK.HOLD_STEPS * stl_dt
    for j in TASK.HOLD_GOALS:
        (a, b), st = win[j], spec.stay_interval(margins[j], *win[j], TASK.HOLD_STEPS, stl_dt)
        ok, runs = st is not None, [r for r in _runs(-margins[j]) if r[0] <= b]
        if not ok and runs:
            r = max(runs, key=len)
            st = [r[0] * stl_dt, r[-1] * stl_dt]
        if st is not None:
            k0, k1 = round(st[0] / stl_dt), round(st[1] / stl_dt)
            ax.plot(p[k0:k1 + 1, 0], p[k0:k1 + 1, 1], color='cyan', linewidth=2.0, zorder=9, label=None if 'Stay' in labels else 'Stay')
            labels.add('Stay')
            ax.text(p[k0:k1 + 1, 0].mean(), 4.15, f"{TASK.GOAL_NAMES[j]} stay {st[0]:.1f}-{st[1]:.1f} s" + ("" if ok else f" < {T:g}s"),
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
    in_lane = (idx >= round(lane_window[0] / stl_dt)) & (idx <= round(lane_window[1] / stl_dt))
    road = np.where(in_lane, np.inf, 1.5 - np.abs(p[:, 1] - 2.0))  # off road inside the final window shows as a lane violation
    for r in _runs(road):
        k = r[np.argmin(road[r])]
        _mark(ax, labels, p[k], ROBOT_RADIUS, 'darkorange', f"off road, t = {k * stl_dt:.1f} s ({-road[k]:.2f} m)", 'Off road')
    mv = np.hypot(p[:, None, 0] - veh_x, p[:, None, 1] - veh[None, :, 1]) - 1.0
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
    for i in range(len(obstacles)):
        c = patches.Circle((0, 0), 0.5, color='darkred', alpha=0.6, zorder=5)
        t = ax.text(0, 0, f"O{i}", color='white', ha='center', va='center', fontsize=8, fontweight='bold', zorder=6)
        ax.add_patch(c)
        obs_patches.append(c)
        obs_texts.append(t)
        
  
    colors = ['olive' if i in TASK.UNTIL_GOALS else 'purple' for i in range(len(subgoals))]
    goal_patches = [patches.Circle((0, 0), g[2], color=c, alpha=0.3, linestyle='--', linewidth=2, zorder=4) for g, c in zip(subgoals, colors)]
    goal_texts = [ax.text(0, 0, TASK.GOAL_NAMES[i], color=c, ha='center', fontweight='bold', zorder=4) for i, c in enumerate(colors)]
    for c in goal_patches:
        ax.add_patch(c)

   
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
    # violation (red, shown until DONE_SHOW s after the until ends), the stay timer of a held goal (teal), "done" for DONE_SHOW s, or
    # a stay left too early (red, DONE_SHOW s); history_states starts one step after t = 0
    DONE_SHOW = 3.0
    status_text = ax.text(0.006, 1.02, '', transform=ax.transAxes, ha='left', va='bottom', fontsize=11, fontweight='bold')    # above the map
    status = [('', 'black')] * total_frames
    if goal_windows is not None:
        ts, pos, sg, win = (np.arange(total_frames) + 1) * dt, history_states[:, :2], np.asarray(subgoals), np.asarray(goal_windows)
        m = [g[2] - np.hypot(pos[:, 0] - obs_start_xs[int(g[4])] - obs_vxs[int(g[4])] * ts - g[0], pos[:, 1] - g[1]) for g in sg]
        right = TASK.RIGHT_LANE[1] - np.abs(pos[:, 1] - TASK.RIGHT_LANE[0])
        first_in = lambda i, a: next((k for k in range(total_frames) if a - 1e-9 <= ts[k] <= win[i][1] + 1e-9 and m[i][k] > 0), None)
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
            start, held = None, np.zeros(total_frames)
            for k in range(total_frames):
                inside = m[j][k] > 0
                start = None if not inside else start if start is not None else max(ts[k], win[j][0]) if ts[k] <= win[j][1] + 1e-9 else None
                held[k] = 0.0 if start is None else ts[k] - start
            k_done = int(np.argmax(held >= T - 1e-9)) if (held >= T - 1e-9).any() else total_frames
            for k in range(1, k_done):
                if held[k - 1] > 0 and held[k] == 0:
                    for q in range(k, min(k + round(DONE_SHOW / dt), total_frames)):
                        status[q] = (f"stay in {TASK.GOAL_NAMES[j]}: left after {held[k - 1]:.1f} s (< {T:g} s)", 'red')
            for k in range(total_frames):
                if k < k_done and held[k] > 0:
                    status[k] = (f"stay in {TASK.GOAL_NAMES[j]}: {held[k]:.1f} / {T:g} s", 'teal')
                elif k_done <= k < k_done + round(DONE_SHOW / dt):
                    status[k] = (f"stay in {TASK.GOAL_NAMES[j]}: done", 'teal')
    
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