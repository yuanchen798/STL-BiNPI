import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.patheffects as patheffects
from matplotlib.collections import LineCollection
from matplotlib.animation import FuncAnimation, FFMpegWriter

VIDEO_DPI, VIDEO_CRF = 100, 28   # MP4 resolution and x264 quality (higher CRF = smaller file)


# [x_fixed, y_min, y_max, speed, radius, offset]
INTERNAL_DYN_OBS_PARAMS = np.array([
    [7.3, 0.5, 9.5, 0.4, 0.5, 9.0]    # until + stay task: the second obstacle of simulation_maze_dualdyn
])
# until task (not G1) U G0 over G0's STL window: G1 (AVOID_GOAL) must not be entered before G0 (UNTIL_GOAL) is reached;
# stay task F G_[0, HOLD_STEPS] G1 (RLtrain/config.py AVOID_GOAL, UNTIL_GOAL, HOLD_GOAL, HOLD_STEPS)
AVOID_GOAL, UNTIL_GOAL = 1, 0
HOLD_GOAL, HOLD_STEPS = 1, 25

def get_dyn_pos_internal(t, param):
    
    x_fixed, y_min, y_max, speed, _, offset = param
    length = y_max - y_min
    cycle = 2.0 * length
    dist = t * speed + offset
    mod = dist % cycle
    if mod <= length:
        y = y_min + mod
    else:
        y = y_max - (mod - length)
    return x_fixed, y

def _runs(margin):
    # runs of consecutive STL samples with a negative margin
    idx = np.flatnonzero(margin < 0)
    return np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []


def first_stay(xy, g, lo, hi, stl_dt):
    # first run of STL samples in goal g that holds it for HOLD_STEPS samples from a start within [lo, hi] s (as in the STL
    # formula), as [first, last] s of the run; None if there is none
    val = g[2] - np.linalg.norm(np.asarray(xy)[:, :2] - g[:2], axis=1)
    a, b = round(lo / stl_dt), round(hi / stl_dt)
    for r in _runs(-val):
        if max(r[0], a) <= min(r[-1] - HOLD_STEPS, b):
            return [round(float(r[0] * stl_dt), 2), round(float(r[-1] * stl_dt), 2)]
    return None


# white outline that keeps a note readable over the trajectory
OUTLINE = [patheffects.withStroke(linewidth=3, foreground='white')]


def _mark(ax, labels, xy, radius, color, text, label, fontsize=7, outline=False):
    # dashed robot circle and a note at a failure; one legend entry per failure type
    ax.add_patch(patches.Circle(xy, radius, fill=False, edgecolor=color, linestyle='--', linewidth=1.5, zorder=11, label=None if label in labels else label))
    labels.add(label)
    ax.text(xy[0], xy[1] + radius + 0.15, text, ha='center', va='bottom', fontsize=fontsize, color=color, fontweight='bold', zorder=12,
            path_effects=OUTLINE if outline else None)

def _goal_failure(ax, labels, p, val, j, lo, hi, stl_dt, radius):
    # val: goal predicate on the STL samples, window [lo, hi] s inclusive; mark only if it fails
    idx = np.arange(len(val))
    a, b = round(lo / stl_dt), round(hi / stl_dt)
    win = (idx >= a) & (idx <= b)
    if (val[win] > 0).any():
        return
    out = np.flatnonzero(val > 0)
    if len(out):
        k = out[np.argmin(np.minimum(np.abs(out - a), np.abs(out - b)))]
        _mark(ax, labels, p[k], radius, 'purple', f"G{j} reached at t = {k * stl_dt:.1f} s (window {lo:g}-{hi:g} s)", 'Goal reached outside its window')
    else:
        k = np.flatnonzero(win)[np.argmax(val[win])]
        _mark(ax, labels, p[k], radius, 'purple', f"G{j} not reached (closest at t = {k * stl_dt:.1f} s)", 'Goal not reached: closest approach')

def plot_static_trajectory(
    history_states, 
    rl_ref_trajs, 
    obstacles, 
    subgoals, 
    map_limit, 
    save_path,
    stl_traj,
    stl_dt,
    goal_windows
):
    
    print(f"📊  {save_path} ...")
    
   
    fig, ax = plt.subplots(figsize=(14, 10))
    
   
    ax.add_patch(patches.Rectangle((0, 0), 12.0, 10.0, color='k', fill=False, ls='--', lw=2, label='Boundary'))
    
    
    if obstacles is not None:
        obstacles_np = np.array(obstacles)
        for i, obs in enumerate(obstacles_np):
            label = 'Obstacle' if i == 0 else None
            if len(obs) == 3: # Circle
                ax.add_patch(patches.Circle((obs[0], obs[1]), obs[2], color='r', alpha=0.3, label=label))
            elif len(obs) == 4: # Rectangle
                cx, cy, w, h = obs
                lx, ly = cx - w / 2.0, cy - h / 2.0
                ax.add_patch(patches.Rectangle((lx, ly), w, h, color='r', alpha=0.3, label=label))
        
    
    for i, p in enumerate(INTERNAL_DYN_OBS_PARAMS[(INTERNAL_DYN_OBS_PARAMS[:, 0] >= 0.0) & (INTERNAL_DYN_OBS_PARAMS[:, 0] <= 12.0)]):
        x, y_min, y_max, speed, r, _ = p
        ax.add_patch(patches.Rectangle((x - r, y_min - r), 2 * r, y_max - y_min + 2 * r, color='darkred', alpha=0.15, label='Dynamic obstacle range' if i == 0 else None))
        (x0, y0), (_, y1) = get_dyn_pos_internal(0.0, p), get_dyn_pos_internal(0.1, p)
        ax.add_patch(patches.Circle((x0, y0), r, color='darkred', alpha=0.7, zorder=5, label='Dynamic obstacle (t=0)' if i == 0 else None))
        d = np.sign(y1 - y0)
        # arrow: initial direction, length = distance covered in 2.5 s
        ax.arrow(x0, y0 + d * r, 0, d * 2.5 * speed, width=0.05, head_width=0.3, length_includes_head=True, color='darkred', zorder=6)

    if subgoals is not None:
        for i, g in enumerate(subgoals):
            label = 'Subgoal' if i == 0 else None
            ax.add_patch(patches.Circle((g[0], g[1]), g[2], color='purple', alpha=0.3, label=label))
            ax.text(g[0], g[1], f"G{i}", ha='center', va='center', color='black', fontweight='bold')
        g = np.asarray(subgoals)[AVOID_GOAL]
        ax.add_patch(patches.Circle((g[0], g[1]), g[2], fill=False, hatch='///', edgecolor='purple', linewidth=0,
                                    label=f'G{AVOID_GOAL}: no entry before G{UNTIL_GOAL}, stay {HOLD_STEPS * stl_dt:g} s'))

    if rl_ref_trajs and len(rl_ref_trajs) > 0:
        try:
            lc = LineCollection(rl_ref_trajs, colors='limegreen', linewidths=1.0, alpha=0.5)
            ax.add_collection(lc)
        except:
            pass
        ax.plot([], [], color='limegreen', linewidth=1.5, label='RL Guidance')

    
    if len(history_states) > 0:
        history_states = np.array(history_states)
        ax.plot(history_states[:, 0], history_states[:, 1], 
                color='blue', linewidth=4.0, alpha=0.9, label='Actual Trajectory') 

        ax.add_patch(patches.Circle(history_states[0, :2], 0.2, facecolor='lime', edgecolor='k', zorder=10))
        ax.plot([], [], 'o', mfc='lime', mec='k', ms=10, label='Start (r=0.2)')
        ax.add_patch(patches.Circle(history_states[-1, :2], 0.2, facecolor='red', edgecolor='k', zorder=10))
        ax.plot([], [], 'o', mfc='red', mec='k', ms=10, label='End')
    
   
    # failures on the STL samples (as in stl_robustness)
    ROBOT_RADIUS = 0.2
    p, ts, labels, boxes = np.asarray(stl_traj)[:, :2], np.arange(len(stl_traj)) * stl_dt, set(), np.asarray(obstacles)
    d = np.abs(p[:, None] - boxes[None, :, :2]) - boxes[None, :, 2:] / 2.0
    m = np.linalg.norm(np.maximum(d, 0.0), axis=-1) + np.minimum(d.max(-1), 0.0) - ROBOT_RADIUS
    for r in _runs(m.min(1)):
        k = r[np.argmin(m[r].min(1))]
        _mark(ax, labels, p[k], ROBOT_RADIUS, 'red', f"collision with wall {m[k].argmin()}, t = {ts[k]:.1f} s ({-m[k].min():.2f} m)", 'Collision (deepest point)')
    for o, prm in enumerate(INTERNAL_DYN_OBS_PARAMS):
        c = np.array([get_dyn_pos_internal(t, prm) for t in ts])
        md = np.linalg.norm(p - c, axis=1) - ROBOT_RADIUS - prm[4]
        for r in _runs(md):
            k = r[np.argmin(md[r])]
            ax.add_patch(patches.Circle(c[k], prm[4], fill=False, edgecolor='red', linestyle='--', linewidth=1.5, zorder=11))
            _mark(ax, labels, p[k], ROBOT_RADIUS, 'red', f"collision with moving obstacle {o}, t = {ts[k]:.1f} s ({-md[k]:.2f} m)", 'Collision (deepest point)')
    ws = np.minimum(p.min(1), (np.array([12.0, 10.0]) - p).min(1)) - ROBOT_RADIUS
    for r in _runs(ws):
        k = r[np.argmin(ws[r])]
        _mark(ax, labels, p[k], ROBOT_RADIUS, 'darkorange', f"out of workspace, t = {ts[k]:.1f} s ({-ws[k]:.2f} m)", 'Out of workspace')
    # until: G1 entries (robot margin, as in the STL formula) before the first arrival in G0 within its window (else its window end)
    g, u = np.asarray(subgoals)[AVOID_GOAL], np.asarray(subgoals)[UNTIL_GOAL]
    lo, hi = goal_windows[UNTIL_GOAL]
    in_u = (np.linalg.norm(p - u[:2], axis=1) <= u[2]) & (ts >= lo - 1e-9) & (ts <= hi + 1e-9)
    t_u = ts[in_u][0] if in_u.any() else hi
    av = np.where(ts <= t_u + 1e-9, np.linalg.norm(p - g[:2], axis=1) - g[2] - ROBOT_RADIUS, np.inf)
    for r in _runs(av):
        k = r[np.argmin(av[r])]
        _mark(ax, labels, p[k], ROBOT_RADIUS, 'magenta', f"entered G{AVOID_GOAL} before G{UNTIL_GOAL}, t = {ts[k]:.1f} s",
              f'Entered G{AVOID_GOAL} before G{UNTIL_GOAL} (deepest point)', fontsize=10, outline=True)
    for j, (g, (lo, hi)) in enumerate(zip(np.asarray(subgoals), goal_windows)):
        if j != HOLD_GOAL:
            _goal_failure(ax, labels, p, g[2] - np.linalg.norm(p - g[:2], axis=1), j, lo, hi, stl_dt, ROBOT_RADIUS)
    # stay: the first stay that counts, else the longest one that started within the window, drawn in cyan with its times below G1
    # (teal; red with "< T s" if too short); no stay at all is marked as a goal failure
    g, (lo, hi), T = np.asarray(subgoals)[HOLD_GOAL], goal_windows[HOLD_GOAL], HOLD_STEPS * stl_dt
    val, stay = g[2] - np.linalg.norm(p - g[:2], axis=1), first_stay(p, g, lo, hi, stl_dt)
    runs = [r for r in _runs(-val) if r[0] * stl_dt <= hi + 1e-9]
    ok = stay is not None
    if stay is None and runs:
        r = max(runs, key=len)
        stay = [r[0] * stl_dt, r[-1] * stl_dt]
    if stay is not None:
        a, b = round(stay[0] / stl_dt), round(stay[1] / stl_dt)
        ax.plot(p[a:b + 1, 0], p[a:b + 1, 1], color='cyan', linewidth=2.0, zorder=6, label=f'Stay in G{HOLD_GOAL} ({">=" if ok else "<"} {T:g} s)')
        ax.text(g[0], g[1] - g[2] - 0.15, f"stay {stay[0]:.1f}-{stay[1]:.1f} s" + ("" if ok else f" < {T:g}s"), ha='center', va='top', fontsize=10,
                color='teal' if ok else 'red', fontweight='bold', zorder=12, path_effects=OUTLINE)
    else:
        _goal_failure(ax, labels, p, val, HOLD_GOAL, lo, hi, stl_dt, ROBOT_RADIUS)

    ax.set_title("Simulation Summary: Trajectory & Environment", fontsize=16)
    ax.set_aspect('equal')
    
  
    ax.set_xlim(-1.0, 13.0)
    ax.set_ylim(-1.0, 11.0)
    ax.grid(True, alpha=0.3)
    
   
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), borderaxespad=0., fontsize=12)
    
    plt.tight_layout() 
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"✅ saved: {save_path}")


def plot_cbf_safety(time_axis, cbf_values, save_path):
    
    print(f"📊 CBF safety mapping is being drawn: {save_path} ...")
    fig, ax = plt.subplots(figsize=(10, 5))
    cbf_values = np.array(cbf_values)
    ax.plot(time_axis, cbf_values, 'k-', linewidth=2.0, label='h(x) Value')
    ax.axhline(0, color='r', linestyle='--', linewidth=2, label='Safety Boundary (h=0)')
    ax.fill_between(time_axis, cbf_values, 0, where=(cbf_values < 0), color='red', alpha=0.3, label='Unsafe Region (h<0)')
    ax.fill_between(time_axis, cbf_values, 0, where=(cbf_values >= 0), color='green', alpha=0.1, label='Safe Region (h>=0)')
    ax.set_title("Safety Verification (Control Barrier Function)", fontsize=14)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("h(x)")
    ax.grid(True, alpha=0.5)
    ax.legend(loc='upper right')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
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
    
    real_time_fps = int(1.0 / dt) if dt > 0 else 30
    print(f"   ->  dt={dt:.3f}s")
    print(f"   ->  FPS={real_time_fps}")
    
    
    fig, ax = plt.subplots(figsize=(14, 10))
    
    
    ax.set_xlim(-1.0, 13.0)
    ax.set_ylim(-1.0, 11.0)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_title("Guided MPPI Simulation (Virtual Clock)", fontsize=16)
    
   
    ax.add_patch(patches.Rectangle((0, 0), 12.0, 10.0, color='k', fill=False, ls='--', lw=2, label='Boundary'))
    
    
    if obstacles is not None:
        obstacles_np = np.array(obstacles)
        for obs in obstacles_np:
            if len(obs) == 3:
                ax.add_patch(patches.Circle((obs[0], obs[1]), obs[2], color='r', alpha=0.4))
            elif len(obs) == 4:
                cx, cy, w, h = obs
                lx = cx - w / 2.0
                ly = cy - h / 2.0
                ax.add_patch(patches.Rectangle((lx, ly), w, h, color='r', alpha=0.4))
            
  
    if subgoals is not None:
        subgoals_np = np.array(subgoals)
        for i, g in enumerate(subgoals_np):
            ax.add_patch(patches.Circle((g[0], g[1]), g[2], color='purple', alpha=0.3))
            ax.text(g[0], g[1], f"G{i}", ha='center', va='center', color='black', fontweight='bold')
        g = subgoals_np[AVOID_GOAL]
        ax.add_patch(patches.Circle((g[0], g[1]), g[2], fill=False, hatch='///', edgecolor='purple', linewidth=0))
            
   
    dyn_patches = []
    for param in INTERNAL_DYN_OBS_PARAMS:
        r = param[4]
     
        patch = patches.Circle((0, 0), r, color='darkred', alpha=0.7, zorder=15)
        ax.add_patch(patch)
        dyn_patches.append(patch)

  
    max_samples = 50
    mppi_lines = [
        ax.plot([], [], color='darkorange', linewidth=0.8, alpha=0.6)[0] 
        for _ in range(max_samples)
    ]
    
   
    ref_line, = ax.plot([], [], 'g--', linewidth=2.5, label='RL Guidance', alpha=0.9)
    
    
    robot_patch = patches.Circle((0, 0), 0.2, color='gold', zorder=20, label='Robot')
    ax.add_patch(robot_patch)
    
  
    traj_line, = ax.plot([], [], 'b-', linewidth=4.0, label='Actual Traj', alpha=0.8)
    
    
    legend_elements = [
        plt.Line2D([0], [0], color='k', ls='--', lw=2, label='Boundary'),
        plt.Line2D([0], [0], color='r', marker='s', linestyle='None', alpha=0.4, markersize=10, label='Static Obs'),
        plt.Line2D([0], [0], color='darkred', marker='o', linestyle='None', alpha=0.7, markersize=10, label='Dyn Obs'),
        plt.Line2D([0], [0], color='purple', marker='o', linestyle='None', alpha=0.3, markersize=10, label='Goal'),
        patches.Patch(facecolor='none', edgecolor='purple', hatch='///', linewidth=0, label=f'G{AVOID_GOAL}: no entry\nbefore G{UNTIL_GOAL},\nstay {HOLD_STEPS * dt * steps_per_rl:g} s'),
        plt.Line2D([0], [0], color='darkorange', lw=1, label='MPPI Samples'),
        plt.Line2D([0], [0], color='green', lw=2.5, ls='--', label='RL Guidance'),
        plt.Line2D([0], [0], color='blue', lw=4.0, label='Actual Traj'),
        plt.Line2D([0], [0], color='gold', marker='o', linestyle='None', markersize=10, label='Robot'),
    ]
    ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.02, 1.0), borderaxespad=0., fontsize=12)

    total_frames = len(history_states)

    # stay timer: time in G1 since the current stay started (not before its window start, only if it started within the
    # window) until a stay of HOLD_STEPS * stl_dt counts, then "done" for DONE_SHOW s; history_states starts one step after t = 0
    DONE_SHOW = 3.0
    stay_text = ax.text(0.02, 0.98, '', transform=ax.transAxes, ha='left', va='top', fontsize=11, color='teal', fontweight='bold', zorder=30)
    T, held = HOLD_STEPS * dt * steps_per_rl, np.zeros(total_frames)
    if goal_windows is not None:
        g, (lo, hi), start = np.asarray(subgoals)[HOLD_GOAL], goal_windows[HOLD_GOAL], None
        for i, inside in enumerate(np.linalg.norm(np.asarray(history_states)[:, :2] - g[:2], axis=1) <= g[2]):
            t = (i + 1) * dt
            start = None if not inside else start if start is not None else max(t, lo) if t <= hi + 1e-9 else None
            held[i] = 0.0 if start is None else t - start
    k_done = int(np.argmax(held >= T - 1e-9)) if (held >= T - 1e-9).any() else total_frames
    # failures, shown from the moment they are decided and kept to the end: the stay once its window is over with no stay done
    # or running (k_fail), the until once G1 (robot margin, as in the STL formula) is entered before the first arrival in G0
    # within its window (k_until); the stay timer is hidden while the until is violated, i.e. up to the G0 arrival (t_hide)
    ROBOT_RADIUS = 0.2
    fail_text = until_text = None
    k_fail = k_until = total_frames
    t_hide = -np.inf
    if goal_windows is not None:
        t_all, xy = (np.arange(total_frames) + 1) * dt, np.asarray(history_states)[:, :2]
        failed = (np.arange(total_frames) < k_done) & (t_all > hi + 1e-9) & (held == 0)
        if failed.any():
            k_fail = int(np.argmax(failed))
            longest = held[:k_fail].max(initial=0.0)
            fail_text = f"stay in G{HOLD_GOAL} failed: " + (f"left after {longest:.1f} s < {T:g} s" if longest > 0 else f"not reached by {hi:g} s")
        u, a, (lo_u, hi_u) = np.asarray(subgoals)[UNTIL_GOAL], np.asarray(subgoals)[AVOID_GOAL], goal_windows[UNTIL_GOAL]
        in_u = (np.linalg.norm(xy - u[:2], axis=1) <= u[2]) & (t_all >= lo_u - 1e-9) & (t_all <= hi_u + 1e-9)
        t_u = t_all[in_u][0] if in_u.any() else hi_u
        entered = (t_all <= t_u + 1e-9) & (np.linalg.norm(xy - a[:2], axis=1) - a[2] - ROBOT_RADIUS <= 0.0)
        if entered.any():
            k_until = int(np.argmax(entered))
            until_text, t_hide = f"until violated: entered G{AVOID_GOAL} before G{UNTIL_GOAL}", t_u
    until_line = ax.text(0.02, 0.945, '', transform=ax.transAxes, ha='left', va='top', fontsize=11, color='magenta', fontweight='bold', zorder=30)
    
    def update(frame):
        if frame % 50 == 0:
            print(f"\r   -> Rendering frame {frame}/{total_frames} ({frame/total_frames*100:.1f}%)", end="")
            
        artists = []
        t_now = (frame + 1) * dt  # history_states[frame] is the state after step frame + 1
        
   
        curr_pos = history_states[frame]
        robot_patch.center = (curr_pos[0], curr_pos[1])
        artists.append(robot_patch)
        
      
        curr_traj = np.array(history_states[:frame+1])
        traj_line.set_data(curr_traj[:, 0], curr_traj[:, 1])
        artists.append(traj_line)
        
       
        for i, param in enumerate(INTERNAL_DYN_OBS_PARAMS):
            dx, dy = get_dyn_pos_internal(t_now, param)
            dyn_patches[i].center = (dx, dy)
            artists.append(dyn_patches[i])

        # cleared explicitly: saving the video redraws the whole figure, so an artist left out of the returned list stays visible
        show = goal_windows is not None and t_now > t_hide + 1e-9 and ((frame < k_done and held[frame] > 0) or k_done <= frame < k_done + round(DONE_SHOW / dt))
        stay_text.set_text(fail_text if frame >= k_fail else f"stay in G{HOLD_GOAL}: " + ("done" if frame >= k_done else f"{held[frame]:.1f} / {T:g} s") if show else '')
        stay_text.set_color('red' if frame >= k_fail else 'teal')
        artists.append(stay_text)
        until_line.set_text(until_text if frame >= k_until else '')
        artists.append(until_line)
        
      
        rl_idx = frame // steps_per_rl
        if rl_ref_trajs and rl_idx < len(rl_ref_trajs):
            ref = rl_ref_trajs[rl_idx]
            ref_line.set_data(ref[:, 0], ref[:, 1])
            artists.append(ref_line)
            
       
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
        
        return artists

    def init(): return []

    ani = FuncAnimation(fig, update, frames=total_frames, init_func=init, 
                        blit=True, interval=20)
    
    print("\n   -> is using FFmpeg encoding (guaranteed 1:1 live playback)...")
    
    
    plt.tight_layout()
    
    try:
        ani.save(save_path, writer=FFMpegWriter(fps=real_time_fps, codec='libx264', extra_args=['-crf', str(VIDEO_CRF), '-preset', 'medium', '-pix_fmt', 'yuv420p', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2']), dpi=VIDEO_DPI)
        print(f"\n✅ The animation is generated: {save_path}")
    except Exception as e:
        print(f"\n❌ Error: Failed to generate MP4.")
        print(f"   Reason: {e}")
        print("   Hint: Please check if FFmpeg is installed. If it fails, try saving as a GIF.")
    plt.close(fig)
    

'''
#  There is no visual version of the dynamic obstacles
def generate_mppi_animation(
    history_states,       
    rl_ref_trajs,         
    mppi_sampled_trajs,   
    obstacles,            
    subgoals,             
    map_limit,            
    steps_per_rl,         
    dt,                   
    save_path
):
    
    print(f"🎬 Initializing animation generation: {save_path}")
    
    real_time_fps = int(1.0 / dt) if dt > 0 else 30
    print(f"   -> Physical step size dt={dt:.3f}s")
    print(f"   -> Set video frame rate FPS={real_time_fps} (to match real time)")
    
    fig, ax = plt.subplots(figsize=(14, 10))
    
    ax.set_xlim(-1.0, 13.0)
    ax.set_ylim(-1.0, 11.0)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_title("Guided MPPI Simulation (Virtual Clock)", fontsize=16)
    
    ax.add_patch(patches.Rectangle((0, 0), 12.0, 10.0, color='k', fill=False, ls='--', lw=2, label='Boundary'))
    

    if obstacles is not None:
        obstacles_np = np.array(obstacles)
        for obs in obstacles_np:
            if len(obs) == 3:
                ax.add_patch(patches.Circle((obs[0], obs[1]), obs[2], color='r', alpha=0.4))
            elif len(obs) == 4:
                cx, cy, w, h = obs
                lx = cx - w / 2.0
                ly = cy - h / 2.0
                ax.add_patch(patches.Rectangle((lx, ly), w, h, color='r', alpha=0.4))
            

    if subgoals is not None:
        subgoals_np = np.array(subgoals)
        for i, g in enumerate(subgoals_np):
            ax.add_patch(patches.Circle((g[0], g[1]), g[2], color='purple', alpha=0.3))
            ax.text(g[0], g[1], f"G{i}", ha='center', va='center', color='black', fontweight='bold')
            

    
  
    dyn_patches = []
    for param in INTERNAL_DYN_OBS_PARAMS:
        r = param[4]
        patch = patches.Circle((0, 0), r, color='darkred', alpha=0.7, zorder=15)
        ax.add_patch(patch)
        dyn_patches.append(patch)


    max_samples = 50
    mppi_lines = [
        ax.plot([], [], color='darkorange', linewidth=0.8, alpha=0.6)[0] 
        for _ in range(max_samples)
    ]
    
  
    ref_line, = ax.plot([], [], 'g--', linewidth=2.5, label='RL Guidance', alpha=0.9)
    
    
    robot_patch = patches.Circle((0, 0), 0.2, color='gold', zorder=20, label='Robot')
    ax.add_patch(robot_patch)
    
   
    traj_line, = ax.plot([], [], 'b-', linewidth=4.0, label='Actual Traj', alpha=0.8)
    
    
    legend_elements = [
        plt.Line2D([0], [0], color='k', ls='--', lw=2, label='Boundary'),
        plt.Line2D([0], [0], color='r', marker='s', linestyle='None', alpha=0.4, markersize=10, label='Static Obs'),
        plt.Line2D([0], [0], color='darkred', marker='o', linestyle='None', alpha=0.7, markersize=10, label='Dyn Obs'),
        plt.Line2D([0], [0], color='purple', marker='o', linestyle='None', alpha=0.3, markersize=10, label='Goal'),
        plt.Line2D([0], [0], color='darkorange', lw=1, label='MPPI Samples'),
        plt.Line2D([0], [0], color='green', lw=2.5, ls='--', label='RL Guidance'),
        plt.Line2D([0], [0], color='blue', lw=4.0, label='Actual Traj'),
        plt.Line2D([0], [0], color='gold', marker='o', linestyle='None', markersize=10, label='Robot'),
    ]
    ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.02, 1.0), borderaxespad=0., fontsize=12)

    total_frames = len(history_states)
    
    def update(frame):
        if frame % 50 == 0:
            print(f"\r   -> Rendering frame {frame}/{total_frames} ({frame/total_frames*100:.1f}%)", end="")
            
        artists = []
        t_now = (frame + 1) * dt  # history_states[frame] is the state after step frame + 1
        
        
        curr_pos = history_states[frame]
        robot_patch.center = (curr_pos[0], curr_pos[1])
        artists.append(robot_patch)

        curr_traj = np.array(history_states[:frame+1])
        traj_line.set_data(curr_traj[:, 0], curr_traj[:, 1])
        artists.append(traj_line)
        

        for i, param in enumerate(INTERNAL_DYN_OBS_PARAMS):
            dx, dy = get_dyn_pos_internal(t_now, param)
            dyn_patches[i].center = (dx, dy)
            artists.append(dyn_patches[i])
        
      
        rl_idx = frame // steps_per_rl
        if rl_ref_trajs and rl_idx < len(rl_ref_trajs):
            ref = rl_ref_trajs[rl_idx]
            ref_line.set_data(ref[:, 0], ref[:, 1])
            artists.append(ref_line)
            
      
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
        
        return artists

    def init(): return []

    ani = FuncAnimation(fig, update, frames=total_frames, init_func=init, 
                        blit=True, interval=20)
    
    print("\n   -> Encoding in FFmpeg (guaranteed 1:1 live playback)...")
    
    plt.tight_layout()
    
    try:
        ani.save(save_path, writer=FFMpegWriter(fps=real_time_fps, codec='libx264', extra_args=['-crf', str(VIDEO_CRF), '-preset', 'medium', '-pix_fmt', 'yuv420p', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2']), dpi=VIDEO_DPI)
        print(f"\n✅ The animation is generated: {save_path}")
    except Exception as e:
        print(f"\n❌ Error: Failed to generate MP4。")
        print(f"   Cause: {e}")
        
    plt.close(fig)
'''