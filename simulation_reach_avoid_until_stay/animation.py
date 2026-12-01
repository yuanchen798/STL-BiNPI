import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.patheffects as patheffects
from matplotlib.collections import LineCollection
from matplotlib.animation import FuncAnimation, FFMpegWriter

VIDEO_DPI, VIDEO_CRF = 100, 28   # MP4 resolution and x264 quality (higher CRF = smaller file)

# until task (not G1) U G0 over G0's STL window: G1 (AVOID_GOAL) must not be entered before G0 (UNTIL_GOAL) is reached
# (RLtrain/config.py AVOID_GOAL, UNTIL_GOAL)
AVOID_GOAL, UNTIL_GOAL = 1, 0
# stay task F_[a, b] G_[0, HOLD_STEPS] G1: G1 (HOLD_GOAL) held for HOLD_STEPS STL samples from a start within its window
# (RLtrain/config.py HOLD_GOAL, HOLD_STEPS)
HOLD_GOAL, HOLD_STEPS = 1, 25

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
    

    
    fig, ax = plt.subplots(figsize=(10, 10))
    
  
    ROBOT_RADIUS = 0.2
    
   
    ax.add_patch(patches.Circle((0, 0), map_limit, color='k', fill=False, ls='--', label='Boundary'))
    
    
    for i, obs in enumerate(obstacles):
        label = 'Obstacle' if i == 0 else None
        ax.add_patch(patches.Circle((obs[0], obs[1]), obs[2], color='r', alpha=0.3, label=label))
        
  
    for i, g in enumerate(subgoals):
        label = 'Subgoal' if i == 0 else None
        ax.add_patch(patches.Circle((g[0], g[1]), g[2], color='purple', alpha=0.3, label=label))
        ax.text(g[0], g[1], f"G{i}", ha='center', va='center', color='black', fontweight='bold')
    g = np.asarray(subgoals)[AVOID_GOAL]
    ax.add_patch(patches.Circle((g[0], g[1]), g[2], fill=False, hatch='///', edgecolor='purple', linewidth=0,
                                label=f'G{AVOID_GOAL}: no entry before G{UNTIL_GOAL}, stay {HOLD_STEPS * stl_dt:g} s'))

    
    if rl_ref_trajs and len(rl_ref_trajs) > 0:
        lc = LineCollection(rl_ref_trajs, colors='limegreen', linewidths=1.0, alpha=0.5)
        ax.add_collection(lc)
        ax.plot([], [], color='limegreen', linewidth=1.5, label='RL Guidance')

  
    ax.plot(history_states[:, 0], history_states[:, 1], 
            color='blue', linewidth=4.0, alpha=0.9, label='Actual Trajectory') 

  
   
    start_pos = history_states[0]
    start_circle = patches.Circle((start_pos[0], start_pos[1]), ROBOT_RADIUS, 
                                  facecolor='lime', edgecolor='k', zorder=10)
    ax.add_patch(start_circle)
    ax.plot([], [], 'o', mfc='lime', mec='k', ms=10, label='Start (r=0.2)')
    

    end_pos = history_states[-1]
    end_circle = patches.Circle((end_pos[0], end_pos[1]), ROBOT_RADIUS, 
                                facecolor='red', edgecolor='k', zorder=10)
    ax.add_patch(end_circle)
    ax.plot([], [], 'o', mfc='red', mec='k', ms=10, label='End')
    
  
    # failures on the STL samples (as in stl_robustness)
    p, labels, obs = np.asarray(stl_traj)[:, :2], set(), np.asarray(obstacles)
    m = np.linalg.norm(p[:, None] - obs[None, :, :2], axis=-1) - obs[None, :, 2] - ROBOT_RADIUS
    for r in _runs(m.min(1)):
        k = r[np.argmin(m[r].min(1))]
        _mark(ax, labels, p[k], ROBOT_RADIUS, 'red', f"collision with O{m[k].argmin()}, t = {k * stl_dt:.1f} s ({-m[k].min():.2f} m)", 'Collision (deepest point)')
    ws = map_limit - np.linalg.norm(p, axis=1) - ROBOT_RADIUS
    for r in _runs(ws):
        k = r[np.argmin(ws[r])]
        _mark(ax, labels, p[k], ROBOT_RADIUS, 'darkorange', f"out of workspace, t = {k * stl_dt:.1f} s ({-ws[k]:.2f} m)", 'Out of workspace')
    # until: G1 entries (robot margin, as in the STL formula) before the first arrival in G0 within its window (else its window end)
    g, u = np.asarray(subgoals)[AVOID_GOAL], np.asarray(subgoals)[UNTIL_GOAL]
    ts, (lo, hi) = np.arange(len(p)) * stl_dt, goal_windows[UNTIL_GOAL]
    in_u = (np.linalg.norm(p - u[:2], axis=1) <= u[2]) & (ts >= lo - 1e-9) & (ts <= hi + 1e-9)
    t_u = ts[in_u][0] if in_u.any() else hi
    av = np.where(ts <= t_u + 1e-9, np.linalg.norm(p - g[:2], axis=1) - g[2] - ROBOT_RADIUS, np.inf)
    for r in _runs(av):
        k = r[np.argmin(av[r])]
        _mark(ax, labels, p[k], ROBOT_RADIUS, 'magenta', f"entered G{AVOID_GOAL} before G{UNTIL_GOAL}, t = {k * stl_dt:.1f} s ({-av[k]:.2f} m)",
              f'Entered G{AVOID_GOAL} before G{UNTIL_GOAL} (deepest point)', fontsize=10, outline=True)
    for j, (g, (lo, hi)) in enumerate(zip(np.asarray(subgoals), goal_windows)):
        if j != HOLD_GOAL:
            _goal_failure(ax, labels, p, g[2] - np.linalg.norm(p - g[:2], axis=1), j, lo, hi, stl_dt, ROBOT_RADIUS)
    # stay: the first stay that counts, else the longest one that started within the window, drawn in cyan with its times below G1
    # (teal; red with "< T s" if too short); no stay at all is marked as a goal failure
    g, (lo, hi), T = np.asarray(subgoals)[HOLD_GOAL], goal_windows[HOLD_GOAL], HOLD_STEPS * stl_dt
    val, stay = g[2] - np.linalg.norm(p - g[:2], axis=1), first_stay(p, g, lo, hi, stl_dt)
    runs = [r for r in _runs(-val) if r[0] * stl_dt <= hi + 1e-9]
    if stay is None and runs:
        r = max(runs, key=len)
        stay = [r[0] * stl_dt, r[-1] * stl_dt]
        ok = False
    else:
        ok = stay is not None
    if stay is not None:
        a, b = round(stay[0] / stl_dt), round(stay[1] / stl_dt)
        ax.plot(p[a:b + 1, 0], p[a:b + 1, 1], color='cyan', linewidth=2.0, zorder=6, label=f'Stay in G{HOLD_GOAL} ({">=" if ok else "<"} {T:g} s)')
        ax.text(g[0], g[1] - g[2] - 0.15, f"stay {stay[0]:.1f}-{stay[1]:.1f} s" + ("" if ok else f" < {T:g}s"), ha='center', va='top', fontsize=10,
                color='teal' if ok else 'red', fontweight='bold', zorder=12, path_effects=OUTLINE)
    else:
        _goal_failure(ax, labels, p, val, HOLD_GOAL, lo, hi, stl_dt, ROBOT_RADIUS)

    ax.set_title("Simulation Summary: Trajectory & Environment", fontsize=14)
    ax.axis('equal')
    ax.set_xlim(-map_limit - 1, map_limit + 1)
    ax.set_ylim(-map_limit - 1, map_limit + 1)
    ax.grid(True, alpha=0.3)
    
    ax.legend(loc='upper right', framealpha=0.9)
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"✅ saved: {save_path}")


def plot_cbf_safety(time_axis, cbf_values, save_path):
    
    print(f"📊 CBF safety mapping is being drawn: {save_path} ...")
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    cbf_values = np.array(cbf_values)
    
    ax.plot(time_axis, cbf_values, 'k-', linewidth=2.0, label='h(x) Value')
    ax.axhline(0, color='r', linestyle='--', linewidth=2, label='Safety Boundary (h=0)')
    
    ax.fill_between(time_axis, cbf_values, 0, where=(cbf_values < 0), 
                    color='red', alpha=0.3, label='Unsafe Region (h<0)')
    ax.fill_between(time_axis, cbf_values, 0, where=(cbf_values >= 0), 
                    color='green', alpha=0.1, label='Safe Region (h>=0)')
    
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
    
    real_time_fps = int(1.0 / dt)
    print(f"   -> Physical step size dt={dt:.3f}s")
    print(f"   -> Set video frame rate FPS={real_time_fps}")
    
    fig, ax = plt.subplots(figsize=(10, 10))
    

    ROBOT_RADIUS = 0.2

  
    def init_environment():
        ax.set_xlim(-map_limit - 1, map_limit + 1)
        ax.set_ylim(-map_limit - 1, map_limit + 1)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_title("Guided MPPI Simulation (Virtual Clock)")
        
        
        ax.add_patch(patches.Circle((0, 0), map_limit, color='k', fill=False, ls='--'))
        
       
        for obs in obstacles:
            ax.add_patch(patches.Circle((obs[0], obs[1]), obs[2], color='r', alpha=0.4))
            
      
        for i, g in enumerate(subgoals):
            ax.add_patch(patches.Circle((g[0], g[1]), g[2], color='purple', alpha=0.3))
            ax.text(g[0], g[1], f"G{i}", ha='center', va='center', color='black', fontweight='bold')
        g = np.asarray(subgoals)[AVOID_GOAL]
        ax.add_patch(patches.Circle((g[0], g[1]), g[2], fill=False, hatch='///', edgecolor='purple', linewidth=0))
            
        return []

  
    max_samples = 50
    mppi_lines = [
        ax.plot([], [], color='darkorange', linewidth=0.8, alpha=0.6)[0] 
        for _ in range(max_samples)
    ]
    
   
    ref_line, = ax.plot([], [], 'g--', linewidth=2.5, label='RL Guidance', alpha=0.9)
    
   
    traj_line, = ax.plot([], [], 'b-', linewidth=4.0, label='Actual Traj', alpha=0.8)
    
   
    robot_body = patches.Circle((0, 0), ROBOT_RADIUS, fc='dodgerblue', ec='navy', 
                                alpha=1.0, zorder=20, label='Robot (r=0.2)')
    ax.add_patch(robot_body)
    
 
    robot_dir_line, = ax.plot([], [], color='navy', linewidth=2, zorder=21)

    
    legend_elements = [
        patches.Patch(facecolor='none', edgecolor='k', ls='--', label='Boundary'),
        plt.Line2D([0], [0], color='r', marker='o', linestyle='None', alpha=0.4, markersize=10, label='Obstacle'),
        plt.Line2D([0], [0], color='purple', marker='o', linestyle='None', alpha=0.3, markersize=10, label='Subgoal'),
        patches.Patch(facecolor='none', edgecolor='purple', hatch='///', linewidth=0, label=f'G{AVOID_GOAL}: no entry before G{UNTIL_GOAL}, stay {HOLD_STEPS * dt * steps_per_rl:g} s'),
        *([plt.Line2D([0], [0], color='darkorange', lw=0.8, alpha=0.6, label='MPPI Samples')] if mppi_sampled_trajs else []),
        *([plt.Line2D([0], [0], color='green', lw=2.5, ls='--', label='RL Guidance')] if rl_ref_trajs else []),
        plt.Line2D([0], [0], color='b', lw=4.0, alpha=0.8, label='Actual Traj'),
  
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='dodgerblue', 
                   markeredgecolor='navy', markersize=10, label=f'Robot (r={ROBOT_RADIUS}m)'),
    ]
    ax.legend(handles=legend_elements, loc='upper right')


    total_frames = len(history_states)

    # stay timer: time in G1 since the current stay started (not before its window start, only if it started within the
    # window) until a stay of HOLD_STEPS * stl_dt counts, then "done" for DONE_SHOW s; history_states starts one step after t = 0
    DONE_SHOW = 3.0
    stay_text = ax.text(0.02, 0.98, '', transform=ax.transAxes, ha='left', va='top', fontsize=11, color='teal', fontweight='bold', zorder=30)
    T, held = HOLD_STEPS * dt * steps_per_rl, np.zeros(total_frames)
    if goal_windows is not None:
        g, (lo, hi), start = np.asarray(subgoals)[HOLD_GOAL], goal_windows[HOLD_GOAL], None
        for i, inside in enumerate(np.linalg.norm(history_states[:, :2] - g[:2], axis=1) <= g[2]):
            t = (i + 1) * dt
            start = None if not inside else start if start is not None else max(t, lo) if t <= hi + 1e-9 else None
            held[i] = 0.0 if start is None else t - start
    k_done = int(np.argmax(held >= T - 1e-9)) if (held >= T - 1e-9).any() else total_frames
    
    def update(frame):
        if frame % 50 == 0:
            print(f"\r   -> Rendering frame {frame}/{total_frames} ({frame/total_frames*100:.1f}%)", end="")
            
        artists = []
        
     
        curr_traj = history_states[:frame+1]
        traj_line.set_data(curr_traj[:, 0], curr_traj[:, 1])
        artists.append(traj_line)
        
       
        curr_state = history_states[frame]
        x, y = curr_state[0], curr_state[1]
        
        
        robot_body.center = (x, y)
        artists.append(robot_body)
        
       
        if len(curr_state) > 2:
            theta = curr_state[2]
           
            end_x = x + ROBOT_RADIUS * np.cos(theta)
            end_y = y + ROBOT_RADIUS * np.sin(theta)
            robot_dir_line.set_data([x, end_x], [y, end_y])
            artists.append(robot_dir_line)
        
      
        # cleared explicitly: saving the video redraws the whole figure, so an artist left out of the returned list stays visible
        show = goal_windows is not None and ((frame < k_done and held[frame] > 0) or k_done <= frame < k_done + round(DONE_SHOW / dt))
        stay_text.set_text(f"stay in G{HOLD_GOAL}: " + ("done" if frame >= k_done else f"{held[frame]:.1f} / {T:g} s") if show else '')
        artists.append(stay_text)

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


    init_environment()  # draw the scene once: FuncAnimation calls init_func 3 times, stacking the transparent patches
    ani = FuncAnimation(fig, update, frames=total_frames, init_func=lambda: [], 
                        blit=True, interval=20)
    
    print("\n   -> Encoding is using FFmpeg ...")
    try:
        ani.save(save_path, writer=FFMpegWriter(fps=real_time_fps, codec='libx264', extra_args=['-crf', str(VIDEO_CRF), '-preset', 'medium', '-pix_fmt', 'yuv420p', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2']), dpi=VIDEO_DPI)
        print(f"\n✅ The animation is generated: {save_path}")
    except Exception as e:
        print(f"\n❌ Error: Failed to generate MP4.")
        print(f"   Cause: {e}")
        
    plt.close(fig)