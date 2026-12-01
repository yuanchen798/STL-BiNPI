import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import LineCollection
from matplotlib.animation import FuncAnimation, FFMpegWriter

VIDEO_DPI, VIDEO_CRF = 100, 28   # MP4 resolution and x264 quality (higher CRF = smaller file)

def _runs(margin):
    # runs of consecutive STL samples with a negative margin
    idx = np.flatnonzero(margin < 0)
    return np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []


def _mark(ax, labels, xy, radius, color, text, label):
    # dashed robot circle and a note at a failure; one legend entry per failure type
    ax.add_patch(patches.Circle(xy, radius, fill=False, edgecolor=color, linestyle='--', linewidth=1.5, zorder=11, label=None if label in labels else label))
    labels.add(label)
    ax.text(xy[0], xy[1] + radius + 0.15, text, ha='center', va='bottom', fontsize=7, color=color, fontweight='bold', zorder=12)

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
        ax.add_patch(patches.Circle((vx_t, veh[o, 1]), veh[o, 3], color='red', alpha=0.5, label='Vehicle at goal time' if i == 0 else None))
        ax.text(vx_t, veh[o, 1], f"O{o}", ha='center', va='center', fontsize=8, color='white', fontweight='bold')
        ax.add_patch(patches.Circle((vx_t + offset_x, goal_y), goal_r, facecolor='purple', edgecolor='purple', alpha=0.25, linestyle=ls, label='Subgoal at goal time' if i == 0 else None))
        ax.text(vx_t + offset_x, goal_y, f"G{i}", ha='center', va='center', color='purple', fontweight='bold', fontsize=8)
        if not reached and len(out):
            _mark(ax, labels, p[k], ROBOT_RADIUS, 'purple', f"G{i} reached at t = {t:.1f} s (window {goal_windows[i][0]:g}-{goal_windows[i][1]:g} s)", 'Goal reached outside its window')
        elif not reached:
            _mark(ax, labels, p[k], ROBOT_RADIUS, 'purple', f"G{i} not reached (closest at t = {t:.1f} s)", 'Goal not reached: closest approach')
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
    save_path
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
        
  
    goal_patches = [patches.Circle((0, 0), g[2], color='purple', alpha=0.3, linestyle='--', linewidth=2, zorder=4) for g in subgoals]
    goal_texts = [ax.text(0, 0, f"G{i}", color='purple', ha='center', fontweight='bold', zorder=4) for i in range(len(subgoals))]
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
    
    time_text = ax.text(0.02, 0.9, '', transform=ax.transAxes, fontsize=12, fontweight='bold')

  
    total_frames = len(history_states)
    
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