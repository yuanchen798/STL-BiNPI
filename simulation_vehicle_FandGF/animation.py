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

# task constants as RLtrain/config.py (checked by mppi.py)
TASK = SimpleNamespace(GOAL_NAMES=("F1", "M1", "F2", "M2", "F3", "M3", "F4"), GF=dict(visits=(1, 3, 5), a=40, b=195, c=0, d=80),
                       MAP_SIZE=24.0, BLOCKS=((4.0, 10.0, 4.0, 10.0), (14.0, 20.0, 4.0, 10.0), (4.0, 10.0, 14.0, 20.0), (14.0, 20.0, 14.0, 20.0)),
                       N_VEH=4)
PAIR = {0: "φ1∧φ2", 2: "φ3∧φ4", 4: "φ5∧φ6", 6: "φ7∧φ8"}
BAY_NAME = "φ9"
VIEW = (-2.0, 26.0)    # both axes
ROBOT_RADIUS = 0.5
DONE_SHOW = 3.0


def _runs(margin):
    # runs of consecutive STL samples with a negative margin
    idx = np.flatnonzero(margin < 0)
    return np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []


def _mark(ax, labels, xy, radius, color, text, label):
    # dashed robot circle and a note above it at a failure; one legend entry per failure type
    ax.add_patch(patches.Circle(xy, radius, fill=False, edgecolor=color, linestyle='--', linewidth=1.5, zorder=11, label=None if label in labels else label))
    labels.add(label)
    if text:
        ax.text(xy[0], xy[1] + radius + 0.15, text, ha='center', va='bottom', fontsize=10, color=color, fontweight='bold', zorder=12,
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))


def _road(ax):
    # the square [0, S]^2 without the blocks: a ring road with a cross through its centre; lane lines on the centre of each road
    S, mid = TASK.MAP_SIZE, TASK.MAP_SIZE / 2
    ax.set_facecolor('#eef2e6')
    ax.add_patch(patches.Rectangle((0, 0), S, S, facecolor='#d9d9d9', edgecolor='black', linewidth=3, zorder=0))
    for x0, x1, y0, y1 in TASK.BLOCKS:
        ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor='#eef2e6', edgecolor='black', linewidth=3, zorder=1))
    w = TASK.BLOCKS[0][0]    # road width (the ring)
    c = w / 2
    lane = dict(color='white', linestyle='--', linewidth=1.5, zorder=1)
    ax.plot([c, S - c, S - c, c, c], [c, c, S - c, S - c, c], **lane)
    ax.plot([mid, mid], [w, S - w], **lane)
    ax.plot([w, S - w], [mid, mid], **lane)


def _cfg():
    return SimpleNamespace(GF=TASK.GF, GOAL_NAMES=TASK.GOAL_NAMES, MAP_SIZE=TASK.MAP_SIZE, BLOCKS=TASK.BLOCKS, N_VEH=TASK.N_VEH)


def _f_label(ax, g, text, color):
    # label of an F goal outside the map, next to its side (bottom / top below / above it, left / right turned along it)
    S, x, y = TASK.MAP_SIZE, g[0], g[1]
    kw = dict(fontsize=9, color=color, fontweight='bold', zorder=12)
    if y < 0.25 * S:
        ax.text(x, -0.15, text, ha='center', va='top', **kw)
    elif y > 0.75 * S:
        ax.text(x, S + 0.15, text, ha='center', va='bottom', **kw)
    elif x > 0.75 * S:
        ax.text(S + 0.15, y, text, ha='left', va='center', rotation=-90, **kw)
    else:
        ax.text(-0.15, y, text, ha='right', va='center', rotation=90, **kw)


def _gf_line(ev):
    # the GF summary (spec.gf_events): visits and gaps (olive), or the first window without a visit (red)
    head = f"GF: {BAY_NAME} every <= {ev['gap_limit']:g} s in [{ev['window'][0]:g}, {ev['window'][1]:g}] s"
    if ev["gap"] is None:
        return head + f", visits {', '.join(f'{v:.1f}' for v in ev['visits'])} s, gaps {', '.join(f'{g:.1f}' for g in ev['gaps'])} s", 'olive'
    a, b = ev["last"], ev["back"]
    where = (f"last in {a:.1f} s, back {b:.1f} s" if b is not None else f"last in {a:.1f} s, no return") if a is not None else f"first in {b:.1f} s" if b is not None else f"never in {BAY_NAME}"
    return f"GF: no visit in [{ev['gap'][0]:.1f}, {ev['gap'][1]:.1f}] s ({where})", 'red'


def _outward(xy):
    # unit normal from the map centre to the nearest side (where a vehicle's label goes)
    d = np.asarray(xy) - TASK.MAP_SIZE / 2
    return np.array([np.sign(d[0]), 0.0]) if abs(d[0]) > abs(d[1]) else np.array([0.0, np.sign(d[1])])


def plot_static_trajectory(
    history_states,
    rl_ref_trajs,
    obstacles,
    subgoals,
    map_limit,
    save_path,
    goal_windows,
    stl_traj,
    stl_dt,
    goal_times=None,
    lane_window=None
):
    # map_limit, goal_times, lane_window: not used (all marks come from the STL samples)
    print(f"📊 Static trajectory mapping is being drawn: {save_path} ...")
    fig, ax = plt.subplots(figsize=(8.0, 8.0))
    ax.set_aspect('equal')
    ax.set_xlim(*VIEW)
    ax.set_ylim(*VIEW)
    _road(ax)

    # failures on the STL samples (as in spec.robustness, Eq. 29)
    p, labels, veh, sg, cfg = np.asarray(stl_traj)[:, :2], set(), np.asarray(obstacles), np.asarray(subgoals), _cfg()
    win = [(round(lo / stl_dt), round(hi / stl_dt)) for lo, hi in goal_windows]
    # F goals: both regions of the pair at the sample that attains the goal's value (the lens is where they overlap), the robot there
    # as a dot; not reached: dashed, the robot at that sample marked, the label red. Labels outside the map, next to the goal's side
    for i in spec.f_goals(cfg):
        m = spec.goal_margin(p, sg[i], stl_dt)
        k = spec.f_witness(m, *win[i])
        ok, name = m[k] > 0, TASK.GOAL_NAMES[i]
        for reg in spec.regions(sg[i]):
            cx, cy = spec.region_center(reg, k * stl_dt)
            ax.add_patch(patches.Circle((float(cx), float(cy)), reg[2], facecolor='purple', edgecolor='purple', alpha=0.18, linestyle='-' if ok else '--',
                                        linewidth=1.5, label=None if 'F' in labels else 'F regions at the best sample (lens: both)'))
            labels.add('F')
        ax.plot(p[k, 0], p[k, 1], 'o', color='purple', ms=5, zorder=12)
        if not ok:
            ax.add_patch(patches.Circle(p[k], ROBOT_RADIUS, fill=False, edgecolor='red', linestyle='--', linewidth=1.5, zorder=11,
                                        label=None if 'Fx' in labels else 'F goal not reached: closest approach'))
            labels.add('Fx')
        _f_label(ax, sg[i], f"{name} ({PAIR[i]}) {k * stl_dt:.1f} s" if ok else
                 f"{name} not reached in [{goal_windows[i][0]:g}, {goal_windows[i][1]:g}] s (closest {k * stl_dt:.1f} s)", 'purple' if ok else 'red')
    # GF: the region, the visits the term uses (olive dots), its summary above the map; red if a window has no visit, the robot at its
    # end (from where the failure is certain)
    G = TASK.GF
    bay = spec.regions(sg[G["visits"][0]])[0]
    ax.add_patch(patches.Circle(bay[:2], bay[2], facecolor='olive', edgecolor='olive', alpha=0.3, label=f'GF region {BAY_NAME}'))
    ax.text(bay[0] + bay[2] + 0.1, bay[1] + bay[2] + 0.1, BAY_NAME, ha='left', va='bottom', fontsize=9, color='olive', fontweight='bold', zorder=12)
    ev = spec.gf_events(p, sg, cfg, stl_dt)
    for v in ev["visits"]:
        k = round(v / stl_dt)
        ax.plot(p[k, 0], p[k, 1], 'o', color='olive', mec='k', ms=6, zorder=12, label=None if 'M' in labels else f'Visits of {BAY_NAME} used by GF')
        labels.add('M')
    text, color = _gf_line(ev)
    ax.text(0.5, 1.01, text, transform=ax.transAxes, ha='center', va='bottom', fontsize=10, color=color, fontweight='bold')
    if ev["gap"] is not None:
        _mark(ax, labels, p[min(round(ev["gap"][1] / stl_dt), len(p) - 1)], ROBOT_RADIUS, 'red', "", 'GF window without a visit (end)')
    # vehicles at t = 0 (as simulation_overtake_normal: red, named), their back-and-forth track dotted, the arrow their direction at
    # t = 0, the speed outside the ring; a collision: the vehicle dashed where it hit the robot (deepest point), the robot marked
    vm = spec.vehicle_margin(p, veh, cfg, stl_dt)
    xy0, dir0 = spec.vehicle_xy(veh[:TASK.N_VEH], [0.0])[0], spec.vehicle_dir(veh[:TASK.N_VEH], 0.0)
    for o in range(TASK.N_VEH):
        (cx, cy), d, n = xy0[o], dir0[o], _outward(xy0[o])
        a = veh[o, :2]
        ax.plot([a[0], a[0] + veh[o, 2] * veh[o, 4]], [a[1], a[1] + veh[o, 3] * veh[o, 4]], color='darkred', linestyle=':', linewidth=1.2, alpha=0.6, zorder=2,
                label=None if o else 'Vehicle track (back and forth)')
        ax.add_patch(patches.Circle((cx, cy), veh[o, 7], color='red', alpha=0.5, label=None if o else 'Vehicle at t = 0'))
        ax.text(cx, cy, f"O{o}", ha='center', va='center', fontsize=8, color='white', fontweight='bold')
        ax.annotate('', xy=(cx + d[0] * 1.4, cy + d[1] * 1.4), xytext=(cx + d[0] * 0.55, cy + d[1] * 0.55), arrowprops=dict(arrowstyle='->', color='darkred', lw=1.5))
        ax.text(cx + n[0] * 0.6, cy + n[1] * 0.6, f"{veh[o, 5]:g} m/s", ha='center' if n[0] == 0 else ('left' if n[0] > 0 else 'right'),
                va='center' if n[1] == 0 else ('bottom' if n[1] > 0 else 'top'), fontsize=7, color='darkred', fontweight='bold', zorder=12)
    for r in _runs(vm.min(1)):
        k = r[np.argmin(vm[r].min(1))]
        o = int(vm[k].argmin())
        ax.add_patch(patches.Circle(spec.vehicle_xy(veh[:TASK.N_VEH], [k * stl_dt])[0, o], veh[o, 7], fill=False, edgecolor='red', linestyle='--', linewidth=1.5, zorder=11))
        _mark(ax, labels, p[k], ROBOT_RADIUS, 'red', f"collision with O{o}, t = {k * stl_dt:.1f} s ({-vm[k, o]:.2f} m)", 'Collision (deepest point)')
    road = spec.road_margin(p, cfg, 0.5)
    for r in _runs(road):
        k = r[np.argmin(road[r])]
        _mark(ax, labels, p[k], ROBOT_RADIUS, 'darkorange', f"off road, t = {k * stl_dt:.1f} s ({-road[k]:.2f} m)", 'Off road')

    if rl_ref_trajs and len(rl_ref_trajs) > 0:
        ax.add_collection(LineCollection(rl_ref_trajs, colors='limegreen', linewidths=1.0, alpha=0.5))
        ax.plot([], [], color='limegreen', linewidth=1.5, label='RL Guidance')
    ax.plot(history_states[:, 0], history_states[:, 1], color='blue', linewidth=3.0, alpha=0.9, label='Actual Trajectory')
    ax.add_patch(patches.Circle(history_states[0, :2], ROBOT_RADIUS, facecolor='lime', edgecolor='k', zorder=10))
    ax.plot([], [], 'o', mfc='lime', mec='k', ms=10, label=f'Start (r={ROBOT_RADIUS})')
    ax.add_patch(patches.Circle(history_states[-1, :2], ROBOT_RADIUS, facecolor='red', edgecolor='k', zorder=10))
    ax.plot([], [], 'o', mfc='red', mec='k', ms=10, label='End')

    ax.set_title("Simulation Summary: F and GF", fontsize=14, pad=22)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.05), framealpha=0.9, ncol=3, fontsize=9)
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
    fig, ax = plt.subplots(figsize=(7.0, 7.6))
    ax.set_aspect('equal')
    veh, sg = np.asarray(obstacles), np.asarray(subgoals)

    def init_environment():
        ax.set_xlim(*VIEW)
        ax.set_ylim(*VIEW)
        return []
    _road(ax)

    obs_patches, obs_texts = [], []
    for i in range(TASK.N_VEH):
        obs_patches.append(ax.add_patch(patches.Circle((0, 0), veh[i, 7], color='darkred', alpha=0.6, zorder=5)))
        obs_texts.append(ax.text(0, 0, f"O{i}", color='white', ha='center', va='center', fontsize=8, fontweight='bold', zorder=6))
    # the eight moving regions (two per F goal, in its order), the static centre φ9
    f_rows = spec.f_goals(_cfg())
    regs = [r for i in f_rows for r in spec.regions(sg[i])]
    reg_patches = [ax.add_patch(patches.Circle((0, 0), r[2], facecolor='purple', edgecolor='purple', alpha=0.15, linewidth=1.5, zorder=4)) for r in regs]
    reg_texts = [ax.text(0, 0, f"φ{j + 1}", color='purple', ha='center', va='center', fontsize=7, fontweight='bold', zorder=4) for j in range(len(regs))]
    bay = spec.regions(sg[TASK.GF["visits"][0]])[0]
    ax.add_patch(patches.Circle(bay[:2], bay[2], facecolor='olive', edgecolor='olive', alpha=0.3, zorder=4))
    ax.text(bay[0] + bay[2] + 0.1, bay[1] + bay[2] + 0.1, BAY_NAME, ha='left', va='bottom', fontsize=8, color='olive', fontweight='bold', zorder=4)

    max_samples = 30
    mppi_lines = [ax.plot([], [], color='darkorange', linewidth=1.0, alpha=0.4)[0] for _ in range(max_samples)]
    ref_line, = ax.plot([], [], 'g--', linewidth=2.5, label='RL Guidance', alpha=0.9, zorder=8)
    traj_line, = ax.plot([], [], 'b-', linewidth=3.0, label='Actual Traj', alpha=0.8, zorder=9)
    robot_marker = ax.add_patch(patches.Circle((0, 0), ROBOT_RADIUS, color='blue', zorder=10))
    x0, x1, y0, y1 = TASK.BLOCKS[0]
    time_text = ax.text((x0 + x1) / 2, (y0 + y1) / 2, '', ha='center', va='center', fontsize=12, fontweight='bold', zorder=20,
                        bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', pad=2))    # in the bottom-left block

    total_frames = len(history_states)
    ts = (np.arange(total_frames) + 1) * dt    # history_states[k] is the state after step k + 1
    # status above the map, on the STL samples (spec.py, as the static plot; needs goal_windows [s]). First line, the F goals in turn:
    # the next one and its window (purple, its pair drawn stronger), "reached at" for DONE_SHOW s, or "not reached" (red, DONE_SHOW s
    # from the end of its window). Second line, GF from a: the first visit due, then the time since the last visit of φ9 against the
    # limit (olive), "GF done" once the last window is served (DONE_SHOW s), or "no GF visit in [x, y] s" (red, DONE_SHOW s from y)
    status_text = ax.text(0.0, 1.065, '', transform=ax.transAxes, ha='left', va='bottom', fontsize=11, fontweight='bold')
    gf_text = ax.text(0.0, 1.01, '', transform=ax.transAxes, ha='left', va='bottom', fontsize=11, fontweight='bold')
    status, gf_status = [('', 'black')] * total_frames, [('', 'black')] * total_frames
    active = np.full(total_frames, -1)    # F goal whose pair is drawn stronger
    if goal_windows is not None:
        stl_dt, win, cfg = dt * steps_per_rl, np.asarray(goal_windows), _cfg()
        p_stl = np.concatenate([history_states[:1, :2], history_states[steps_per_rl - 1::steps_per_rl, :2]])
        t0 = 0.0
        for i in spec.f_goals(cfg):
            lo, hi = win[i]
            m = spec.goal_margin(p_stl, sg[i], stl_dt)
            k_lo, k_hi = round(lo / stl_dt), round(hi / stl_dt)
            hit = np.flatnonzero(m[k_lo:k_hi + 1] > 0)
            t_hit = (k_lo + hit[0]) * stl_dt if len(hit) else None
            name, end = TASK.GOAL_NAMES[i], t_hit if t_hit is not None else hi
            for k in range(total_frames):
                if t0 - 1e-9 <= ts[k] < end - 1e-9:
                    status[k], active[k] = (f"next: {name} ({PAIR[i]}) in [{lo:g}, {hi:g}] s", 'purple'), i
                elif end - 1e-9 <= ts[k] < end + DONE_SHOW - 1e-9:
                    status[k] = (f"{name} reached at {t_hit:.1f} s", 'purple') if t_hit is not None else (f"{name} not reached in [{lo:g}, {hi:g}] s", 'red')
            t0 = end + DONE_SHOW
        G = TASK.GF
        ev = spec.gf_events(p_stl, sg, cfg, stl_dt)
        inside = np.flatnonzero(spec.goal_margin(p_stl, sg[G["visits"][0]], stl_dt) > 0)
        inside = inside[inside >= G["a"] + G["c"]] * stl_dt
        lim, a_s, due0, b_c = ev["gap_limit"], G["a"] * stl_dt, (G["a"] + G["d"]) * stl_dt, (G["b"] + G["c"]) * stl_dt
        fail = ev["gap"][1] if ev["gap"] is not None else np.inf
        done = next((v for v in inside if v >= b_c - 1e-9), None) if ev["gap"] is None else None
        for k in range(total_frames):
            if ts[k] < a_s - 1e-9 or ts[k] >= fail + DONE_SHOW - 1e-9:
                continue
            if ts[k] >= fail - 1e-9:
                gf_status[k] = (f"no GF visit in [{ev['gap'][0]:.1f}, {ev['gap'][1]:.1f}] s", 'red')
            elif done is not None and ts[k] >= done - 1e-9:
                if ts[k] < done + DONE_SHOW - 1e-9:
                    gf_status[k] = ("GF done", 'olive')
            else:
                past = inside[inside <= ts[k] + 1e-9]
                gf_status[k] = (f"GF: {ts[k] - past[-1]:.1f} s since {BAY_NAME} (limit {lim:g} s)", 'olive') if len(past) else (f"GF: first visit of {BAY_NAME} due by {due0:g} s", 'olive')

    def update(frame):
        t = ts[frame]
        artists = []
        vxy = spec.vehicle_xy(veh[:TASK.N_VEH], [t])[0]
        for i, (c, txt) in enumerate(zip(obs_patches, obs_texts)):
            c.center = (float(vxy[i, 0]), float(vxy[i, 1]))
            txt.set_position(c.center)
            artists += [c, txt]
        strong = set()
        if active[frame] >= 0:
            j = f_rows.index(active[frame])
            strong = {2 * j, 2 * j + 1}
        for j, (r, c, txt) in enumerate(zip(regs, reg_patches, reg_texts)):
            cx, cy = spec.region_center(r, t)
            c.center = (float(cx), float(cy))
            c.set_alpha(0.35 if j in strong else 0.12)
            txt.set_position(c.center)
            artists += [c, txt]
        traj_line.set_data(history_states[:frame + 1, 0], history_states[:frame + 1, 1])
        robot_marker.center = (history_states[frame, 0], history_states[frame, 1])
        artists += [traj_line, robot_marker]
        rl_idx = frame // steps_per_rl
        if rl_ref_trajs and rl_idx < len(rl_ref_trajs):
            ref_line.set_data(rl_ref_trajs[rl_idx][:, 0], rl_ref_trajs[rl_idx][:, 1])
            artists.append(ref_line)
        else:
            ref_line.set_data([], [])
        samples = mppi_sampled_trajs[frame] if mppi_sampled_trajs and frame < len(mppi_sampled_trajs) else None
        for i, line in enumerate(mppi_lines):
            if samples is not None and i < len(samples):
                line.set_data(samples[i, :, 0], samples[i, :, 1])
                artists.append(line)
            else:
                line.set_data([], [])
        time_text.set_text(f"Time: {t:.1f}s")
        # cleared explicitly when empty: saving the video redraws the whole figure
        status_text.set_text(status[frame][0])
        status_text.set_color(status[frame][1])
        gf_text.set_text(gf_status[frame][0])
        gf_text.set_color(gf_status[frame][1])
        return artists + [time_text, status_text, gf_text]

    ani = FuncAnimation(fig, update, frames=total_frames, init_func=init_environment, blit=True, interval=20)
    print("\n   -> Using FFmpeg encoding (fixed global view, equal scale)...")
    try:
        ani.save(save_path, writer=FFMpegWriter(fps=real_time_fps, codec='libx264', extra_args=['-crf', str(VIDEO_CRF), '-preset', 'medium', '-pix_fmt', 'yuv420p', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2']), dpi=VIDEO_DPI)
        print(f"\n✅ The animation is generated: {save_path}")
    except Exception as e:
        print(f"\n❌ Error: Failed to generate MP4. Cause: {e}")
    plt.close(fig)
