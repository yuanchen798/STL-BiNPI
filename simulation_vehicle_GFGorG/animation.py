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

# task constants as RLtrain/config.py (checked by mppi.py); spec.py takes them as cfg
TASK = SimpleNamespace(WORK=(("P_SE", 22.0, 2.0, 40, 60), ("P_C", 12.0, 12.0, 130, 150), ("P_NW", 2.0, 22.0, 210, 230)), R_WORK=0.75,
                       CHARGERS=(("C_S", 12.0, 3.0), ("C_E", 21.0, 12.0), ("C_N", 12.0, 21.0), ("C_W", 3.0, 12.0)), R_CHARGER=0.75,
                       CHARGE=dict(T=150, D=100, H=20), MAP_SIZE=24.0,
                       BLOCKS=((4.0, 10.0, 4.0, 10.0), (14.0, 20.0, 4.0, 10.0), (4.0, 10.0, 14.0, 20.0), (14.0, 20.0, 14.0, 20.0)), N_VEH=4)
VIEW = (-2.0, 26.0)    # both axes
ROBOT_RADIUS = 0.5
DONE_SHOW = 3.0
WORK_COLOR, CHARGE_COLOR = 'purple', 'darkgoldenrod'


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


def _label(ax, x, y, r, text, color, fontsize=9):
    # label of a disc: outside the map next to its side (bottom / top below / above it, left / right turned along it); the centre of
    # the cross: next to the disc
    S = TASK.MAP_SIZE
    kw = dict(fontsize=fontsize, color=color, fontweight='bold', zorder=12)
    if y < 0.25 * S:
        ax.text(x, -0.15, text, ha='center', va='top', **kw)
    elif y > 0.75 * S:
        ax.text(x, S + 0.15, text, ha='center', va='bottom', **kw)
    elif x > 0.75 * S:
        ax.text(S + 0.15, y, text, ha='left', va='center', rotation=-90, **kw)
    elif x < 0.25 * S:
        ax.text(-0.15, y, text, ha='right', va='center', rotation=90, **kw)
    else:
        ax.text(x + r + 0.1, y + r + 0.1, text, ha='left', va='bottom', **kw)


def _charge_line(ev):
    # the endurance summary (spec.charge_events): the charges and the gaps between them, or the first window without a start (red)
    if ev["gap"] is not None:
        done = ", ".join(f"{c} {a:.1f}-{b:.1f} s" for c, a, b in ev["sessions"])
        return f"Charge: {ev['reason']}" + (f" (charges: {done})" if done else ""), 'red'
    head = f"Charge: {ev['stay']:g} s at a charger, first by {ev['first_by']:g} s, then every <= {ev['gap_limit']:g} s until one from {ev['last_from']:g} s"
    gaps = f", gaps {', '.join(f'{g:.1f}' for g in ev['gaps'])} s" if ev["gaps"] else ""
    return head + f"\n{', '.join(f'{c} {a:.1f}-{b:.1f} s' for c, a, b in ev['sessions'])}" + gaps, CHARGE_COLOR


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
    # subgoals, goal_windows, map_limit, goal_times, lane_window: not used (the discs and windows come from TASK, all marks from the
    # STL samples)
    print(f"📊 Static trajectory mapping is being drawn: {save_path} ...")
    fig, ax = plt.subplots(figsize=(8.0, 8.0))
    ax.set_aspect('equal')
    ax.set_xlim(*VIEW)
    ax.set_ylim(*VIEW)
    _road(ax)

    # failures on the STL samples (as in spec.robustness)
    p, labels, veh = np.asarray(stl_traj)[:, :2], set(), np.asarray(obstacles)
    # work points: the disc, solid if the robot stays in it for the whole window (the robot at the window's start as a dot), dashed
    # if not (the robot at the worst sample marked, the label red). Labels outside the map, next to the side (P_C next to the disc)
    work = spec.work_events(p, TASK, stl_dt)
    for name, x, y, lo, hi in TASK.WORK:
        w, ok = work[name], work[name]["value"] > 0
        ax.add_patch(patches.Circle((x, y), TASK.R_WORK, facecolor=WORK_COLOR, edgecolor=WORK_COLOR, alpha=0.25, linestyle='-' if ok else '--', linewidth=1.5,
                                    label=None if 'W' in labels else 'Work point (G over its window)'))
        labels.add('W')
        if ok:
            ax.plot(p[lo, 0], p[lo, 1], 'o', color=WORK_COLOR, ms=5, zorder=12)
            _label(ax, x, y, TASK.R_WORK, f"{name} [{lo * stl_dt:g}, {hi * stl_dt:g}] s", WORK_COLOR)
        else:
            k = round(w["worst"] / stl_dt)
            ax.add_patch(patches.Circle(p[k], ROBOT_RADIUS, fill=False, edgecolor='red', linestyle='--', linewidth=1.5, zorder=11,
                                        label=None if 'Wx' in labels else 'Work not held: worst sample'))
            labels.add('Wx')
            _label(ax, x, y, TASK.R_WORK, f"{name} not held in [{lo * stl_dt:g}, {hi * stl_dt:g}] s ({w['value']:+.2f} m at {w['worst']:.1f} s)", 'red')
    # chargers: the disc, labelled with the charges made there; the robot at the start of every charge (dot), the summary above the
    # map; red if a window has no start, the robot at the end of that window
    ev = spec.charge_events(p, TASK, stl_dt)
    for name, x, y in TASK.CHARGERS:
        mine = [(a, b) for c, a, b in ev["sessions"] if c == name]
        ax.add_patch(patches.Circle((x, y), TASK.R_CHARGER, facecolor='gold', edgecolor=CHARGE_COLOR, alpha=0.6 if mine else 0.3, linewidth=1.5,
                                    label=None if 'C' in labels else 'Charger'))
        labels.add('C')
        _label(ax, x, y, TASK.R_CHARGER, name + (": " + ", ".join(f"{a:.1f}-{b:.1f} s" for a, b in mine) if mine else ""), CHARGE_COLOR)
    for _, a, _ in ev["sessions"]:
        k = round(a / stl_dt)
        ax.plot(p[k, 0], p[k, 1], 'o', color='gold', mec='k', ms=6, zorder=12, label=None if 'S' in labels else 'Start of a charge')
        labels.add('S')
    text, color = _charge_line(ev)
    ax.text(0.5, 1.01, text, transform=ax.transAxes, ha='center', va='bottom', fontsize=10, color=color, fontweight='bold')
    if ev["gap"] is not None:
        _mark(ax, labels, p[min(round(ev["gap"][1] / stl_dt), len(p) - 1)], ROBOT_RADIUS, 'red', "", 'Charge window without a start (end)')
    # vehicles at t = 0 (as simulation_overtake_normal: red, named), their back-and-forth track dotted, the arrow their direction at
    # t = 0, the speed outside the ring; a collision: the vehicle dashed where it hit the robot (deepest point), the robot marked
    vm = spec.vehicle_margin(p, veh, TASK, stl_dt)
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
    road = spec.road_margin(p, TASK, 0.5)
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

    ax.set_title("Simulation Summary: G F G(or) and G", fontsize=14, pad=40)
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


def _status(ts, p_stl, stl_dt):
    """the two status lines of the video per frame (text, colour) on the STL samples (spec.py, as the static plot), and the work point
    and charger drawn stronger. First line, the work points in turn: the next one and its window, "in P_x until" during the window,
    "held" for DONE_SHOW s, or "outside P_x at" (red, until DONE_SHOW s after the window). Second line, the charges: the time left
    until the next one must start, "charging at C_x" while inside a charge, "charges done" once one has started at >= T, or "no
    charge started in [x, y] s" (red, DONE_SHOW s from y)"""
    n = len(ts)
    work, charge = [('', 'black')] * n, [('', 'black')] * n
    w_on, c_on = np.full(n, -1), np.full(n, -1)
    t0 = 0.0
    for i, (name, _, _, lo, hi) in enumerate(TASK.WORK):
        m = spec.work_margin(p_stl, TASK, i)
        bad = np.flatnonzero(m[lo:hi + 1] <= 0)
        t_lo, t_hi = lo * stl_dt, hi * stl_dt
        t_bad = (lo + bad[0]) * stl_dt if len(bad) else None
        for k in range(n):
            t = ts[k]
            if t < t0 - 1e-9:
                continue
            if t < t_lo - 1e-9:
                work[k], w_on[k] = (f"next: {name} in [{t_lo:g}, {t_hi:g}] s", WORK_COLOR), i
            elif t_bad is not None and t >= t_bad - 1e-9:
                if t < t_hi + DONE_SHOW - 1e-9:
                    work[k], w_on[k] = (f"outside {name} at {t_bad:.1f} s (window [{t_lo:g}, {t_hi:g}] s)", 'red'), i
            elif t <= t_hi + 1e-9:
                work[k], w_on[k] = (f"in {name} until {t_hi:g} s", WORK_COLOR), i
            elif t < t_hi + DONE_SHOW - 1e-9:
                work[k] = (f"{name} held [{t_lo:g}, {t_hi:g}] s", WORK_COLOR)
        t0 = t_hi + DONE_SHOW
    C = TASK.CHARGE
    mc = spec.charger_margins(p_stl, TASK)
    runs = spec.charge_runs(mc.max(1), C["H"])
    ev = spec.charge_events(p_stl, TASK, stl_dt)
    fail = ev["gap"][1] if ev["gap"] is not None else np.inf
    names = [c[0] for c in TASK.CHARGERS]
    for k in range(n):
        t = ts[k]
        if t >= fail - 1e-9:
            if t < fail + DONE_SHOW - 1e-9:
                charge[k] = (f"no charge started in [{ev['gap'][0]:.1f}, {ev['gap'][1]:.1f}] s", 'red')
            continue
        cur = [(a, b) for a, b in runs if a * stl_dt - 1e-9 <= t <= (b + C["H"]) * stl_dt + 1e-9]
        if cur:
            a, b = cur[0]
            j = int(np.argmax(mc[a]))
            charge[k], c_on[k] = (f"charging at {names[j]} since {a * stl_dt:.1f} s ({max(t - a * stl_dt, 0.0):.1f} s, needs {C['H'] * stl_dt:g} s)", CHARGE_COLOR), j
            continue
        prev = [(a, b) for a, b in runs if (b + C["H"]) * stl_dt < t]
        if prev and prev[-1][1] >= C["T"]:
            if t < (prev[-1][1] + C["H"]) * stl_dt + DONE_SHOW - 1e-9:
                charge[k] = (f"charges done (one started at >= {C['T'] * stl_dt:g} s)", CHARGE_COLOR)
            continue
        due = ((prev[-1][1] + C["D"] + 1) if prev else C["D"]) * stl_dt
        charge[k] = (f"next charge must start by {due:.1f} s ({max(due - t, 0.0):.1f} s left)", CHARGE_COLOR)
    return work, charge, w_on, c_on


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
    # subgoals, goal_windows, map_limit: not used (TASK)
    print(f"🎬 Initializing animation generation: {save_path}")
    real_time_fps = int(1.0 / dt)
    fig, ax = plt.subplots(figsize=(7.0, 7.6))
    ax.set_aspect('equal')
    veh = np.asarray(obstacles)

    def init_environment():
        ax.set_xlim(*VIEW)
        ax.set_ylim(*VIEW)
        return []
    _road(ax)

    obs_patches, obs_texts = [], []
    for i in range(TASK.N_VEH):
        obs_patches.append(ax.add_patch(patches.Circle((0, 0), veh[i, 7], color='darkred', alpha=0.6, zorder=5)))
        obs_texts.append(ax.text(0, 0, f"O{i}", color='white', ha='center', va='center', fontsize=8, fontweight='bold', zorder=6))
    # the static discs: work points and chargers, the current ones drawn stronger
    work_patches = [ax.add_patch(patches.Circle((x, y), TASK.R_WORK, facecolor=WORK_COLOR, edgecolor=WORK_COLOR, alpha=0.15, linewidth=1.5, zorder=4))
                    for _, x, y, _, _ in TASK.WORK]
    charger_patches = [ax.add_patch(patches.Circle((x, y), TASK.R_CHARGER, facecolor='gold', edgecolor=CHARGE_COLOR, alpha=0.3, linewidth=1.5, zorder=4))
                       for _, x, y in TASK.CHARGERS]
    for name, x, y, _, _ in TASK.WORK:
        ax.text(x, y, name, color=WORK_COLOR, ha='center', va='center', fontsize=7, fontweight='bold', zorder=4)
    for name, x, y in TASK.CHARGERS:
        ax.text(x, y, name, color=CHARGE_COLOR, ha='center', va='center', fontsize=7, fontweight='bold', zorder=4)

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
    status_text = ax.text(0.0, 1.065, '', transform=ax.transAxes, ha='left', va='bottom', fontsize=11, fontweight='bold')
    charge_text = ax.text(0.0, 1.01, '', transform=ax.transAxes, ha='left', va='bottom', fontsize=11, fontweight='bold')
    stl_dt = dt * steps_per_rl
    p_stl = np.concatenate([history_states[:1, :2], history_states[steps_per_rl - 1::steps_per_rl, :2]])
    status, c_status, w_on, c_on = _status(ts, p_stl, stl_dt)

    def update(frame):
        t = ts[frame]
        artists = []
        vxy = spec.vehicle_xy(veh[:TASK.N_VEH], [t])[0]
        for i, (c, txt) in enumerate(zip(obs_patches, obs_texts)):
            c.center = (float(vxy[i, 0]), float(vxy[i, 1]))
            txt.set_position(c.center)
            artists += [c, txt]
        for i, c in enumerate(work_patches):
            c.set_alpha(0.4 if i == w_on[frame] else 0.15)
            artists.append(c)
        for i, c in enumerate(charger_patches):
            c.set_alpha(0.8 if i == c_on[frame] else 0.3)
            artists.append(c)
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
        charge_text.set_text(c_status[frame][0])
        charge_text.set_color(c_status[frame][1])
        return artists + [time_text, status_text, charge_text]

    ani = FuncAnimation(fig, update, frames=total_frames, init_func=init_environment, blit=True, interval=20)
    print("\n   -> Using FFmpeg encoding (fixed global view, equal scale)...")
    try:
        ani.save(save_path, writer=FFMpegWriter(fps=real_time_fps, codec='libx264', extra_args=['-crf', str(VIDEO_CRF), '-preset', 'medium', '-pix_fmt', 'yuv420p', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2']), dpi=VIDEO_DPI)
        print(f"\n✅ The animation is generated: {save_path}")
    except Exception as e:
        print(f"\n❌ Error: Failed to generate MP4. Cause: {e}")
    plt.close(fig)
