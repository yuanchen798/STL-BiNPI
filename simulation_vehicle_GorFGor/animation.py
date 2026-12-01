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
_C = ("C_S", "C_E", "C_N", "C_W")
TASK = SimpleNamespace(REGIONS=(("P_SW", 2.0, 2.0), ("P_SE", 22.0, 2.0), ("P_NE", 22.0, 22.0), ("P_NW", 2.0, 22.0), ("P_C", 12.0, 12.0),
                                ("C_S", 12.0, 3.0), ("C_E", 21.0, 12.0), ("C_N", 12.0, 21.0), ("C_W", 3.0, 12.0)), R_REGION=0.75,
                       TASKS=(("W1", "G", ("P_SE", "P_NW"), 40, 60), ("C1", "FG", _C, 70, 100), ("W2", "G", ("P_C", "P_SW"), 130, 150),
                              ("C2", "FG", _C, 160, 190), ("W3", "G", ("P_NW", "P_NE"), 210, 230)), HOLD=20, MAP_SIZE=24.0,
                       BLOCKS=((4.0, 10.0, 4.0, 10.0), (14.0, 20.0, 4.0, 10.0), (4.0, 10.0, 14.0, 20.0), (14.0, 20.0, 14.0, 20.0)), N_VEH=4)
VIEW = (-2.0, 26.0)    # both axes
ROBOT_RADIUS = 0.5
DONE_SHOW = 3.0
WORK_COLOR, CHARGE_COLOR = 'purple', 'darkgoldenrod'


def _color(name):
    return CHARGE_COLOR if name.startswith("C_") else WORK_COLOR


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
    # label of a region: outside the map next to its side (corners: below / above the map; the side chargers: below / above, or
    # turned along the left / right side); the centre of the cross: next to the disc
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


def _term_text(task, ev, stl_dt):
    # one term on its region's label: "W1 8-12 s" / "C1 15.8-20.6 s", or the failure
    name, kind, regs, lo, hi = task
    if ev["value"] > 0:
        span = f"{lo * stl_dt:g}-{hi * stl_dt:g} s" if kind == "G" else f"{ev['inside'][0]:.1f}-{ev['inside'][1]:.1f} s"
        return f"{name} {span}", True
    return f"{name} not done ({ev['value']:+.2f} m)", False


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
    # subgoals, goal_windows, map_limit, goal_times, lane_window: not used (the regions and terms come from TASK, all marks from the
    # STL samples)
    print(f"📊 Static trajectory mapping is being drawn: {save_path} ...")
    fig, ax = plt.subplots(figsize=(8.0, 8.0))
    ax.set_aspect('equal')
    ax.set_xlim(*VIEW)
    ax.set_ylim(*VIEW)
    _road(ax)

    # failures on the STL samples (as in spec.robustness)
    p, labels, veh = np.asarray(stl_traj)[:, :2], set(), np.asarray(obstacles)
    # regions: work points purple, chargers yellow; the ones a term used drawn stronger and labelled with the terms done there (red
    # if failed). A term marks the robot at its start (G: the window's start; FG: the first sample inside the charger) with a dot; a
    # failed term marks it dashed red at its worst sample (G) or at the end of its start window (FG)
    ev = spec.term_events(p, TASK, stl_dt)
    used = {}
    for task in TASK.TASKS:
        used.setdefault(ev[task[0]]["region"], []).append(task)
    for name, x, y in TASK.REGIONS:
        tasks = used.get(name, [])
        charger = name.startswith("C_")
        ax.add_patch(patches.Circle((x, y), TASK.R_REGION, facecolor='gold' if charger else WORK_COLOR, edgecolor=_color(name), linewidth=1.5,
                                    alpha=(0.65 if charger else 0.35) if tasks else 0.15, label=None if ('C' if charger else 'W') in labels else
                                    ('Charger' if charger else 'Work point')))
        labels.add('C' if charger else 'W')
        texts = [_term_text(t, ev[t[0]], stl_dt) for t in tasks]
        color = _color(name) if all(ok for _, ok in texts) else 'red'
        _label(ax, x, y, TASK.R_REGION, name + (": " + "\n".join(t for t, _ in texts) if texts else ""), color)    # one line per term
    for name, kind, regs, lo, hi in TASK.TASKS:
        e = ev[name]
        if e["value"] > 0:
            k = lo if kind == "G" else round(e["inside"][0] / stl_dt)
            ax.plot(p[k, 0], p[k, 1], 'o', color='gold' if kind == "FG" else WORK_COLOR, mec='k', ms=6, zorder=12,
                    label=None if 'S' in labels else 'Robot at the start of a term')
            labels.add('S')
        else:
            k = round(e["worst"] / stl_dt) if kind == "G" else min(hi, len(p) - 1)
            ax.add_patch(patches.Circle(p[k], ROBOT_RADIUS, fill=False, edgecolor='red', linestyle='--', linewidth=1.5, zorder=11,
                                        label=None if 'X' in labels else 'Term not done: worst sample / end of its window'))
            labels.add('X')
    route = " -> ".join(f"{t[0]} {ev[t[0]]['region']}" for t in TASK.TASKS)
    bad = [t[0] for t in TASK.TASKS if ev[t[0]]["value"] <= 0]
    ax.text(0.5, 1.01, f"Route: {route}" + (f"\nnot done: {', '.join(bad)}" if bad else ""), transform=ax.transAxes, ha='center', va='bottom',
            fontsize=10, color='red' if bad else 'black', fontweight='bold')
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

    ax.set_title("Simulation Summary: G(or) and F G(or)", fontsize=14, pad=40)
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
    """the status line of the video per frame (text, colour) on the STL samples (spec.py, as the static plot), the term whose regions
    are drawn stronger and the region in use. The terms in turn: before its window "next: <term> <window> (<regions>)"; a G term in
    its window "in <region> until <end>" or "outside <regions> at <t>" (red); an FG term "charge starts in [a, b] s" until the robot is
    inside the charger, then "charging at <charger> since <t>"; afterwards "<term> done at <region>" for DONE_SHOW s, or "<term> not
    done" (red, DONE_SHOW s from the end of its window)"""
    n = len(ts)
    status, on, inreg = [('', 'black')] * n, np.full(n, -1), np.full(n, -1)
    ev = spec.term_events(p_stl, TASK, stl_dt)
    mr = spec.region_margins(p_stl, TASK)
    names = [r[0] for r in TASK.REGIONS]
    t0 = 0.0
    for i, (name, kind, regs, lo, hi) in enumerate(TASK.TASKS):
        e, j = ev[name], names.index(ev[name]["region"])
        a, b = lo * stl_dt, hi * stl_dt
        ok = e["value"] > 0
        if kind == "G":
            bad = np.flatnonzero(mr[lo:hi + 1][:, spec.set_index(TASK, regs)].max(1) <= 0)
            t_bad = (lo + bad[0]) * stl_dt if len(bad) else None
            end = b if t_bad is None else t_bad
        else:
            start = e["inside"][0] if ok else None
            end = e["inside"][1] if ok else b
        for k in range(n):
            t = ts[k]
            if t < t0 - 1e-9:
                continue
            if kind == "G":
                if t < a - 1e-9:
                    status[k], on[k] = (f"next: {name} [{a:g}, {b:g}] s ({' / '.join(regs)})", _color(regs[0])), i
                elif t_bad is not None and t >= t_bad - 1e-9:
                    if t < b + DONE_SHOW - 1e-9:
                        status[k], on[k] = (f"outside {' / '.join(regs)} at {t_bad:.1f} s ({name} [{a:g}, {b:g}] s)", 'red'), i
                elif t <= b + 1e-9:
                    status[k], on[k], inreg[k] = (f"{name}: in {e['region']} until {b:g} s", WORK_COLOR), i, j
                elif t < b + DONE_SHOW - 1e-9:
                    status[k] = (f"{name} done at {e['region']}", WORK_COLOR)
            else:
                if start is None:
                    if t < b + DONE_SHOW - 1e-9:
                        status[k], on[k] = ((f"{name}: charge starts in [{a:g}, {b:g}] s" if t < b - 1e-9 else f"{name} not done"), CHARGE_COLOR if t < b - 1e-9 else 'red'), i
                elif t < start - 1e-9:
                    status[k], on[k] = (f"{name}: charge starts in [{a:g}, {b:g}] s ({' / '.join(regs)})", CHARGE_COLOR), i
                elif t <= end + 1e-9:
                    status[k], on[k], inreg[k] = (f"{name}: charging at {e['region']} since {start:.1f} s ({max(t - start, 0.0):.1f} s)", CHARGE_COLOR), i, j
                elif t < end + DONE_SHOW - 1e-9:
                    status[k] = (f"{name} done at {e['region']}", CHARGE_COLOR)
        t0 = (b if kind == "G" else (end if ok else b)) + DONE_SHOW
    return status, on, inreg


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
    # the regions: those of the current term drawn stronger, the one in use strongest
    reg_patches = [ax.add_patch(patches.Circle((x, y), TASK.R_REGION, facecolor='gold' if n.startswith("C_") else WORK_COLOR, edgecolor=_color(n),
                                               alpha=0.15, linewidth=1.5, zorder=4)) for n, x, y in TASK.REGIONS]
    for n, x, y in TASK.REGIONS:
        ax.text(x, y, n, color=_color(n), ha='center', va='center', fontsize=7, fontweight='bold', zorder=4)
    sets = [spec.set_index(TASK, t[2]) for t in TASK.TASKS]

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
    status_text = ax.text(0.0, 1.03, '', transform=ax.transAxes, ha='left', va='bottom', fontsize=11, fontweight='bold')
    stl_dt = dt * steps_per_rl
    p_stl = np.concatenate([history_states[:1, :2], history_states[steps_per_rl - 1::steps_per_rl, :2]])
    status, on, inreg = _status(ts, p_stl, stl_dt)

    def update(frame):
        t = ts[frame]
        artists = []
        vxy = spec.vehicle_xy(veh[:TASK.N_VEH], [t])[0]
        for i, (c, txt) in enumerate(zip(obs_patches, obs_texts)):
            c.center = (float(vxy[i, 0]), float(vxy[i, 1]))
            txt.set_position(c.center)
            artists += [c, txt]
        for i, c in enumerate(reg_patches):
            c.set_alpha(0.8 if i == inreg[frame] else 0.4 if on[frame] >= 0 and i in sets[on[frame]] else 0.15)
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
        return artists + [time_text, status_text]

    ani = FuncAnimation(fig, update, frames=total_frames, init_func=init_environment, blit=True, interval=20)
    print("\n   -> Using FFmpeg encoding (fixed global view, equal scale)...")
    try:
        ani.save(save_path, writer=FFMpegWriter(fps=real_time_fps, codec='libx264', extra_args=['-crf', str(VIDEO_CRF), '-preset', 'medium', '-pix_fmt', 'yuv420p', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2']), dpi=VIDEO_DPI)
        print(f"\n✅ The animation is generated: {save_path}")
    except Exception as e:
        print(f"\n❌ Error: Failed to generate MP4. Cause: {e}")
    plt.close(fig)
