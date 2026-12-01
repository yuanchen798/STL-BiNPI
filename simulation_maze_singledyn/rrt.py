"""Deploy the STL-RT-RRT* baseline on the MPPI plant model (0.02 s): the same initial state per seed as the other methods.
As in the paper: Algorithm 1 at 10 Hz with a 100 ms budget, at most 2000 nodes, the cost J = J_d + J_phi, X_free checked at growth and
rewiring, warm start.
Not in the paper, needed for these tasks: the time along the tree and the moving obstacles checked at the arrival time (RRT/core.py); the
safety margins of the low-level CBF (RRT/task.py); one goal at a time, the next once the robot has reached it, holding at it until its window
opens; the feedback law of the paper's Fig. 3b adapted to a unicycle.
The same file in every configuration; RRT/task.py holds the configuration's own setup."""
import argparse
import math
import os
import random
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp
import numpy as np
import matplotlib

import animation
from RRT import task
from RRT.core import STLRTRRT

matplotlib.use("Agg")
WARM_NODES, MAX_NODES, PLAN_DT = 1500, 2000, 0.1


def track(state, wp, v_nom, stop):
    """Fig. 3b of the paper on a unicycle: turn towards the waypoint at v = k cos(gamma). Without its lateral velocity, the speed is also
    limited so that the turning circle reaches the waypoint, otherwise the robot would orbit it."""
    x, y, th, v = state
    w_max = task.mppi_cfg.MAX_OMEGA
    if stop:
        v_des, omega = 0.0, 0.0
    else:
        dx, dy = wp[0] - x, wp[1] - y
        phi = math.atan2(dy, dx) - th
        gamma = math.atan2(math.sin(phi), math.cos(phi))
        omega = max(-w_max, min(w_max, 5.0 * gamma))
        v_des = min(v_nom * max(math.cos(gamma), 0.0), w_max * math.hypot(dx, dy) / (2.0 * max(abs(math.sin(gamma)), 1e-6)))
    return omega, max(-task.mppi_cfg.MAX_ACCEL, min(task.mppi_cfg.MAX_ACCEL, (v_des - v) / task.mppi_cfg.dt))


def plan_clearance(planner, gx, gy):
    """the smallest STL safety margin along the planned path (the tree root to the goal), with the moving obstacles where they will be"""
    nodes = [(n.x, n.y, n.t) for n in planner.path]
    if planner.reached_end:
        nodes.append((gx, gy, nodes[-1][2] + math.hypot(gx - nodes[-1][0], gy - nodes[-1][1]) / planner.v))
    m = float("inf")
    for a, b in zip(nodes, nodes[1:] or nodes):
        for s in range(9):
            x, y, ts = (a[i] + (b[i] - a[i]) * s / 8 for i in range(3))
            m = min(m, task.static_margin(x, y))
            m = min([m] + [math.hypot(x - ox, y - oy) - r - task.ROBOT_RADIUS for ox, oy, r in task.dynamic_obstacles(ts)])
    return m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--video", action="store_true", help="save an MP4 of the rollout")
    args = parser.parse_args()
    out = os.path.join(task.DIR, "results")
    os.makedirs(out, exist_ok=True)

    rng = jax.random.PRNGKey(args.seed)
    rng, k_init, _ = jax.random.split(rng, 3)
    k_x, k_y, k_theta = jax.random.split(k_init, 3)
    (xl, xh), (yl, yh), (tl, th), v0 = task.INIT_RANGES
    state = np.array([float(jax.random.uniform(k_x, minval=xl, maxval=xh)), float(jax.random.uniform(k_y, minval=yl, maxval=yh)),
                      float(jax.random.uniform(k_theta, minval=tl, maxval=th)), v0])
    print(f"Initial state: {state}")
    random.seed(args.seed)

    cfg, goals, windows, p = task.mppi_cfg, task.GOALS, task.WINDOWS, task.PARAMS
    dt, ratio, total = cfg.dt, cfg.ratio_sim_mppi, int(cfg.T / cfg.dt)
    spr, every = int(round(task.C.DT / dt)), int(round(PLAN_DT / dt))
    planner = STLRTRRT(state[:2].tolist(), task.build_spec(), task.clearance, task.sample, task.dynamic_obstacles, robot_radius=task.ROBOT_RADIUS + task.DYN_MARGIN, max_nodes=MAX_NODES, budget=PLAN_DT, step=PLAN_DT, **p)
    wall = time.perf_counter()
    planner.warm_start([task.goal_at(i, windows[i][1]) for i in range(len(goals))], WARM_NODES)
    print(f"Warm start: {len(planner.nodes)} nodes in {time.perf_counter() - wall:.2f} s; params {p}, max nodes {MAX_NODES}")
    step_fn = lambda s, u: task._simulation_step(jnp.asarray(s), jnp.asarray(u), ratio, dt / ratio)
    step_fn(state, np.zeros(2)).block_until_ready()

    q, wp, done = 0, (state[0], state[1]), False
    traj, lat, up, plan_h = [state.copy()], [], [], []
    wall = time.perf_counter()
    for k in range(total):
        t = k * dt
        i = min(q, len(goals) - 1)
        gx, gy = task.goal_at(i, t)
        if k % every == 0:
            l0 = time.perf_counter()
            wp = planner.iterate(state[0], state[1], t, gx, gy)
            lat.append(time.perf_counter() - l0)
            up.append(planner.t_update)
            if wp is not None:
                plan_h.append(plan_clearance(planner, gx, gy))
        hold = (done and task.STOP_AT_END) or wp is None or (t < windows[i][0] and math.hypot(state[0] - gx, state[1] - gy) <= planner.close)
        u = track(state, wp, p["v_nom"], hold)
        state = np.asarray(step_fn(state, u), dtype=float)
        traj.append(state.copy())
        tn = (k + 1) * dt
        if not done and tn >= windows[q][0] and math.hypot(state[0] - task.goal_at(q, tn)[0], state[1] - task.goal_at(q, tn)[1]) <= planner.close:
            print(f"🔁 [Switch] Goal {q} -> {q + 1} at T={tn:.2f}s")
            q += 1
            done = q == len(goals)
            planner.reroot_to_robot(state[0], state[1])
        if k % 500 == 0:
            print(f"Step {k:04d} | Goal {q} | nodes {len(planner.nodes)} | latency {1000 * np.mean(lat[-50:]):.1f} ms | pos ({state[0]:.2f}, {state[1]:.2f})")
    total_wall_time = time.perf_counter() - wall

    traj, ks = np.array(traj), np.arange(total + 1)
    stl_traj = traj[:total:spr]
    rho = task.robustness(stl_traj)
    dist = task.goal_dist(traj[:, :2], ks)
    goal_times = []
    for j, g in enumerate(goals):
        lo, hi = task.C.CUSTOM_TIME_WINDOWS[int(g[3])]
        hit = (dist[:, j] <= g[2]) & (ks >= lo * spr) & (ks <= hi * spr)
        goal_times.append(round(float(ks[hit][0] * dt), 2) if hit.any() else None)
    exec_h = np.array([task.safety(x, y, k * dt) for k, (x, y) in enumerate(traj[:, :2])])
    worst, avg = int(np.argmin(exec_h)), float(np.mean(lat))
    print(f"\n{'='*40}")
    print(f"Total Wall Time                   : {total_wall_time:.4f} s")
    print(f"STL Robustness                    : {rho:.4f}")
    print(f"Success                           : {rho > 0}")
    print(f"Goal-Reaching Time [s]            : {goal_times}")
    print(f"Average Latency (Per Iteration)   : {avg * 1000:.2f} ms")
    print(f"Average Frame Rate (FPS)          : {1.0 / avg:.2f} Hz")
    print(f"Cost Update (Per Iteration)       : {1000 * np.mean(up):.2f} ms")
    print(f"Iterations Over the Budget        : {int(np.sum(np.array(lat) > PLAN_DT))}")
    print(f"Rewiring Checks (Per Iteration)   : {planner.n_rewire / len(lat):.0f}")
    print(f"Min Margin, Planned Path          : {min(plan_h):.4f} ({sum(h <= 0 for h in plan_h)} iterations <= 0, {len(lat) - len(plan_h)} without a plan)")
    print(f"Min Margin, Executed Trajectory   : {exec_h.min():.4f} at T={worst * dt:.2f}s")
    print(f"{'='*40}\n")

    goal_windows = np.array(task.C.CUSTOM_TIME_WINDOWS)[goals[:, 3].astype(int)] * task.C.DT
    plot_name = "rrt_" + task.PLOT_NAME
    plot_kwargs = task.plot_extras(goal_times)
    animation.plot_static_trajectory(history_states=traj[1:], rl_ref_trajs=[], obstacles=task.OBSTACLES, subgoals=goals, map_limit=task.C.X_LIMIT, save_path=os.path.join(out, plot_name),
                                     stl_traj=stl_traj, stl_dt=task.C.DT, goal_windows=goal_windows, **plot_kwargs)
    if args.video:
        animation.generate_mppi_animation(history_states=traj[1:], rl_ref_trajs=[], mppi_sampled_trajs=[], obstacles=task.OBSTACLES, subgoals=goals, map_limit=task.C.X_LIMIT, steps_per_rl=spr, dt=dt, save_path=os.path.join(out, "rrt.mp4"))


if __name__ == "__main__":
    main()
