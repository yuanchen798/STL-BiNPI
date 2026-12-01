import sys
import os
import time
import argparse
import jax
import jax.numpy as jnp
import numpy as np
import matplotlib

import animation

matplotlib.use('Agg')

current_dir = os.path.dirname(os.path.abspath(__file__))

rltrain_path = os.path.join(current_dir, "RLtrain")
sys.path.insert(0, rltrain_path)
from config import TGPOConfig
from train import TGPOTrainer
from envs.logic import sd_box, compute_single_dyn_pos, DYN_OBS_PARAMS
sys.path.remove(rltrain_path)
del sys.modules['config']

sys.path.insert(0, os.path.join(current_dir, "MPPI"))
import config as mppi_cfg
from log_mppi import make_controller, LAMBDA, NU, INFLATE
from simulation import _simulation_step

DT_RL = TGPOConfig.DT
DT_MPPI = mppi_cfg.dt
STEPS_PER_RL = int(DT_RL / DT_MPPI)


def run_log_mppi(seed, video):
    save_dir = os.path.join(current_dir, "results")
    os.makedirs(save_dir, exist_ok=True)
    TOTAL_STEPS = int(mppi_cfg.T / DT_MPPI)
    trainer = TGPOTrainer(scenario_name="local_minima_trap")
    scenario = trainer.scenario

    rng = jax.random.PRNGKey(seed)
    rng, k_init, _ = jax.random.split(rng, 3)
    k_x, k_y, k_theta = jax.random.split(k_init, 3)
    start_x = jax.random.uniform(k_x, minval=9.0, maxval=11.5)
    start_y = jax.random.uniform(k_y, minval=0.5, maxval=1.5)
    start_theta = jax.random.uniform(k_theta, minval=-np.pi, maxval=np.pi)
    curr_phys = init_phys = jnp.array([start_x, start_y, start_theta, 0.0])
    print(f"Initial state: {np.array(init_phys)}")

    U = jnp.zeros((mppi_cfg.N, 2))
    goals, p = np.array(scenario.subgoals), 0
    win = np.array(TGPOConfig.CUSTOM_TIME_WINDOWS)[goals[:, 3].astype(int)] * STEPS_PER_RL
    log_pos, latencies, video_xy = [], [], []
    boxes = jnp.asarray(scenario.obstacles)

    def crash_fn(x, t, m=0.0):
        d_static = jnp.min(jax.vmap(sd_box, in_axes=(None, 0, 0))(x[:2], boxes[:, :2], boxes[:, 2:]))
        d_dyn = jnp.min(jnp.linalg.norm(x[:2] - jax.vmap(compute_single_dyn_pos, in_axes=(0, None))(DYN_OBS_PARAMS, t), axis=1) - DYN_OBS_PARAMS[:, 4])
        return (d_static < 0.2 + m) | (d_dyn < 0.2 + m) | (jnp.minimum(jnp.min(x[:2]), jnp.min(jnp.array([12.0, 10.0]) - x[:2])) < 0.2 + m)
    goal_of = lambda j: np.array([goals[j, 0], goals[j, 1], 0.0, 1.0])
    controller, var_n, var_u, R = make_controller(crash_fn)
    crash_now = jax.jit(crash_fn)
    print(f"Log-MPPI: M={mppi_cfg.n_samples}, N={mppi_cfg.N}, lambda={LAMBDA}, nu={NU}, inflate={INFLATE}, Sigma_n={var_n}, Sigma_u={var_u}, R={R}")
    q, braking, crashed = 0, False, False
    total_sim_start = time.perf_counter()
    for step in range(TOTAL_STEPS):
        loop_start = time.perf_counter()
        t_now = step * DT_MPPI
        rng, k_mppi = jax.random.split(rng)
        action, U, xy = controller(curr_phys, U, k_mppi, t_now, jnp.asarray(goal_of(min(q, len(goals) - 1))), float(q < len(goals)))
        if braking:
            action = jnp.array([0.0, 0.0])
            curr_phys = curr_phys.at[3].set(0.0)
        curr_phys = _simulation_step(curr_phys, action, mppi_cfg.ratio_sim_mppi, DT_MPPI / mppi_cfg.ratio_sim_mppi)
        curr_phys.block_until_ready()
        latencies.append(time.perf_counter() - loop_start)
        log_pos.append(curr_phys)
        g = goal_of(min(q, len(goals) - 1))
        if q < len(goals) and np.linalg.norm(np.asarray(curr_phys[:2]) - g[:2] - np.array([g[2] * (step + 1) * DT_MPPI, 0.0])) <= goals[q, 2]:
            print(f"🔁 [Switch] Goal {q} -> {q + 1} at T={(step + 1) * DT_MPPI:.2f}s")
            q += 1
            if q == len(goals):
                print(f"🔁 [Switch] All goals completed at T={(step + 1) * DT_MPPI:.2f}s")
                braking = True
        crashed = crashed or bool(crash_now(curr_phys, (step + 1) * DT_MPPI))
        if video:
            video_xy.append(np.asarray(xy))
        pos = np.asarray(curr_phys[:2])
        if p < len(goals) and win[p, 0] <= step + 1 <= win[p, 1] and np.linalg.norm(pos - goals[p, :2]) <= goals[p, 2]:
            print(f"✨ [Reach] Goal {p} -> {p + 1} at T={(step + 1) * DT_MPPI:.2f}s")
            p += 1
            if p == len(goals):
                print(f"🎉 The task is completed at T={(step + 1) * DT_MPPI:.2f}s!")
        if step % 50 == 0:
            valid_lats = latencies[1:] if len(latencies) > 1 else latencies
            freq = 1.0 / np.mean(valid_lats) if len(valid_lats) > 0 else 0.0
            status = "DONE" if p == len(goals) else f"G{p}"
            print(f"Step {step:04d} | Status={status} | Hz={freq:.1f}")
    total_wall_time = time.perf_counter() - total_sim_start
    avg_latency = np.mean(latencies[STEPS_PER_RL:])

    traj, k = np.array([init_phys] + log_pos), np.arange(TOTAL_STEPS + 1)
    stl_traj = traj[:TOTAL_STEPS:STEPS_PER_RL]
    stl_robustness = float(trainer.stl_evaluator.evaluate(stl_traj[None])[0])
    goal_times = []
    for g in np.array(scenario.subgoals):
        lo, hi = TGPOConfig.CUSTOM_TIME_WINDOWS[int(g[3])]
        hit = (np.linalg.norm(traj[:, :2] - g[:2], axis=1) <= g[2]) & (k >= lo * STEPS_PER_RL) & (k <= hi * STEPS_PER_RL)
        goal_times.append(round(float(k[hit][0] * DT_MPPI), 2) if hit.any() else None)
    success = stl_robustness > 0
    nav_success = q == len(goals) and not crashed

    print(f"\n{'='*40}")
    print(f"Total Steps                       : {TOTAL_STEPS}")
    print(f"Total Wall Time                   : {total_wall_time:.4f} s")
    print(f"Average Latency (Per Step)        : {avg_latency*1000:.2f} ms")
    print(f"Average Frame Rate (FPS)          : {1.0 / avg_latency:.2f} Hz")
    print(f"STL Robustness                    : {stl_robustness:.4f}")
    print(f"Success                           : {success}")
    print(f"Nav Success                       : {nav_success}")
    print(f"Goal-Reaching Time [s]            : {goal_times}")
    print(f"{'='*40}\n")

    history_states = np.array(log_pos)
    goal_windows = np.array(TGPOConfig.CUSTOM_TIME_WINDOWS)[np.array(scenario.subgoals)[:, 3].astype(int)] * TGPOConfig.DT
    animation.plot_static_trajectory(history_states=history_states, rl_ref_trajs=[], obstacles=scenario.obstacles, subgoals=scenario.subgoals, map_limit=TGPOConfig.X_LIMIT, save_path=os.path.join(save_dir, "logmppi_tt.pdf"), stl_traj=stl_traj, stl_dt=TGPOConfig.DT, goal_windows=goal_windows)
    if video:
        animation.generate_mppi_animation(history_states=history_states, rl_ref_trajs=[], mppi_sampled_trajs=video_xy, obstacles=scenario.obstacles, subgoals=scenario.subgoals, map_limit=TGPOConfig.X_LIMIT, steps_per_rl=STEPS_PER_RL, dt=DT_MPPI, save_path=os.path.join(save_dir, "logmppi.mp4"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="key for global rng")
    parser.add_argument("--video", action="store_true", help="save an MP4 of the rollout")
    args = parser.parse_args()
    run_log_mppi(args.seed, args.video)
