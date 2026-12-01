import sys
import os
import time
import argparse
import jax
import jax.numpy as jnp
import numpy as np
import matplotlib

import animation
import spec

matplotlib.use('Agg')

current_dir = os.path.dirname(os.path.abspath(__file__))

rltrain_path = os.path.join(current_dir, "RLtrain")
sys.path.insert(0, rltrain_path)
from config import TGPOConfig
from train import TGPOTrainer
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
    trainer = TGPOTrainer(scenario_name="dynamic_overtaking")
    scenario = trainer.scenario

    rng = jax.random.PRNGKey(seed)
    rng, k_init, _ = jax.random.split(rng, 3)
    k_x, k_y, k_theta = jax.random.split(k_init, 3)
    start_x = jax.random.uniform(k_x, minval=0.0, maxval=1.0)
    start_y = jax.random.uniform(k_y, minval=TGPOConfig.START_Y[0], maxval=TGPOConfig.START_Y[1])
    start_theta = jax.random.uniform(k_theta, minval=TGPOConfig.START_THETA[0], maxval=TGPOConfig.START_THETA[1])
    start_v = 1.0 
    curr_phys = init_phys = jnp.array([start_x, start_y, start_theta, start_v])
    print(f"Initial state: {np.array(init_phys)}")

    U = jnp.zeros((mppi_cfg.N, 2))
    goals, p = np.array(scenario.subgoals), 0
    win = np.array(TGPOConfig.CUSTOM_TIME_WINDOWS)[goals[:, 3].astype(int)] * STEPS_PER_RL
    dyn = np.array(scenario.dynamic_obs_params)
    log_pos, latencies, video_xy = [], [], []
    veh = jnp.asarray(scenario.dynamic_obs_params)

    def crash_fn(x, t, m=0.0):
        return (jnp.min(jnp.hypot(x[0] - veh[:, 0] - veh[:, 2] * t, x[1] - veh[:, 1])) < 1.0 + m) | (jnp.abs(x[1] - 2.0) > 1.5 - m)
    goal_of = lambda j: np.array([dyn[int(goals[j, 4]), 0] + goals[j, 0], goals[j, 1], dyn[int(goals[j, 4]), 2], 1.0]) if j < len(goals) else np.array([0.0, 1.0, 0.0, 0.0])
    controller, var_n, var_u, R = make_controller(crash_fn)
    crash_now = jax.jit(crash_fn)
    print(f"Log-MPPI: M={mppi_cfg.n_samples}, N={mppi_cfg.N}, lambda={LAMBDA}, nu={NU}, inflate={INFLATE}, Sigma_n={var_n}, Sigma_u={var_u}, R={R}")
    q, braking, crashed = 0, False, False
    total_sim_start = time.perf_counter()
    for step in range(TOTAL_STEPS):
        loop_start = time.perf_counter()
        t_now = step * DT_MPPI
        rng, k_mppi = jax.random.split(rng)
        action, U, xy = controller(curr_phys, U, k_mppi, t_now, jnp.asarray(goal_of(q)), 1.0)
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
                braking, k_done = False, step + 1
        crashed = crashed or bool(crash_now(curr_phys, (step + 1) * DT_MPPI))
        if video:
            video_xy.append(np.asarray(xy))
        pos = np.asarray(curr_phys[:2])
        if p < len(goals) and win[p, 0] <= step + 1 <= win[p, 1] and np.hypot(pos[0] - dyn[int(goals[p, 4]), 0] - dyn[int(goals[p, 4]), 2] * (step + 1) * DT_MPPI - goals[p, 0], pos[1] - goals[p, 1]) <= goals[p, 2]:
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
    obs = np.array(scenario.dynamic_obs_params)
    goal_times = []
    for g in np.array(scenario.subgoals):
        lo, hi = TGPOConfig.CUSTOM_TIME_WINDOWS[int(g[3])]
        ref = int(g[4])
        hit = (np.hypot(traj[:, 0] - obs[ref, 0] - obs[ref, 2] * DT_MPPI * k - g[0], traj[:, 1] - g[1]) <= g[2]) & (k >= lo * STEPS_PER_RL) & (k <= hi * STEPS_PER_RL)
        goal_times.append(round(float(k[hit][0] * DT_MPPI), 2) if hit.any() else None)
    # FUFG specification (spec.py); the visits N2a / N2b as in the witness of the FUFG term
    stl_robustness, rho_parts = spec.robustness(stl_traj[:, :2], obs, scenario.subgoals, TGPOConfig, DT_RL)
    fufg = spec.fufg_events(stl_traj[:, :2], obs, scenario.subgoals, TGPOConfig, DT_RL)
    for j, key in zip(TGPOConfig.FUFG["slot"], ("N2a", "N2b")):
        goal_times[j] = fufg[key]
    success = stl_robustness > 0
    nav_success = q == len(goals) and not crashed and bool(np.all(np.abs(traj[k >= k_done, 1] - 1.0) <= 0.5))

    print(f"\n{'='*40}")
    print(f"Total Steps                       : {TOTAL_STEPS}")
    print(f"Total Wall Time                   : {total_wall_time:.4f} s")
    print(f"Average Latency (Per Step)        : {avg_latency*1000:.2f} ms")
    print(f"Average Frame Rate (FPS)          : {1.0 / avg_latency:.2f} Hz")
    print(f"STL Robustness                    : {stl_robustness:.4f}")
    print(f"Success                           : {success}")
    print(f"Nav Success                       : {nav_success}")
    print(f"Goal-Reaching Time [s]            : {goal_times}")
    print(f"Robustness terms                  : {', '.join(f'{n} {v:+.3f}' for n, v in rho_parts.items())}")
    print(f"FUFG witness [s]                  : {', '.join(f'{n} {v}' for n, v in fufg.items() if n != 'value')}")
    print(f"{'='*40}\n")

    history_states = np.array(log_pos)
    goal_windows = np.array(TGPOConfig.CUSTOM_TIME_WINDOWS)[np.array(scenario.subgoals)[:, 3].astype(int)] * TGPOConfig.DT
    animation.plot_static_trajectory(history_states=history_states, rl_ref_trajs=[], obstacles=scenario.dynamic_obs_params, subgoals=scenario.subgoals, map_limit=TGPOConfig.X_LIMIT, save_path=os.path.join(save_dir, "logmppi_tt.pdf"), goal_times=goal_times, goal_windows=goal_windows, stl_traj=stl_traj, stl_dt=TGPOConfig.DT, lane_window=np.array(TGPOConfig.LANE_KEEP_WINDOW) * TGPOConfig.DT)
    if video:
        animation.generate_mppi_animation(history_states=history_states, rl_ref_trajs=[], mppi_sampled_trajs=video_xy, obstacles=scenario.dynamic_obs_params, subgoals=scenario.subgoals, map_limit=TGPOConfig.X_LIMIT, steps_per_rl=STEPS_PER_RL, dt=DT_MPPI, save_path=os.path.join(save_dir, "logmppi.mp4"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="key for global rng")
    parser.add_argument("--video", action="store_true", help="save an MP4 of the rollout")
    args = parser.parse_args()
    run_log_mppi(args.seed, args.video)
