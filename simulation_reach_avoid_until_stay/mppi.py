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
sys.path.remove(rltrain_path)
del sys.modules['config']

sys.path.insert(0, os.path.join(current_dir, "MPPI"))
import config as mppi_cfg
from controller import jax_mppi, NOA_STD, NOP_SCALE, RA_H
from model import jax_dynamics
from simulation import _simulation_step
from cbf_functions import h_x_jax

DT_RL = TGPOConfig.DT
DT_MPPI = mppi_cfg.dt
STEPS_PER_RL = int(DT_RL / DT_MPPI)


@jax.jit
def sample_xy(x0, seqs):
    # positions along MPPI control samples, every 5th step (video only)
    def f(x, u):
        x = jax_dynamics(x, u, dt=mppi_cfg.dt)
        return x, x[:2]
    return jax.vmap(lambda s: jax.lax.scan(f, x0, s)[1])(seqs)[:, ::5]


def run_low_level(seed, noa=0.0, nop=0.0, ra=False, video=False):
    save_dir = os.path.join(current_dir, "results")
    os.makedirs(save_dir, exist_ok=True)
    TOTAL_STEPS = int(mppi_cfg.T / DT_MPPI)
    trainer = TGPOTrainer(scenario_name="reach_avoid_simple")
    scenario = trainer.scenario

    rng = jax.random.PRNGKey(seed)
    k_noise = jax.random.fold_in(rng, 1)
    print(f"Noise (relative variance): action {noa}, process {nop} | RA-MPPI: {ra} (h={('full', 'safe')[RA_H]})")
    rng, k_init, _ = jax.random.split(rng, 3)
    k_x, k_y, k_theta = jax.random.split(k_init, 3)
    start_x = jax.random.uniform(k_x, minval=-6.0, maxval=-5.0)
    start_y = jax.random.uniform(k_y, minval=-6.0, maxval=-5.0)
    start_theta = jax.random.uniform(k_theta, minval=-jnp.pi, maxval=jnp.pi)
    curr_phys = init_phys = jnp.array([start_x, start_y, start_theta, 0.0])
    print(f"Initial state: {np.array(init_phys)}")

    U = jnp.zeros((mppi_cfg.N, 2))
    goals, p = np.array(scenario.subgoals), 0
    win = np.array(TGPOConfig.CUSTOM_TIME_WINDOWS)[goals[:, 3].astype(int)] * STEPS_PER_RL
    stay_k, hold_n = None, TGPOConfig.HOLD_STEPS * STEPS_PER_RL
    log_pos, log_cbf, latencies = [], [], []
    total_sim_start = time.perf_counter()
    video_xy = []
    for step in range(TOTAL_STEPS):
        loop_start = time.perf_counter()
        t_now = step * DT_MPPI
        rng, k_mppi = jax.random.split(rng)
        x_mppi = curr_phys
        action, U, seqs = jax_mppi(curr_phys, U, k_mppi, t_now, cbf_cost_weight=1e4, ra=ra, noa=noa, nop=nop)
        if noa or nop:
            k_noise, k_a, k_p = jax.random.split(k_noise, 3)
            lim = jnp.array([mppi_cfg.MAX_OMEGA, mppi_cfg.MAX_ACCEL])
            u_exec = jnp.clip(action + noa ** 0.5 * NOA_STD * jax.random.normal(k_a, (2,)), -lim, lim)
            curr_phys = _simulation_step(curr_phys, u_exec, mppi_cfg.ratio_sim_mppi, DT_MPPI / mppi_cfg.ratio_sim_mppi) + nop ** 0.5 * DT_MPPI * NOP_SCALE * jax.random.normal(k_p, (4,))
        else:
            curr_phys = _simulation_step(curr_phys, action, mppi_cfg.ratio_sim_mppi, DT_MPPI / mppi_cfg.ratio_sim_mppi)
        curr_phys.block_until_ready()
        latencies.append(time.perf_counter() - loop_start)
        if video:
            video_xy.append(np.asarray(sample_xy(x_mppi, seqs[:20])))
        log_pos.append(curr_phys)
        log_cbf.append(h_x_jax(curr_phys, t_now + DT_MPPI))
        pos = np.asarray(curr_phys[:2])
        inside = p < len(goals) and np.linalg.norm(pos - goals[p, :2]) <= goals[p, 2]
        # the stay goal counts after hold_n samples in it from a start within its window (stay_k), the others once reached within it
        stay_k = (max(step + 1, win[p, 0]) if stay_k is None else stay_k) if inside and p == TGPOConfig.HOLD_GOAL else None
        if inside and win[p, 0] <= (step + 1 if stay_k is None else stay_k) <= win[p, 1] and (stay_k is None or step + 1 - stay_k >= hold_n):
            print(f"✨ [Reach] Goal {p} -> {p + 1} at T={(step + 1) * DT_MPPI:.2f}s" + ("" if stay_k is None else f" (stay from {stay_k * DT_MPPI:.2f}s)"))
            p, stay_k = p + 1, None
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
    stay = animation.first_stay(stl_traj[:, :2], goals[TGPOConfig.HOLD_GOAL], *np.array(TGPOConfig.CUSTOM_TIME_WINDOWS[TGPOConfig.HOLD_GOAL]) * TGPOConfig.DT, TGPOConfig.DT)
    success = stl_robustness > 0

    print(f"\n{'='*40}")
    print(f"Total Steps                       : {TOTAL_STEPS}")
    print(f"Total Wall Time                   : {total_wall_time:.4f} s")
    print(f"Average Latency (Per Step)        : {avg_latency*1000:.2f} ms")
    print(f"Average Frame Rate (FPS)          : {1.0 / avg_latency:.2f} Hz")
    print(f"STL Robustness                    : {stl_robustness:.4f}")
    print(f"Success                           : {success}")
    print(f"Goal-Reaching Time [s]            : {goal_times}")
    print(f"G{TGPOConfig.HOLD_GOAL} Stay [s]                      : {stay}")
    print(f"{'='*40}\n")

    history_states = np.array(log_pos)
    cbf_values = np.array(log_cbf)
    time_axis = np.linspace(0, len(cbf_values)*DT_MPPI, len(cbf_values))
    goal_windows = np.array(TGPOConfig.CUSTOM_TIME_WINDOWS)[np.array(scenario.subgoals)[:, 3].astype(int)] * TGPOConfig.DT
    animation.plot_static_trajectory(history_states=history_states, rl_ref_trajs=[], obstacles=scenario.obstacles, subgoals=scenario.subgoals, map_limit=TGPOConfig.X_LIMIT, save_path=os.path.join(save_dir, "mppi_v_t.pdf"), stl_traj=stl_traj, stl_dt=TGPOConfig.DT, goal_windows=goal_windows)
    animation.plot_cbf_safety(time_axis=time_axis, cbf_values=cbf_values, save_path=os.path.join(save_dir, "mppi_v_c.pdf"))
    if video:
        animation.generate_mppi_animation(history_states=history_states, rl_ref_trajs=[], mppi_sampled_trajs=video_xy, obstacles=scenario.obstacles, subgoals=scenario.subgoals, map_limit=TGPOConfig.X_LIMIT, steps_per_rl=STEPS_PER_RL, dt=DT_MPPI, save_path=os.path.join(save_dir, "mppi.mp4"), goal_windows=goal_windows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="key for global rng")
    parser.add_argument("--noa", type=float, default=0.0, help="action noise: relative variance V, std sqrt(V) * (1 rad/s, 4 m/s^2) on the commanded (omega, a), clipped to the actuator limits")
    parser.add_argument("--nop", type=float, default=0.0, help="process noise: relative variance V, std sqrt(V) * (0.04 m, 0.04 m, 0.02 rad, 0.08 m/s) on (x, y, theta, v) per 0.02 s plant step")
    parser.add_argument("--ramppi", action="store_true", help="risk-aware MPPI: CVaR of the safety violation under the --noa/--nop noise")
    parser.add_argument("--video", action="store_true", help="save an MP4 of the rollout")
    args = parser.parse_args()
    run_low_level(args.seed, args.noa, args.nop, args.ramppi, args.video)
