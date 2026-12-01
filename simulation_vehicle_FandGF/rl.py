import os
import time
import argparse
import jax
import jax.numpy as jnp
import numpy as np

from rlmppi import current_dir, animation, HierarchicalController, window_logic, sim_dynamics_step, noisy_step, h_x_jax, INIT_REACH_FLAGS, TGPOConfig, mppi_cfg, DT_RL, DT_MPPI, STEPS_PER_RL, initial_state, ReachLog, logic_events, evaluate, sync_reach_flags


def run_high_level(seed, noa=0.0, nop=0.0, video=False):
    # the planner alone: its deterministic action tanh(mean) every 0.2 s, held over the 0.02 s plant steps; its automaton
    # (rlmppi.py window_logic) every 0.2 s
    save_dir = os.path.join(current_dir, "results")
    os.makedirs(save_dir, exist_ok=True)
    SIM_DURATION = TGPOConfig.TIME_SCALE * DT_RL
    TOTAL_STEPS = int(round(SIM_DURATION / DT_MPPI))
    model_path = os.path.join(current_dir, "RLtrain/final.msgpack")
    if not os.path.exists(model_path):
        raise FileNotFoundError(model_path)
    controller = HierarchicalController(model_path)

    curr_phys, _, k_mcmc = initial_state(seed)
    init_phys = curr_phys
    k_noise = jax.random.fold_in(jax.random.PRNGKey(seed), 1)
    print(f"Noise (relative variance): action {noa}, process {nop}")
    print(f"Initial state: {np.array(init_phys)}")
    curr_full = jnp.concatenate([curr_phys, jnp.array([0., 0., 0., 0., 1.])])
    time_vars, _ = controller.sample_initial_time(curr_full, k_mcmc)
    print(f"RL planning time variables: {time_vars} (s: {np.round(np.asarray(time_vars) * DT_RL, 2).tolist()})")

    action_scale = jnp.array([mppi_cfg.MAX_OMEGA, mppi_cfg.MAX_ACCEL])
    curr_real_flags = INIT_REACH_FLAGS
    log_pos, log_cbf, latencies, video_refs = [], [], [], []
    task_completed_flag = False
    reach = ReachLog(controller.subgoals)
    total_sim_start = time.perf_counter()
    for step in range(TOTAL_STEPS):
        loop_start = time.perf_counter()
        t_now = step * DT_MPPI
        if step % STEPS_PER_RL == 0:
            obs = controller.planner_input(curr_full)
            mean, _ = controller.actor_apply(controller.actor_params, obs[None], time_vars[None])
            action = jnp.tanh(mean[0]) * action_scale
        if noa or nop:
            k_noise, k_a, k_p = jax.random.split(k_noise, 3)
            next_phys = noisy_step(curr_phys, action, k_a, k_p, noa, nop)
        else:
            next_phys = sim_dynamics_step(curr_phys, action, dt=DT_MPPI)
        h_val_for_log, curr_real_flags = h_x_jax(next_phys, t_now + DT_MPPI, time_vars, curr_real_flags)
        if (step + 1) % STEPS_PER_RL == 0:
            next_logic = window_logic(curr_full, next_phys, time_vars, controller.subgoals, controller.obs_params)
            logic_events(curr_full, next_logic, t_now + DT_MPPI)
            curr_real_flags = sync_reach_flags(curr_real_flags, curr_full, next_logic)    # the logged CBF value as rlmppi.py's
            if int(next_logic[2]) >= controller.subgoals.shape[0] and not task_completed_flag:
                print(f"🔁 [Switch] All goals completed at T={t_now + DT_MPPI:.2f}s")
                task_completed_flag = True
        else:
            next_logic = curr_full[4:]
        curr_full = jnp.concatenate([next_phys, next_logic])
        curr_phys = next_phys
        curr_full.block_until_ready()
        latencies.append(time.perf_counter() - loop_start)
        if video and step % STEPS_PER_RL == 0:
            video_refs.append(np.asarray(controller.get_reference_trajectory_and_actions(obs, time_vars)[0][:, :2]))
        log_pos.append(curr_phys)
        log_cbf.append(h_val_for_log)
        reach.update(curr_phys[:2], step + 1)
        if step % 50 == 0:
            valid_lats = latencies[STEPS_PER_RL:] if len(latencies) > STEPS_PER_RL else latencies
            freq = 1.0 / (np.mean(valid_lats) * STEPS_PER_RL)
            status = "DONE" if task_completed_flag else f"G{int(curr_full[6])}"
            print(f"Step {step:04d} | Status={status} | Hz={freq:.1f}")
    total_wall_time = time.perf_counter() - total_sim_start
    total_compute_time = np.sum(latencies[STEPS_PER_RL:])
    avg_latency = np.mean(latencies[STEPS_PER_RL:]) * STEPS_PER_RL
    traj = np.array([init_phys] + log_pos)
    stl_traj, stl_robustness, rho_parts, gf, goal_times = evaluate(traj, controller.subgoals, controller.obs_params)
    success = stl_robustness > 0
    print(f"\n{'='*40}")
    print(f"Total Steps                       : {TOTAL_STEPS}")
    print(f"Total Wall Time                   : {total_wall_time:.4f} s")
    print(f"Total Compute Time                : {total_compute_time:.4f} s")
    print(f"Average Latency (Per RL Step)     : {avg_latency*1000:.2f} ms")
    print(f"Real-time Factor (RTF)            : {total_wall_time / SIM_DURATION:.2f}x")
    print(f"Average Frame Rate (FPS)          : {1.0 / avg_latency:.2f} Hz")
    print(f"STL Robustness                    : {stl_robustness:.4f}")
    print(f"Success                           : {success}")
    print(f"Goal-Reaching Time [s]            : {goal_times}")
    print(f"Robustness terms                  : {', '.join(f'{n} {v:+.3f}' for n, v in rho_parts.items())}")
    print(f"GF witness [s]                    : {', '.join(f'{n} {v}' for n, v in gf.items() if n != 'value')}")
    print(f"{'='*40}\n")

    history_states = np.array(log_pos)
    cbf_values = np.array(log_cbf)
    time_axis = np.linspace(0, len(cbf_values)*DT_MPPI, len(cbf_values))
    goal_windows = np.array(TGPOConfig.CUSTOM_TIME_WINDOWS)[np.array(controller.subgoals)[:, 3].astype(int)] * TGPOConfig.DT
    animation.plot_static_trajectory(history_states=history_states, rl_ref_trajs=[], obstacles=controller.obs_params, subgoals=controller.subgoals, map_limit=TGPOConfig.X_LIMIT, save_path=os.path.join(save_dir, "rl_tt.pdf"), goal_windows=goal_windows, stl_traj=stl_traj, stl_dt=TGPOConfig.DT)
    animation.plot_cbf_safety(time_axis=time_axis, cbf_values=cbf_values, save_path=os.path.join(save_dir, "rl_tc.pdf"))
    if video:
        animation.generate_mppi_animation(history_states=history_states, rl_ref_trajs=video_refs, mppi_sampled_trajs=[], obstacles=controller.obs_params, subgoals=controller.subgoals, map_limit=TGPOConfig.X_LIMIT, steps_per_rl=STEPS_PER_RL, dt=DT_MPPI, save_path=os.path.join(save_dir, "rl.mp4"), goal_windows=goal_windows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="key for global rng")
    parser.add_argument("--noa", type=float, default=0.0, help="action noise: relative variance V, std sqrt(V) * (1 rad/s, 4 m/s^2) on the commanded (omega, a), clipped to the actuator limits")
    parser.add_argument("--nop", type=float, default=0.0, help="process noise: relative variance V, std sqrt(V) * (0.04 m, 0.04 m, 0.02 rad, 0.08 m/s) on (x, y, theta, v) per 0.02 s plant step")
    parser.add_argument("--video", action="store_true", help="save an MP4 of the rollout")
    args = parser.parse_args()
    run_high_level(args.seed, args.noa, args.nop, args.video)
