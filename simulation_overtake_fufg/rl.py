import os
import time
import argparse
import jax
import jax.numpy as jnp
import numpy as np

from rlmppi import current_dir, animation, spec, HierarchicalController, window_based_update_dynamic, FUFG_INIT, sim_dynamics_step, noisy_step, h_x_jax, INIT_REACH_FLAGS, TGPOConfig, mppi_cfg, DT_RL, DT_MPPI, STEPS_PER_RL, LOGIC_WINDOWS


def run_high_level(seed, noa=0.0, nop=0.0, video=False):
    save_dir = os.path.join(current_dir, "results")
    os.makedirs(save_dir, exist_ok=True)
    SIM_DURATION = TGPOConfig.TIME_SCALE * DT_RL
    TOTAL_STEPS = int(round(SIM_DURATION / DT_MPPI))
    model_path = os.path.join(current_dir, "RLtrain/final.msgpack")
    if not os.path.exists(model_path):
        raise FileNotFoundError(model_path)
    controller = HierarchicalController(model_path)

    rng = jax.random.PRNGKey(seed)
    k_noise = jax.random.fold_in(rng, 1)
    print(f"Noise (relative variance): action {noa}, process {nop}")
    rng, k_init, k_mcmc = jax.random.split(rng, 3)
    k_x, k_y, k_theta = jax.random.split(k_init, 3)
    start_x = jax.random.uniform(k_x, minval=0.0, maxval=1.0)
    start_y = jax.random.uniform(k_y, minval=TGPOConfig.START_Y[0], maxval=TGPOConfig.START_Y[1])
    start_theta = jax.random.uniform(k_theta, minval=TGPOConfig.START_THETA[0], maxval=TGPOConfig.START_THETA[1])
    start_v = 1.0 
    curr_phys = init_phys = jnp.array([start_x, start_y, start_theta, start_v])
    print(f"Initial state: {np.array(init_phys)}")
    curr_full = jnp.concatenate([curr_phys, jnp.array([0., 0., 0., 0., 1.])])
    time_vars, _ = controller.sample_initial_time(curr_full, k_mcmc)
    print(f"RL planning time variables: {time_vars}")

    action_scale = jnp.array([mppi_cfg.MAX_OMEGA, mppi_cfg.MAX_ACCEL])
    curr_real_flags = INIT_REACH_FLAGS
    fufg_times = FUFG_INIT
    log_pos, log_cbf, latencies = [], [], []
    task_completed_flag = False
    goals, p = np.array(controller.subgoals), 0
    win = np.array(TGPOConfig.CUSTOM_TIME_WINDOWS)[goals[:, 3].astype(int)] * STEPS_PER_RL
    dyn = np.array(controller.obs_params)
    total_sim_start = time.perf_counter()
    video_refs = []
    stay_k, hold_n, hold_start = None, TGPOConfig.HOLD_STEPS * STEPS_PER_RL, jnp.inf
    for step in range(TOTAL_STEPS):
        loop_start = time.perf_counter()
        t_now = step * DT_MPPI
        if step % STEPS_PER_RL == 0:
            obs = curr_full.at[2].set((curr_full[2] + jnp.pi) % (2 * jnp.pi) - jnp.pi)
            mean, _ = controller.actor_apply(controller.actor_params, obs[None], time_vars[None])
            action = jnp.tanh(mean[0]) * action_scale
        if noa or nop:
            k_noise, k_a, k_p = jax.random.split(k_noise, 3)
            next_phys = noisy_step(curr_phys, action, k_a, k_p, noa, nop)
        else:
            next_phys = sim_dynamics_step(curr_phys, action, dt=DT_MPPI)
        h_val_for_log, curr_real_flags = h_x_jax(next_phys, t_now + DT_MPPI, time_vars, curr_real_flags)
        if (step + 1) % STEPS_PER_RL == 0:
            next_logic, hold_start, fufg_times = window_based_update_dynamic(curr_full, next_phys, controller.subgoals, controller.obs_params, LOGIC_WINDOWS, time_vars, hold_start, fufg_times)
            curr_p, next_p = int(curr_full[6]), int(next_logic[2])
            if int(next_logic[3]) == 1 and int(curr_full[7]) != 1:
                print(f"⏳ [Stay] {TGPOConfig.GOAL_NAMES[curr_p]}: stay started at T={t_now:.2f}s")
            if int(next_logic[3]) == 0 and int(curr_full[7]) == 1:
                print(f"⚠️ [Stay] {TGPOConfig.GOAL_NAMES[curr_p]}: left at T={t_now:.2f}s before {TGPOConfig.HOLD_STEPS * DT_RL:g} s")
            if float(next_logic[4]) == TGPOConfig.CHI_UNTIL and float(curr_full[8]) == 1.0:
                print(f"⛔ [Until] left the right lane before {TGPOConfig.GOAL_NAMES[curr_p]} at T={t_now:.2f}s")
            if next_p != curr_p:
                print(f"🔁 [Switch] Goal {curr_p} -> {next_p} at T={t_now:.2f}s")
            if next_p >= controller.subgoals.shape[0] and not task_completed_flag:
                print(f"🔁 [Switch] All goals completed at T={t_now:.2f}s")
                task_completed_flag = True
        else:
            next_logic = curr_full[4:]
        curr_full = jnp.concatenate([next_phys, next_logic])
        curr_phys = next_phys
        curr_full.block_until_ready()
        latencies.append(time.perf_counter() - loop_start)
        if video and step % STEPS_PER_RL == 0:
            video_refs.append(np.asarray(controller.get_reference_trajectory_and_actions(obs, time_vars, jax.random.PRNGKey(0))[0][:, :2]))
        log_pos.append(curr_phys)
        log_cbf.append(h_val_for_log)
        pos = np.asarray(curr_phys[:2])
        inside = p < len(goals) and np.hypot(pos[0] - dyn[int(goals[p, 4]), 0] - dyn[int(goals[p, 4]), 2] * (step + 1) * DT_MPPI - goals[p, 0], pos[1] - goals[p, 1]) <= goals[p, 2]
        # held goals count after hold_n samples in them from a start within their window (stay_k), the others once reached within it
        stay_k = (max(step + 1, win[p, 0]) if stay_k is None else stay_k) if inside and p in TGPOConfig.HOLD_GOALS else None
        if inside and win[p, 0] <= (step + 1 if stay_k is None else stay_k) <= win[p, 1] and (stay_k is None or step + 1 - stay_k >= hold_n):
            print(f"✨ [Reach] {TGPOConfig.GOAL_NAMES[p]}: goal {p} -> {p + 1} at T={(step + 1) * DT_MPPI:.2f}s" + ("" if stay_k is None else f" (stay from {stay_k * DT_MPPI:.2f}s)"))
            p, stay_k = p + 1, None
            if p == len(goals):
                print(f"🎉 The task is completed at T={(step + 1) * DT_MPPI:.2f}s!")
        if step % 50 == 0:
            valid_lats = latencies[STEPS_PER_RL:] if len(latencies) > STEPS_PER_RL else latencies
            freq = 1.0 / (np.mean(valid_lats) * STEPS_PER_RL)
            status = "DONE" if task_completed_flag else f"G{int(curr_full[6])}"
            print(f"Step {step:04d} | Status={status} | Hz={freq:.1f}")
    total_wall_time = time.perf_counter() - total_sim_start
    total_compute_time = np.sum(latencies[STEPS_PER_RL:])
    avg_latency = np.mean(latencies[STEPS_PER_RL:]) * STEPS_PER_RL
    traj, k = np.array([init_phys] + log_pos), np.arange(TOTAL_STEPS + 1)
    stl_traj = traj[:TOTAL_STEPS:STEPS_PER_RL]
    obs = np.array(controller.obs_params)
    goal_times = []
    for g in np.array(controller.subgoals):
        lo, hi = TGPOConfig.CUSTOM_TIME_WINDOWS[int(g[3])]
        ref = int(g[4])
        hit = (np.hypot(traj[:, 0] - obs[ref, 0] - obs[ref, 2] * DT_MPPI * k - g[0], traj[:, 1] - g[1]) <= g[2]) & (k >= lo * STEPS_PER_RL) & (k <= hi * STEPS_PER_RL)
        goal_times.append(round(float(k[hit][0] * DT_MPPI), 2) if hit.any() else None)
    # FUFG specification (spec.py); the stays as [first, last] s of their run in the goal; the visits N2a / N2b as in the witness of
    # the FUFG term (last sample in N2 before the G2 stay, first after it, on the 0.2 s samples)
    stl_robustness, rho_parts = spec.robustness(stl_traj[:, :2], obs, controller.subgoals, TGPOConfig, DT_RL)
    fufg = spec.fufg_events(stl_traj[:, :2], obs, controller.subgoals, TGPOConfig, DT_RL)
    for j, key in zip(TGPOConfig.FUFG["slot"], ("N2a", "N2b")):
        goal_times[j] = fufg[key]
    stays = {TGPOConfig.GOAL_NAMES[j]: spec.stay_interval(spec.goal_margin(stl_traj[:, :2], obs, np.array(controller.subgoals)[j], DT_RL), *(int(round(v)) for v in TGPOConfig.CUSTOM_TIME_WINDOWS[j]), TGPOConfig.HOLD_STEPS, DT_RL) for j in TGPOConfig.HOLD_GOALS}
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
    print(f"Stays [s]                         : {stays}")
    print(f"Robustness terms                  : {', '.join(f'{n} {v:+.3f}' for n, v in rho_parts.items())}")
    print(f"FUFG witness [s]                  : {', '.join(f'{n} {v}' for n, v in fufg.items() if n != 'value')}")
    print(f"{'='*40}\n")

    history_states = np.array(log_pos)
    cbf_values = np.array(log_cbf)
    time_axis = np.linspace(0, len(cbf_values)*DT_MPPI, len(cbf_values))
    goal_windows = np.array(TGPOConfig.CUSTOM_TIME_WINDOWS)[np.array(controller.subgoals)[:, 3].astype(int)] * TGPOConfig.DT
    animation.plot_static_trajectory(history_states=history_states, rl_ref_trajs=[], obstacles=controller.obs_params, subgoals=controller.subgoals, map_limit=TGPOConfig.X_LIMIT, save_path=os.path.join(save_dir, "rl_tt.pdf"), goal_times=goal_times, goal_windows=goal_windows, stl_traj=stl_traj, stl_dt=TGPOConfig.DT, lane_window=np.array(TGPOConfig.LANE_KEEP_WINDOW) * TGPOConfig.DT)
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
