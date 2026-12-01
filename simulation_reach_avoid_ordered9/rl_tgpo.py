"""Deploy the TGPO baseline model as rl.py deploys ours: the same initial state per seed, the planner's action held over
each 0.2 s step on the MPPI plant model (0.02 s), and rl.py's robustness, goal check, goal-reaching times and plots.
Time variables as the official code's critic-argmax test ("Bay-Cri"): test_tries discrete MCMC chains from uniform draws,
all of them used (test_mcmc_prob 0), the one with the highest critic value; the actions are sampled, as in the official test.
Where rl.py relies on our high-level planner, TGPO's own counterpart: the CBF plot is rl.py's h (MPPI/cbf_functions_rl.py) with
TGPO's time variables (an RL step per goal, in the order of ours); the log events and the status are TGPO's flags, not the
switches of our high-level logic; the robot is not stopped once all goals are reached (rl.py's stop comes from that logic).
The same file in every configuration; TGPO/task.py holds the configuration's own setup, decomposition and rl.py settings."""
import os
import time
import argparse
import numpy as np
import matplotlib
import jax
import jax.numpy as jnp
from flax import serialization
import animation
from TGPO import task
from TGPO.core import TGPOCore, ActorCritic, HP

matplotlib.use("Agg")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--video", action="store_true", help="save an MP4 of the rollout")
    args = parser.parse_args()
    spec = task.build_spec()
    core = TGPOCore(spec, task.unicycle_step)
    out = os.path.join(task.DIR, "results")
    os.makedirs(out, exist_ok=True)

    net = ActorCritic()
    params0 = net.init(jax.random.PRNGKey(0), jnp.zeros((1, core.obs_dim)))
    ckpt = os.path.join(task.DIR, "RLtrain/tgpo_baseline.msgpack")
    print(f"[Checkpoint] Loading checkpoint: {ckpt}")
    with open(ckpt, "rb") as f:
        params = serialization.from_bytes(params0, f.read())

    # initial state as rl.py: rng -> (rng, k_init, k_mcmc), k_init -> (x, y, heading); no noise (rl.py's default)
    print("Noise (relative variance): action 0.0, process 0.0")
    (x0, x1), (y0, y1), (h0, h1), v0 = task.INIT_RANGES
    rng = jax.random.PRNGKey(args.seed)
    rng, k_init, k_mcmc = jax.random.split(rng, 3)
    k_x, k_y, k_h = jax.random.split(k_init, 3)
    init_phys = jnp.array([jax.random.uniform(k_x, minval=x0, maxval=x1), jax.random.uniform(k_y, minval=y0, maxval=y1),
                           jax.random.uniform(k_h, minval=h0, maxval=h1), v0], dtype=jnp.float32)
    print(f"Initial state: {np.array(init_phys)}")

    # time variables: Bay-Cri
    k_uni, k_mc = jax.random.split(k_mcmc)
    n = HP["test_tries"]
    phys_n = jnp.tile(init_phys, (n, 1))
    tv0 = core.uniform_tvars(k_uni, n)
    tv_mc, val_mc = jax.jit(lambda k, p, t: core.mcmc(net, params, k, p, t))(k_mc, phys_n, tv0)
    value = lambda tv: net.apply(params, jax.vmap(core.obs)(jax.vmap(core.reset)(phys_n, tv)))[2]
    use_mc = jnp.ones((n, 1)) > HP["test_mcmc_prob"]
    tv_all = jnp.where(use_mc, tv_mc, tv0)
    vals = value(tv_all)
    best = int(jnp.argmax(vals))
    tv = tv_all[best]
    print(f"RL planning time variables: {tv}")
    print(f"TGPO time variables (critic {float(vals[best]):.3f}): " + ", ".join(f"{nm}={int(v)}" for nm, v in zip(spec.tvar_names, np.asarray(tv))))

    # rollout as rl.py: plant steps of 0.02 s, the action sampled at the start of every RL step and held over it; TGPO's flags
    # updated at its end; latency per plant step, the first RL step (compilation) left out
    dt_plant = float(task.mppi_cfg.dt)
    spr = int(round(task.DT / dt_plant))
    total_steps = spec.T * spr
    sim_duration = total_steps * dt_plant
    scale = jnp.array([task.mppi_cfg.MAX_OMEGA, task.mppi_cfg.MAX_ACCEL])
    act_fn = jax.jit(lambda st, k: (lambda m, s: m + jnp.exp(s) * jax.random.normal(k, m.shape))(*net.apply(params, core.obs(st))[:2]))
    adv_fn = jax.jit(core.advance)
    plant = jax.jit(lambda x, u: task.plant_step(x, u, dt=dt_plant))
    goals = task.GOALS
    win = np.array(task.C.CUSTOM_TIME_WINDOWS)[goals[:, 3].astype(int)] * spr
    flag_names = spec.reach_names + spec.inv_names
    by_exit = np.argsort(np.asarray(spec.times(tv)[1]), kind="stable")    # TGPO's order of the subgoals (by exit time)
    st, x = core.reset(init_phys, tv), init_phys
    cbf_flags = task.INIT_REACH_FLAGS
    traj, log_cbf, flags, latencies = [init_phys], [], [], []
    p, stay_k, hold_n = 0, None, task.HOLD_STEPS * spr
    total_sim_start = time.perf_counter()
    for step in range(total_steps):
        loop_start = time.perf_counter()
        t_now = step * dt_plant
        if step % spr == 0:
            rng, k_a = jax.random.split(rng)
            raw = act_fn(st, k_a)
            u = jnp.clip(raw, -1.0, 1.0) * scale
        x = plant(x, u)
        h_val, cbf_flags = task.h_x_jax(x, t_now + dt_plant, tv, cbf_flags)
        if (step + 1) % spr == 0:
            prev = st
            st, _ = adv_fn(st, x, raw)
        x.block_until_ready()
        latencies.append(time.perf_counter() - loop_start)
        t_next = (step + 1) * dt_plant
        if (step + 1) % spr == 0:
            # TGPO's subgoal flags: 0 -> 1 in it at its entry time -> 2 still in at its exit time
            before = np.asarray(prev["flag"])
            flags.append(np.concatenate([np.asarray(st["flag"]), np.asarray(st["held"])]))
            for i in np.flatnonzero(flags[-1][:spec.n_reach] != before):
                print(f"🔁 [Flag] {flag_names[i]}: {int(before[i])} -> {int(flags[-1][i])} at T={t_next:.2f}s")
            if int(st["pg_end"]) == spec.n_reach > int(prev["pg_end"]):
                print(f"🔁 [Flag] All subgoals completed at T={t_next:.2f}s")
        traj.append(x)
        log_cbf.append(h_val)
        # rl.py's goal check: a held goal counts after hold_n samples in it from a start within its window (stay_k), the others
        # once reached within it
        inside = p < len(goals) and task.goal_dist(np.asarray(x)[None, :2], np.array([step + 1]))[0, p] <= goals[p, 2]
        stay_k = (max(step + 1, win[p, 0]) if stay_k is None else stay_k) if inside and p in task.HOLD_GOALS else None
        if inside and win[p, 0] <= (step + 1 if stay_k is None else stay_k) <= win[p, 1] and (stay_k is None or step + 1 - stay_k >= hold_n):
            label = f"{task.GOAL_NAMES[p]}: goal" if task.GOAL_NAMES else "Goal"
            print(f"✨ [Reach] {label} {p} -> {p + 1} at T={t_next:.2f}s" + ("" if stay_k is None else f" (stay from {stay_k * dt_plant:.2f}s)"))
            p, stay_k = p + 1, None
            if p == len(goals):
                print(f"🎉 The task is completed at T={t_next:.2f}s!")
        if step % 50 == 0:
            valid_lats = latencies[spr:] if len(latencies) > spr else latencies
            freq = 1.0 / (np.mean(valid_lats) * spr)
            pg = int(st["pg_end"])
            status = "DONE" if pg >= spec.n_reach else flag_names[by_exit[pg]]
            print(f"Step {step:04d} | Status={status} | Hz={freq:.1f}")
    total_wall_time = time.perf_counter() - total_sim_start
    total_compute_time = np.sum(latencies[spr:])
    avg_latency = np.mean(latencies[spr:]) * spr
    traj, k = np.array(traj), np.arange(total_steps + 1)
    stl_traj = traj[:total_steps:spr]
    rho, rho_parts = task.robustness(stl_traj)
    dist = task.goal_dist(traj[:, :2], k)
    goal_times = []
    for i, g in enumerate(goals):
        lo, hi = task.C.CUSTOM_TIME_WINDOWS[int(g[3])]
        hit = (dist[:, i] <= g[2]) & (k >= lo * spr) & (k <= hi * spr)
        goal_times.append(round(float(k[hit][0] * dt_plant), 2) if hit.any() else None)
    success = rho > 0
    lines = task.report(stl_traj, rho_parts)
    print(f"\n{'='*40}")
    print(f"Total Steps                       : {total_steps}")
    print(f"Total Wall Time                   : {total_wall_time:.4f} s")
    print(f"Total Compute Time                : {total_compute_time:.4f} s")
    print(f"Average Latency (Per RL Step)     : {avg_latency*1000:.2f} ms")
    print(f"Real-time Factor (RTF)            : {total_wall_time / sim_duration:.2f}x")
    print(f"Average Frame Rate (FPS)          : {1.0 / avg_latency:.2f} Hz")
    print(f"STL Robustness                    : {rho:.4f}")
    print(f"Success                           : {success}")
    print(f"Goal-Reaching Time [s]            : {goal_times}")
    for line in lines:
        print(line)
    print(f"{'='*40}\n")

    cbf_values = np.array(log_cbf)
    time_axis = np.linspace(0, len(cbf_values) * dt_plant, len(cbf_values))
    goal_windows = np.array(task.C.CUSTOM_TIME_WINDOWS)[goals[:, 3].astype(int)] * task.DT
    plot_name, cbf_name = ("rl_tgpo_" + name for name in task.PLOT_NAMES)
    plot_kwargs = task.plot_extras(goal_times)
    animation.plot_static_trajectory(history_states=traj[1:], rl_ref_trajs=[], obstacles=task.OBSTACLES, subgoals=goals, map_limit=task.C.X_LIMIT,
                                     save_path=os.path.join(out, plot_name), stl_traj=stl_traj, stl_dt=task.DT, goal_windows=goal_windows, **plot_kwargs)
    animation.plot_cbf_safety(time_axis=time_axis, cbf_values=cbf_values, save_path=os.path.join(out, cbf_name))
    if args.video:
        animation.generate_mppi_animation(history_states=traj[1:], rl_ref_trajs=[], mppi_sampled_trajs=[], obstacles=task.OBSTACLES, subgoals=goals, map_limit=task.C.X_LIMIT, steps_per_rl=spr, dt=dt_plant, save_path=os.path.join(out, "rl_tgpo.mp4"))


if __name__ == "__main__":
    main()
