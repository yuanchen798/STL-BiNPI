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
from envs.scenarios import get_scenario
sys.path.remove(rltrain_path)
del sys.modules['config']

sys.path.insert(0, os.path.join(current_dir, "MPPI"))
import config as mppi_cfg
from controller import jax_mppi, NOA_STD, NOP_SCALE, RA_H
from model import jax_dynamics
from simulation import _simulation_step
from cbf_functions import h_x_jax
import cbf_functions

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


def check_constants(scenario):
    # the funnels (MPPI/cbf_functions.py) and the plots (animation.TASK) keep their own copy of the task constants
    C = cbf_functions
    assert np.allclose(np.array(scenario.dynamic_obs_params), C.VEH)
    assert np.allclose(C.BLOCKS, TGPOConfig.BLOCKS) and C.MAP_SIZE == TGPOConfig.MAP_SIZE and C.ROAD_CLEAR == TGPOConfig.ROAD_CLEAR
    assert {n: (x, y) for n, x, y in TGPOConfig.REGIONS} == C.REGIONS and C.R_DISC == TGPOConfig.R_REGION
    assert C.TERM_SETS == tuple(t[2] for t in TGPOConfig.TASKS)
    for (name, kind, _, lo, hi), t0, t1 in zip(TGPOConfig.TASKS, np.asarray(C.HOLD_T0), np.asarray(C.HOLD_T1)):
        # the holds of the funnels inside their terms: a work term's window, a charge started in its window and held HOLD steps
        ok = np.allclose((t0, t1), (lo * DT_RL, hi * DT_RL)) if kind == "G" else (lo * DT_RL - 1e-6 <= t0 <= hi * DT_RL + 1e-6 and np.isclose(t1 - t0, TGPOConfig.HOLD * DT_RL))
        assert ok, name
    T = animation.TASK
    assert (T.REGIONS, T.R_REGION, T.TASKS, T.HOLD, T.MAP_SIZE, T.BLOCKS, T.N_VEH) == (
        TGPOConfig.REGIONS, TGPOConfig.R_REGION, TGPOConfig.TASKS, TGPOConfig.HOLD, TGPOConfig.MAP_SIZE, TGPOConfig.BLOCKS, TGPOConfig.N_VEH)


def run_low_level(seed, plan=None, noa=0.0, nop=0.0, ra=False, video=False):
    # plan: one region per term (--plan), or None: each hold in any region of its term (MPPI picks)
    cbf_functions.set_plan(plan)    # before the first MPPI step (the funnels are traced then)
    save_dir = os.path.join(current_dir, "results")
    os.makedirs(save_dir, exist_ok=True)
    TOTAL_STEPS = int(round(TGPOConfig.TIME_SCALE * DT_RL / DT_MPPI))
    scenario = get_scenario("vehicle_gorfgor")
    check_constants(scenario)

    rng = jax.random.PRNGKey(seed)
    k_noise = jax.random.fold_in(rng, 1)
    print(f"Noise (relative variance): action {noa}, process {nop} | RA-MPPI: {ra} (h={('full', 'safe')[RA_H]})")
    holds = ", ".join(f"{t[0]} {'/'.join(r) if isinstance(r, tuple) else r} [{a:g}, {b:g}] s" for t, r, a, b in zip(TGPOConfig.TASKS, cbf_functions.PLAN, np.asarray(cbf_functions.HOLD_T0), np.asarray(cbf_functions.HOLD_T1)))
    print(f"Holds (fixed times, no planner; {'given plan' if plan else 'MPPI picks the region'}): {holds}")
    rng, k_init, _ = jax.random.split(rng, 3)
    k_x, k_y, k_theta = jax.random.split(k_init, 3)
    start_x = jax.random.uniform(k_x, minval=TGPOConfig.START_X[0], maxval=TGPOConfig.START_X[1])
    start_y = jax.random.uniform(k_y, minval=TGPOConfig.START_Y[0], maxval=TGPOConfig.START_Y[1])
    start_theta = jax.random.uniform(k_theta, minval=TGPOConfig.START_THETA[0], maxval=TGPOConfig.START_THETA[1])
    start_v = 1.0
    curr_phys = init_phys = jnp.array([start_x, start_y, start_theta, start_v])
    print(f"Initial state: {np.array(init_phys)}")

    U = jnp.zeros((mppi_cfg.N, 2))
    # the holds of the funnels on the plant steps: inside one of the hold's regions during the whole hold (d <= R_DISC)
    xy = np.asarray(cbf_functions.REGION_XY)
    mask, h_t0, h_t1 = np.asarray(cbf_functions.HOLD_MASK), np.asarray(cbf_functions.HOLD_T0), np.asarray(cbf_functions.HOLD_T1)
    k0, k1 = np.round(h_t0 / DT_MPPI).astype(int), np.round(h_t1 / DT_MPPI).astype(int)
    held = np.ones((len(mask), len(xy)), bool)    # per hold and region: inside it at every step of the hold so far
    names = list(cbf_functions.REGIONS)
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
        pos, k = np.asarray(curr_phys[:2]), step + 1
        for j in range(len(mask)):
            if k0[j] <= k <= k1[j]:
                held[j] &= np.hypot(*(pos[None] - xy).T) <= cbf_functions.R_DISC
            if k == k1[j]:
                ok = held[j] & mask[j]
                print(f"{'✨' if ok.any() else '❌'} [Hold] {TGPOConfig.TASKS[j][0]} [{h_t0[j]:g}, {h_t1[j]:g}] s: " + (f"held in {names[int(np.argmax(ok))]}" if ok.any() else "not held in any of its regions"))
        if step % 50 == 0:
            valid_lats = latencies[1:] if len(latencies) > 1 else latencies
            freq = 1.0 / np.mean(valid_lats) if len(valid_lats) > 0 else 0.0
            nxt = int(np.searchsorted(k1, k))
            status = "DONE" if nxt == len(mask) else f"H{nxt}"
            print(f"Step {step:04d} | Status={status} | Hz={freq:.1f}")
    total_wall_time = time.perf_counter() - total_sim_start
    avg_latency = np.mean(latencies[STEPS_PER_RL:])

    traj = np.array([init_phys] + log_pos)
    stl_traj = traj[:TOTAL_STEPS:STEPS_PER_RL]
    obs = np.array(scenario.dynamic_obs_params)
    # specification (spec.py) on the 0.2 s samples; per term the region it used (spec.term_events); goal times (spec.goal_times): G the
    # arrival in its region, FG the first sample inside the charger
    stl_robustness, rho_parts = spec.robustness(stl_traj[:, :2], obs, TGPOConfig, DT_RL)
    terms = spec.term_events(stl_traj[:, :2], TGPOConfig, DT_RL)
    goal_times = spec.goal_times(terms, TGPOConfig)
    route = [terms[t[0]]["region"] for t in TGPOConfig.TASKS]
    success = stl_robustness > 0

    print(f"\n{'='*40}")
    print(f"Total Steps                       : {TOTAL_STEPS}")
    print(f"Total Wall Time                   : {total_wall_time:.4f} s")
    print(f"Average Latency (Per Step)        : {avg_latency*1000:.2f} ms")
    print(f"Average Frame Rate (FPS)          : {1.0 / avg_latency:.2f} Hz")
    print(f"STL Robustness                    : {stl_robustness:.4f}")
    print(f"Success                           : {success}")
    print(f"Route (region per term)           : {' -> '.join(f'{t[0]} {r}' for t, r in zip(TGPOConfig.TASKS, route))}")
    print(f"Goal times [s]                    : {', '.join(f'{t[0]} {g}' for t, g in zip(TGPOConfig.TASKS, goal_times))}")
    print(f"Robustness terms                  : {', '.join(f'{n} {v:+.3f}' for n, v in rho_parts.items())}")
    print(f"{'='*40}\n")

    history_states = np.array(log_pos)
    cbf_values = np.array(log_cbf)
    time_axis = np.linspace(0, len(cbf_values)*DT_MPPI, len(cbf_values))
    regions = np.asarray(scenario.regions)
    term_windows = np.array([[lo, hi] for _, _, _, lo, hi in TGPOConfig.TASKS]) * DT_RL
    # subgoals / goal_windows of the plots: the task's discs (envs/scenarios.py regions) and the terms' windows [s]
    animation.plot_static_trajectory(history_states=history_states, rl_ref_trajs=[], obstacles=obs, subgoals=regions, map_limit=TGPOConfig.X_LIMIT, save_path=os.path.join(save_dir, "mppi_tt.pdf"), goal_windows=term_windows, stl_traj=stl_traj, stl_dt=TGPOConfig.DT)
    animation.plot_cbf_safety(time_axis=time_axis, cbf_values=cbf_values, save_path=os.path.join(save_dir, "mppi_tc.pdf"))
    if video:
        animation.generate_mppi_animation(history_states=history_states, rl_ref_trajs=[], mppi_sampled_trajs=video_xy, obstacles=obs, subgoals=regions, map_limit=TGPOConfig.X_LIMIT, steps_per_rl=STEPS_PER_RL, dt=DT_MPPI, save_path=os.path.join(save_dir, "mppi.mp4"), goal_windows=term_windows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="key for global rng")
    parser.add_argument("--plan", default=None, metavar="W1,C1,W2,C2,W3",
                        help="one region per term, comma separated (default: none, each hold may use any region of its term and MPPI picks)")
    parser.add_argument("--noa", type=float, default=0.0, help="action noise: relative variance V, std sqrt(V) * (1 rad/s, 4 m/s^2) on the commanded (omega, a), clipped to the actuator limits")
    parser.add_argument("--nop", type=float, default=0.0, help="process noise: relative variance V, std sqrt(V) * (0.04 m, 0.04 m, 0.02 rad, 0.08 m/s) on (x, y, theta, v) per 0.02 s plant step")
    parser.add_argument("--ramppi", action="store_true", help="risk-aware MPPI: CVaR of the safety violation under the --noa/--nop noise")
    parser.add_argument("--video", action="store_true", help="save an MP4 of the rollout")
    args = parser.parse_args()
    plan = tuple(args.plan.split(",")) if args.plan else None
    if plan is not None:
        assert len(plan) == len(TGPOConfig.TASKS) and all(r in t[2] for r, t in zip(plan, TGPOConfig.TASKS)), f"--plan: one region of each term {[t[2] for t in TGPOConfig.TASKS]}"
    run_low_level(args.seed, plan, args.noa, args.nop, args.ramppi, args.video)
