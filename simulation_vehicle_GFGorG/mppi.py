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
HOLD_NAMES = ("P_SE", "charge 1", "P_C", "charge 2", "P_NW")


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
    assert {n: (x, y) for n, x, y, _, _ in TGPOConfig.WORK} == C.WORK and {n: (x, y) for n, x, y in TGPOConfig.CHARGERS} == C.CHARGERS
    assert C.R_DISC == TGPOConfig.R_WORK == TGPOConfig.R_CHARGER
    T = animation.TASK
    assert (T.WORK, T.R_WORK, T.CHARGERS, T.R_CHARGER, T.CHARGE, T.MAP_SIZE, T.BLOCKS, T.N_VEH) == (
        TGPOConfig.WORK, TGPOConfig.R_WORK, TGPOConfig.CHARGERS, TGPOConfig.R_CHARGER, TGPOConfig.CHARGE, TGPOConfig.MAP_SIZE,
        TGPOConfig.BLOCKS, TGPOConfig.N_VEH)


def run_low_level(seed, chargers=None, noa=0.0, nop=0.0, ra=False, video=False):
    # chargers: the two chargers (--chargers), or None: each charge in any charger (MPPI picks)
    cbf_functions.set_plan(*(chargers or (None, None)))    # before the first MPPI step (the funnels are traced then)
    save_dir = os.path.join(current_dir, "results")
    os.makedirs(save_dir, exist_ok=True)
    TOTAL_STEPS = int(round(TGPOConfig.TIME_SCALE * DT_RL / DT_MPPI))
    scenario = get_scenario("vehicle_gfgorg")
    check_constants(scenario)

    rng = jax.random.PRNGKey(seed)
    k_noise = jax.random.fold_in(rng, 1)
    print(f"Noise (relative variance): action {noa}, process {nop} | RA-MPPI: {ra} (h={('full', 'safe')[RA_H]})")
    print(f"Chargers (fixed holds, no planner): " + (f"{chargers[0]} [16, 20] s, {chargers[1]} [34, 38] s" if chargers else "any of the four (MPPI picks) [16, 20] s and [34, 38] s"))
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
                print(f"{'✨' if ok.any() else '❌'} [Hold] {HOLD_NAMES[j]} [{h_t0[j]:g}, {h_t1[j]:g}] s: " + (f"held in {names[int(np.argmax(ok))]}" if ok.any() else "not held in any of its regions"))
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
    # specification (spec.py) on the 0.2 s samples; goal times: the arrival for each work stay (spec.work_events: the first sample of
    # the stay in the disc that covers the window's start), the charges in charge_s (spec.charge_events)
    stl_robustness, rho_parts = spec.robustness(stl_traj[:, :2], obs, TGPOConfig, DT_RL)
    work = spec.work_events(stl_traj[:, :2], TGPOConfig, DT_RL)
    charge = spec.charge_events(stl_traj[:, :2], TGPOConfig, DT_RL)
    goal_times = [work[w[0]]["arrival"] for w in TGPOConfig.WORK]
    success = stl_robustness > 0

    print(f"\n{'='*40}")
    print(f"Total Steps                       : {TOTAL_STEPS}")
    print(f"Total Wall Time                   : {total_wall_time:.4f} s")
    print(f"Average Latency (Per Step)        : {avg_latency*1000:.2f} ms")
    print(f"Average Frame Rate (FPS)          : {1.0 / avg_latency:.2f} Hz")
    print(f"STL Robustness                    : {stl_robustness:.4f}")
    print(f"Success                           : {success}")
    print(f"Work arrival [s]                  : {', '.join(f'{w[0]} {t}' for w, t in zip(TGPOConfig.WORK, goal_times))}")
    print(f"Robustness terms                  : {', '.join(f'{n} {v:+.3f}' for n, v in rho_parts.items())}")
    print(f"Charges [s]                       : {', '.join(f'{c} {a:.1f}-{b:.1f}' for c, a, b in charge['sessions']) or 'none'}"
          + (f" | gaps {', '.join(f'{g:.1f}' for g in charge['gaps'])} (limit {charge['gap_limit']:g})" if charge['gaps'] else "")
          + (f" | {charge['reason']}" if charge['reason'] else ""))
    print(f"{'='*40}\n")

    history_states = np.array(log_pos)
    cbf_values = np.array(log_cbf)
    time_axis = np.linspace(0, len(cbf_values)*DT_MPPI, len(cbf_values))
    regions = np.asarray(scenario.regions)
    work_windows = np.array([[lo, hi] for _, _, _, lo, hi in TGPOConfig.WORK]) * DT_RL
    # subgoals / goal_windows of the plots: the task's discs (envs/scenarios.py regions) and the work windows [s]
    animation.plot_static_trajectory(history_states=history_states, rl_ref_trajs=[], obstacles=obs, subgoals=regions, map_limit=TGPOConfig.X_LIMIT, save_path=os.path.join(save_dir, "mppi_tt.pdf"), goal_windows=work_windows, stl_traj=stl_traj, stl_dt=TGPOConfig.DT)
    animation.plot_cbf_safety(time_axis=time_axis, cbf_values=cbf_values, save_path=os.path.join(save_dir, "mppi_tc.pdf"))
    if video:
        animation.generate_mppi_animation(history_states=history_states, rl_ref_trajs=[], mppi_sampled_trajs=video_xy, obstacles=obs, subgoals=regions, map_limit=TGPOConfig.X_LIMIT, steps_per_rl=STEPS_PER_RL, dt=DT_MPPI, save_path=os.path.join(save_dir, "mppi.mp4"), goal_windows=work_windows)


if __name__ == "__main__":
    names = [c[0] for c in TGPOConfig.CHARGERS]
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="key for global rng")
    parser.add_argument("--chargers", nargs=2, choices=names, default=None, metavar=("C1", "C2"),
                        help=f"chargers of the two charges [16, 20] s and [34, 38] s, from {', '.join(names)} (default: none, each charge in any "
                             f"charger and MPPI picks)")
    parser.add_argument("--noa", type=float, default=0.0, help="action noise: relative variance V, std sqrt(V) * (1 rad/s, 4 m/s^2) on the commanded (omega, a), clipped to the actuator limits")
    parser.add_argument("--nop", type=float, default=0.0, help="process noise: relative variance V, std sqrt(V) * (0.04 m, 0.04 m, 0.02 rad, 0.08 m/s) on (x, y, theta, v) per 0.02 s plant step")
    parser.add_argument("--ramppi", action="store_true", help="risk-aware MPPI: CVaR of the safety violation under the --noa/--nop noise")
    parser.add_argument("--video", action="store_true", help="save an MP4 of the rollout")
    args = parser.parse_args()
    run_low_level(args.seed, args.chargers, args.noa, args.nop, args.ramppi, args.video)
