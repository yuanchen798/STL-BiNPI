import sys
import os
import time
import argparse
import jax
import jax.numpy as jnp
import numpy as np
import matplotlib
from jax import lax
from functools import partial


import animation
import spec


matplotlib.use('Agg')


current_dir = os.path.dirname(os.path.abspath(__file__))

rltrain_path = os.path.join(current_dir, "RLtrain")
sys.path.insert(0, rltrain_path)
try:
    if 'config' in sys.modules: del sys.modules['config']
    from config import TGPOConfig
    from train import TGPOTrainer
    from planning.uniform import sample_uniform_times
    from planning.mcmc import metropolis_hastings_sampling
    from envs.dynamics import unicycle_step as rl_dynamics_step
    from envs.geometry import goal_margin, vehicle_xy, road_sd
    print("✅ The RLtrain module loads successfully。")
except ImportError as e:
    print(f"❌ Failed to load RLtrain: {e}")
    sys.exit(1)
finally:
    if rltrain_path in sys.path: sys.path.remove(rltrain_path)
    if 'config' in sys.modules: del sys.modules['config']

mppi_path = os.path.join(current_dir, "MPPI")
sys.path.insert(0, mppi_path)
try:
    import config as mppi_cfg
    from model import jax_dynamics as sim_dynamics_step
    from cbf_functions_rl import h_x_jax, h_parts_jax, INIT_REACH_FLAGS, GOAL_DEADLINE
    import cbf_functions
    print("✅ The MPPI module loads successfully。")
except ImportError as e:
    print(f"❌ Failed to load MPPI: {e}")
    sys.exit(1)


# the planner (RLtrain/final.msgpack) as trained: RLtrain/config.py holds its settings, the actor's mean without
# the inner tanh (MEAN_TANH) and the time allocations with consecutive goals at least MIN_GAPS apart (TIME_CONSTRAINTS)
assert not TGPOConfig.MEAN_TANH

DT_RL = TGPOConfig.DT       # 0.2s
DT_MPPI = mppi_cfg.dt       # 0.02s
STEPS_PER_RL = int(DT_RL / DT_MPPI) # 10

RL_HORIZON = 30             # 6.0s
MPPI_HORIZON = mppi_cfg.N   # 6.0s

N_SAMPLES = mppi_cfg.n_samples
R_MPPI = jnp.array(mppi_cfg.R)
# control cost u^T R u on u relative to the actuator limits (1 rad/s, 4 m/s^2): on the physical u, full acceleration cost 20 * 16 = 320
# per step against 30 for 1 m of tracking error, and MPPI lagged behind the planner's hard accelerations (it drives the 10 m legs in
# about 4 s)
U_NORM = jnp.array([mppi_cfg.MAX_OMEGA, mppi_cfg.MAX_ACCEL])
# sampling noise (std, rad/s and m/s^2): MPPI/config.py NOISE_SIGMA, or relative to the actuator limits
NOISE_SIGMA = jnp.array(mppi_cfg.NOISE_SIGMA)
Q_TRACK = jnp.diag(jnp.array([30.0, 30.0, 10.0, 0.0]))

RA_N_RISK, RA_K_RISK = 128, 50
RA_ALPHA, RA_CU, RA_B, RA_A = 0.9, 0.0, 1.0, 1e5
RA_H = 0  # CBF part in the RA risk: 0 h_full (all terms, as in the MPPI cost), 1 h_hard (no b_rl), 2 h_safe
RA_TRACK = 1  # 1: risk step cost = all state costs of the MPPI step (CBF + tracking, outer weight 1; l = q as in Yin et al.), 0: CBF part only


LOGIC_WINDOWS = jnp.array(TGPOConfig.SAMPLING_WINDOWS)
print(f"🔒 Logical decision window: \n{LOGIC_WINDOWS}")


def check_task_constants(subgoals, obs_params):
    # the funnels (MPPI/cbf_functions*.py) and the plots (animation.py) keep their own copy of the task constants
    goals = np.array(subgoals)
    assert np.allclose(np.array(obs_params), cbf_functions.VEH)
    assert np.allclose(goals[:, [0, 1, 2, 4, 5, 6, 7]], cbf_functions.GOAL_A) and np.allclose(goals[:, 8:], cbf_functions.GOAL_B)
    assert np.allclose(cbf_functions.BLOCKS, TGPOConfig.BLOCKS) and cbf_functions.MAP_SIZE == TGPOConfig.MAP_SIZE
    assert np.allclose(np.array(GOAL_DEADLINE), np.array(TGPOConfig.CUSTOM_TIME_WINDOWS)[goals[:, 3].astype(int), 1] * DT_RL)
    T = animation.TASK
    assert (T.GOAL_NAMES, T.GF, T.MAP_SIZE, T.BLOCKS, T.N_VEH) == (TGPOConfig.GOAL_NAMES, TGPOConfig.GF, TGPOConfig.MAP_SIZE, TGPOConfig.BLOCKS, TGPOConfig.N_VEH)


@jax.jit
def window_logic(aug_state, next_phys_state, time_vars, subgoals_array, obstacles_params):
    # the planner's automaton (RLtrain/envs/logic.py, hard goals) on a time window instead of the exact time: goal p is completed when
    # the robot is inside it (an F goal: inside both regions of its pair; M1-M3: inside φ9) at an RL step in [round(tau_p), end of its
    # window]; r = 2 for that step, 0 after it. chi: 1 nominal, 0 once unsafe (vehicles VEH_SAFE, map ROAD_CLEAR; latched), CHI_FAIL
    # once the window has passed without the goal (latched, p stays; r = 4 for that step, as in training)
    tau = aug_state[TGPOConfig.IDX_TAU]
    p = aug_state[TGPOConfig.IDX_P].astype(jnp.int32)
    r = aug_state[TGPOConfig.IDX_R].astype(jnp.int32)
    chi = aug_state[TGPOConfig.IDX_CHI]

    tau_next = tau + 1.0
    t_now = tau_next * DT_RL
    pos = next_phys_state[:2]

    max_p = subgoals_array.shape[0]
    g = subgoals_array[jnp.minimum(p, max_p - 1)]
    k = g[3].astype(jnp.int32)
    t_target = jnp.round(time_vars[k])
    t_end = LOGIC_WINDOWS[k, 1]
    inside = goal_margin(g, pos, t_now) >= 0.0

    open_goal = (r < 2) & (p < max_p)
    cond_finish = open_goal & (tau_next >= t_target) & (tau_next <= t_end) & inside
    fail_now = open_goal & (tau_next == jnp.floor(t_end) + 1.0)
    r_next = jnp.where(r >= 2, 0.0, jnp.where(cond_finish, 2.0, jnp.where(fail_now, 4.0, r)))
    p_next = jnp.minimum(p + (r_next == 2.0).astype(jnp.float32), max_p)

    veh_margin = jnp.sqrt(jnp.sum((pos - vehicle_xy(obstacles_params, t_now)) ** 2, axis=-1)) - TGPOConfig.VEH_SAFE
    is_safe = ((jnp.min(veh_margin) >= 0.0) & (road_sd(pos) - TGPOConfig.ROAD_CLEAR >= 0.0)).astype(jnp.float32)
    chi_next = chi * is_safe
    chi_next = jnp.where((p < max_p) & (tau_next > t_end) & ~cond_finish, jnp.minimum(chi_next, TGPOConfig.CHI_FAIL), chi_next)
    return jnp.array([tau_next, p, p_next, r_next, chi_next])


class HierarchicalController:
    def __init__(self, model_path):

        self.trainer = TGPOTrainer(scenario_name="vehicle_fandgf")
        self.trainer.load_checkpoint(model_path)
        self.actor_apply = self.trainer.actor.apply
        self.actor_params = self.trainer.actor_state.params
        self.critic_apply = self.trainer.critic.apply
        self.critic_params = self.trainer.critic_state.params
        self.subgoals = self.trainer.scenario.subgoals
        self.obs_params = self.trainer.scenario.dynamic_obs_params
        check_task_constants(self.subgoals, self.obs_params)
        self._compile_functions()

    def _compile_functions(self):
        subgoals, obs_params = self.subgoals, self.obs_params

        def predict_loop(carry, _):
            # the planner's own rollout: its dynamics (0.2 s) and its automaton (window_logic), deterministic actions tanh(mean)
            s, t_vars = carry
            mean, _ = self.actor_apply(self.actor_params, s[None], t_vars[None])
            a = jnp.tanh(mean[0])
            next_p = rl_dynamics_step(s[:4], a)
            s_next = jnp.concatenate([next_p, window_logic(s, next_p, t_vars, subgoals, obs_params)])
            return (s_next, t_vars), (next_p, a)

        def predict_fn(init_state, time_vars):
            _, (pred_traj, pred_actions) = jax.lax.scan(predict_loop, (init_state, time_vars), None, length=RL_HORIZON)
            return pred_traj, pred_actions

        self.predict_fn = jax.jit(predict_fn)

        def score_fn(params, obs, times): return self.critic_apply(params, obs, times)
        self.mcmc_score_fn = score_fn

    # the planner was trained on headings in [-pi, pi) (its dynamics wrap them, RLtrain/envs/dynamics.py), the simulated heading
    # (MPPI/model.py) is not wrapped: wrap it on the way in (no change for the network, which reads cos and sin, but for its dynamics)
    @staticmethod
    def planner_input(state):
        return state.at[..., 2].set((state[..., 2] + jnp.pi) % (2 * jnp.pi) - jnp.pi)

    def sample_initial_time(self, init_state, rng_key):
        rng_key, k_uni, k_mcmc = jax.random.split(rng_key, 3)
        init_times = sample_uniform_times(k_uni, 1, self.subgoals.shape[0])
        init_state = self.planner_input(init_state)
        if init_state.ndim == 1: init_state = init_state[None, :]
        optimized_times = metropolis_hastings_sampling(
            k_mcmc, self.mcmc_score_fn, self.critic_params, init_state, init_times
        )
        return optimized_times[0], rng_key

    def get_reference_trajectory_and_actions(self, full_state, time_vars):
        return self.predict_fn(self.planner_input(full_state), time_vars)


@jax.jit
def interpolate_to_mppi(current_phys, coarse_traj):
    t_coarse = jnp.linspace(0.0, RL_HORIZON * DT_RL, RL_HORIZON + 1)
    traj_points = jnp.concatenate([current_phys[None, :], coarse_traj], axis=0)
    # heading continuous from the current one (the planner's dynamics wrap it to [-pi, pi); interpolating across the wrap would turn the long way)
    traj_points = traj_points.at[:, 2].set(jnp.unwrap(traj_points[:, 2]))
    t_fine = jnp.linspace(DT_MPPI, MPPI_HORIZON * DT_MPPI, MPPI_HORIZON)
    def interp_dim(y_vals): return jnp.interp(t_fine, t_coarse, y_vals)
    return jax.vmap(interp_dim)(traj_points.T).T


def track_cost(state, ref, Q):
    # tracking cost with the heading error wrapped to (-pi, pi]
    e = state - ref
    e = e.at[2].set((e[2] + jnp.pi) % (2 * jnp.pi) - jnp.pi)
    return jnp.dot(e, jnp.dot(Q, e))


# Gaussian noise of --noa / --nop, fixed and the same in all scenarios: std = sqrt(V) * NOA_STD on the commanded (omega, a)
# (clipped to the actuator limits afterwards), std = sqrt(V) * dt * NOP_SCALE on the state (x, y, theta, v) after each
# plant step of dt = 0.02 s, i.e. sqrt(V) * (0.04 m, 0.04 m, 0.02 rad, 0.08 m/s)
NOA_STD = jnp.array([1.0, 4.0])              # rad/s, m/s^2
NOP_SCALE = jnp.array([2.0, 2.0, 1.0, 4.0])  # m/s, m/s, rad/s, m/s^2


def noisy_step(x, u, k_a, k_p, noa, nop):
    lim = jnp.array([mppi_cfg.MAX_OMEGA, mppi_cfg.MAX_ACCEL])
    u = jnp.clip(u + noa ** 0.5 * NOA_STD * jax.random.normal(k_a, (2,)), -lim, lim)
    return sim_dynamics_step(x, u, dt=DT_MPPI) + nop ** 0.5 * DT_MPPI * NOP_SCALE * jax.random.normal(k_p, (4,))


# three-level check on the MPPI output: level 0 h_full, 1 h_hard (no b_rl), 2 h_safe (vehicles and map);
# tier 0 U*, 1 re-weighted mean of the feasible candidates, 2 feasible candidate nearest to U*; code = 3 * level + tier, -1 keeps U*
def feasibility_filter(best_U, cand_U, cand_cost, cand_h, rollout_h):
    feas = cand_h >= 0.0
    min_cost = jnp.min(jnp.where(feas, cand_cost[:, None], jnp.inf), axis=0)
    w = jax.nn.softmax(jnp.where(feas, -(cand_cost[:, None] - min_cost) / mppi_cfg.Temperature, -jnp.inf), axis=0)
    avg_U = jnp.where(feas.any(axis=0)[:, None, None], jnp.einsum("ml,mnk->lnk", w, cand_U), best_U)
    h_check = rollout_h(jnp.concatenate([best_U[None], avg_U]))
    nearest = cand_U[jnp.argmin(jnp.where(feas, jnp.sum((cand_U - best_U) ** 2, axis=(1, 2))[:, None], jnp.inf), axis=0)]
    U, code = best_U, -1
    for l in reversed(range(3)):
        tier = jnp.where(h_check[0, l] >= 0, 0, jnp.where(h_check[1 + l, l] >= 0, 1, 2))
        ok = (h_check[0, l] >= 0) | feas[:, l].any()
        U = jnp.where(ok, jnp.stack([best_U, avg_U[l], nearest[l]])[tier], U)
        code = jnp.where(ok, 3 * l + tier, code)
    return U, code


@partial(jax.jit, static_argnames=("use_filter", "ra"))
def mppi_optimize_step(current_state, U_prev, rng_key, ref_traj, current_time, time_vars, real_reach_flags, noise_scale=1.0, weight_scale=1.0, use_filter=False, ra=False, noa=0.0, nop=0.0, U_plan=None, plan_offset=0):
    # U_plan (--cand): the planner's actions held over each RL step, as planned plan_offset MPPI steps ago

    Q_TRACK_SCALED = Q_TRACK * weight_scale

    def single_rollout_full(subkey, noise_on=1.0, U_nominal=U_prev):
        noise = jax.random.normal(subkey, (MPPI_HORIZON, 2)) * NOISE_SIGMA * noise_on
        init_carry = (0.0, current_state, current_time, real_reach_flags)

        def scan_fn_u(carry, inputs):
            cost_acc, state, t_now, sim_flags = carry
            u_nominal, noise, ref_state = inputs
            u = u_nominal + noise * noise_scale
            u = u.at[0].set(jnp.clip(u[0], -mppi_cfg.MAX_OMEGA, mppi_cfg.MAX_OMEGA))
            u = u.at[1].set(jnp.clip(u[1], -mppi_cfg.MAX_ACCEL, mppi_cfg.MAX_ACCEL))
            next_state = sim_dynamics_step(state, u, dt=DT_MPPI)
            t_next = t_now + DT_MPPI
            c_ctrl = jnp.dot(u / U_NORM, jnp.dot(R_MPPI, u / U_NORM))
            c_track = track_cost(next_state, ref_state, Q_TRACK_SCALED)
            hs, next_sim_flags = h_parts_jax(next_state, t_next, time_vars, sim_flags)
            c_cbf = 1e5 * jnp.clip(-hs[0], 0.0, jnp.inf)
            return (cost_acc + c_ctrl + c_track + c_cbf, next_state, t_next, next_sim_flags), (next_state, u, hs)

        (final_cost, _, _, _), (rollout_states, rollout_us, rollout_hs) = lax.scan(scan_fn_u, init_carry, (U_nominal, noise, ref_traj))
        return final_cost, rollout_states, rollout_us, rollout_hs.min(axis=0)

    rng_keys = jax.random.split(rng_key, N_SAMPLES)
    if use_filter:
        rng_keys = jnp.concatenate([rng_keys, rng_keys[:1]])
    noise_on = (jnp.arange(len(rng_keys)) < N_SAMPLES) * 1.0
    if U_plan is None:
        cand_cost, trajectories, cand_U, cand_h = jax.vmap(single_rollout_full)(rng_keys, noise_on)
    else:
        # --cand: three noise-free candidates appended, the current sequence and the planner's actions as planned and shifted to now
        U_shift = U_plan[jnp.minimum(jnp.arange(MPPI_HORIZON) + plan_offset, MPPI_HORIZON - 1)]
        U_nom = jnp.concatenate([jnp.broadcast_to(U_prev, (len(rng_keys),) + U_prev.shape), jnp.stack([U_prev, U_plan, U_shift])])
        cand_cost, trajectories, cand_U, cand_h = jax.vmap(single_rollout_full)(jnp.concatenate([rng_keys, rng_keys[:3]]), jnp.concatenate([noise_on, jnp.zeros(3)]), U_nom)
    if ra:
        def risk(U_m, key):
            def one(k):
                def step(carry, inp):
                    x, t, f = carry
                    u, ref, kk = inp
                    k_a, k_p = jax.random.split(kk)
                    x, t = noisy_step(x, u, k_a, k_p, noa, nop), t + DT_MPPI
                    hs, f = h_parts_jax(x, t, time_vars, f)
                    c = jnp.maximum(-hs[RA_H], 0.0)
                    if RA_TRACK:
                        c = RA_A * c + track_cost(x, ref, Q_TRACK_SCALED)
                    return (x, t, f), c
                _, l = lax.scan(step, (current_state, current_time, real_reach_flags), (U_m[:RA_K_RISK], ref_traj[:RA_K_RISK], jax.random.split(k, RA_K_RISK)))
                return l.sum()
            L = jax.vmap(one)(jax.random.split(key, RA_N_RISK))
            L = RA_B * (L - L.mean()) + L.mean()
            return lax.top_k(L, int(np.ceil((1 - RA_ALPHA) * RA_N_RISK)))[0].mean()
        cvar = jax.vmap(risk)(cand_U, jax.random.split(jax.random.fold_in(rng_key, 2), len(cand_U)))
        cand_cost = cand_cost + (1.0 if RA_TRACK else RA_A) * cvar * (cvar > RA_CU)
    costs, sequences = cand_cost[:N_SAMPLES], cand_U[:N_SAMPLES]
    if U_plan is not None:
        costs, sequences = jnp.concatenate([costs, cand_cost[-3:]]), jnp.concatenate([sequences, cand_U[-3:]])

    min_cost = jnp.min(costs)
    weights = jax.nn.softmax(-1.0 * (costs - min_cost) / mppi_cfg.Temperature)
    best_U = jnp.sum(weights[:, None, None] * sequences, axis=0)
    level = -1
    if use_filter:
        rollout_h = jax.vmap(lambda U: single_rollout_full(rng_key, 0.0, U)[3])
        best_U, level = feasibility_filter(best_U, cand_U, cand_cost, cand_h, rollout_h)
    next_U = jnp.roll(best_U, shift=-1, axis=0).at[-1].set(best_U[-2])

    return best_U[0], next_U, trajectories, level


def initial_state(seed):
    # start state of a seed (as mppi.py): the bottom-left corner of the ring, heading along the bottom road, v = 1
    rng = jax.random.PRNGKey(seed)
    rng, k_init, k_mcmc = jax.random.split(rng, 3)
    k_x, k_y, k_theta = jax.random.split(k_init, 3)
    start_x = jax.random.uniform(k_x, minval=TGPOConfig.START_X[0], maxval=TGPOConfig.START_X[1])
    start_y = jax.random.uniform(k_y, minval=TGPOConfig.START_Y[0], maxval=TGPOConfig.START_Y[1])
    start_theta = jax.random.uniform(k_theta, minval=TGPOConfig.START_THETA[0], maxval=TGPOConfig.START_THETA[1])
    return jnp.array([start_x, start_y, start_theta, 1.0]), rng, k_mcmc


class ReachLog:
    # progress for the console: goal p counts when the robot is inside it (spec.goal_margin_t) at a plant step within its window
    def __init__(self, subgoals):
        self.goals, self.p = np.array(subgoals), 0
        self.win = np.array(TGPOConfig.CUSTOM_TIME_WINDOWS)[self.goals[:, 3].astype(int)] * STEPS_PER_RL

    def update(self, pos, k):
        if self.p < len(self.goals) and self.win[self.p, 0] <= k <= self.win[self.p, 1] and spec.goal_margin_t(np.asarray(pos)[None], self.goals[self.p], k * DT_MPPI)[0] >= 0:
            print(f"✨ [Reach] {TGPOConfig.GOAL_NAMES[self.p]}: goal {self.p} -> {self.p + 1} at T={k * DT_MPPI:.2f}s")
            self.p += 1
            if self.p == len(self.goals):
                print(f"🎉 The task is completed at T={k * DT_MPPI:.2f}s!")


def sync_reach_flags(flags, curr_full, next_logic):
    # the funnels follow the planner's automaton: a subgoal that window_logic completed is done for MPPI too (its funnels released),
    # whatever the funnels' own, stricter check (inside r - 0.06 after t_rl, MPPI/cbf_functions_rl.py) says. Without it a visit of
    # phi9 inside 0.5 m but not 0.44 m left M3's deadline funnel (55.8 s) on, and MPPI pulled the robot back to the centre on the way
    # to F4
    p, p_next = int(curr_full[6]), int(next_logic[2])
    return flags.at[p:p_next].set(1.0) if p_next > p else flags


def logic_events(curr_full, next_logic, t_now):
    curr_p, next_p = int(curr_full[6]), int(next_logic[2])
    if next_p != curr_p:
        print(f"🔁 [Switch] Goal {curr_p} -> {next_p} at T={t_now:.2f}s")
    if float(next_logic[4]) == TGPOConfig.CHI_FAIL and float(curr_full[8]) != TGPOConfig.CHI_FAIL:
        print(f"⛔ [Fail] {TGPOConfig.GOAL_NAMES[curr_p]}: window passed without it at T={t_now:.2f}s")
    if float(next_logic[4]) < float(curr_full[8]) and float(next_logic[4]) == 0.0:
        print(f"⚠️ [Unsafe] vehicles / map margin of the planner's automaton violated at T={t_now:.2f}s")


def evaluate(traj, subgoals, obs_params):
    """specification (spec.py) on the 0.2 s samples; goal times: F goals the first entry into their lens within the window (0.02 s),
    M1-M3 the visits the GF term uses (spec.gf_events: the latest one in each window, 0.2 s samples)"""
    goals, obs, k = np.array(subgoals), np.array(obs_params), np.arange(len(traj))
    stl_traj = traj[:len(traj) - 1:STEPS_PER_RL]
    goal_times = []
    for i, g in enumerate(goals):
        lo, hi = TGPOConfig.CUSTOM_TIME_WINDOWS[int(g[3])]
        hit = (spec.goal_margin(traj[:, :2], g, DT_MPPI) >= 0) & (k >= lo * STEPS_PER_RL) & (k <= hi * STEPS_PER_RL)
        goal_times.append(round(float(k[hit][0] * DT_MPPI), 2) if hit.any() and i not in TGPOConfig.GF["visits"] else None)
    stl_robustness, rho_parts = spec.robustness(stl_traj[:, :2], obs, goals, TGPOConfig, DT_RL)
    gf = spec.gf_events(stl_traj[:, :2], goals, TGPOConfig, DT_RL)
    for j, v in zip(TGPOConfig.GF["visits"], gf["visits"]):
        goal_times[j] = v
    return stl_traj, stl_robustness, rho_parts, gf, goal_times


def run_final_merged_ref_virtual(seed, use_filter, noa=0.0, nop=0.0, ra=False, video=False, cand=False):

    save_dir = os.path.join(current_dir, "results")
    os.makedirs(save_dir, exist_ok=True)
    print(f"📂 The visualization results are saved to: {save_dir}")

    SIM_DURATION = TGPOConfig.TIME_SCALE * DT_RL
    TOTAL_STEPS = int(round(SIM_DURATION / DT_MPPI))

    print(f"\n{'='*60}")
    print(f"🚀 Guided MPPI Simulation (vehicle F and GF)")
    print(f"{'='*60}")

    model_path = os.path.join(current_dir, "RLtrain/final.msgpack")
    if not os.path.exists(model_path):
        raise FileNotFoundError(model_path)
    controller = HierarchicalController(model_path)

    curr_phys, rng, k_mcmc = initial_state(seed)
    init_phys = curr_phys
    k_noise = jax.random.fold_in(jax.random.PRNGKey(seed), 1)
    print(f"Noise (relative variance): action {noa}, process {nop} | RA-MPPI: {ra} (N={RA_N_RISK}, K={RA_K_RISK}, alpha={RA_ALPHA}, A={RA_A:g}, Cu={RA_CU}, B={RA_B}, h={('full', 'hard', 'safe')[RA_H]}, track={RA_TRACK}) | noise-free candidates (--cand): {cand}")
    print(f"   [Init] x={float(curr_phys[0]):.4f}, y={float(curr_phys[1]):.4f}, theta={float(curr_phys[2]):.4f}, v=1.0")

    curr_full = jnp.concatenate([curr_phys, jnp.array([0., 0., 0., 0., 1.])])
    time_vars, _ = controller.sample_initial_time(curr_full, k_mcmc)
    print(f"🔒 RL Plan: {time_vars} (s: {np.round(np.asarray(time_vars) * DT_RL, 2).tolist()})")

    curr_real_flags = INIT_REACH_FLAGS

    print("\n⚡ [Init] ZOH: Initializing the U_mppi with RL action sequences...")
    current_coarse_ref, coarse_actions = controller.get_reference_trajectory_and_actions(curr_full, time_vars)
    fine_ref = interpolate_to_mppi(curr_phys, current_coarse_ref)
    action_scale = jnp.array([mppi_cfg.MAX_OMEGA, mppi_cfg.MAX_ACCEL])
    plan_actions = lambda a: jnp.repeat(a * action_scale, STEPS_PER_RL, axis=0)[:MPPI_HORIZON] if cand else None   # --cand candidates
    U_plan = plan_actions(coarse_actions)
    U_mppi = jnp.repeat(coarse_actions * action_scale, STEPS_PER_RL, axis=0)[:MPPI_HORIZON]

    print("\n🔥 [Init] Warm-up: Focused warm-up is underway (Low Noise, High Weight)...")
    for w in range(5):
        rng, k_mppi = jax.random.split(rng)
        _, U_mppi, _, _ = mppi_optimize_step(curr_phys, U_mppi, k_mppi, fine_ref, 0.0, time_vars, curr_real_flags, noise_scale=0.1, weight_scale=10.0)
    print(f"✅ Warm-up completed.")

    log_pos, log_cbf, log_act = [], [], []
    all_ref_trajs, all_mppi_samples = [], []
    latencies, levels = [], []
    task_completed_flag = False
    reach = ReachLog(controller.subgoals)

    print(f"\n⚡ Running Simulation ({SIM_DURATION}s)...")
    total_sim_start = time.perf_counter()
    for step in range(TOTAL_STEPS):
        loop_start = time.perf_counter()
        t_now = step * DT_MPPI
        rng, k_mppi = jax.random.split(rng)

        # --- A. RL reference (5 Hz) ---
        if step % STEPS_PER_RL == 0:
            current_coarse_ref, coarse_actions = controller.get_reference_trajectory_and_actions(curr_full, time_vars)
            U_plan = plan_actions(coarse_actions)
            all_ref_trajs.append(np.array(current_coarse_ref[:, :2]))
        fine_ref = interpolate_to_mppi(curr_phys, current_coarse_ref)

        # --- B. MPPI control (50 Hz) ---
        action, U_mppi, mppi_trajs_jax, level = mppi_optimize_step(curr_phys, U_mppi, k_mppi, fine_ref, t_now, time_vars, curr_real_flags, use_filter=use_filter, ra=ra, noa=noa, nop=nop, U_plan=U_plan, plan_offset=step % STEPS_PER_RL)

        # --- C. Physics update ---
        log_act.append(action)
        if noa or nop:
            k_noise, k_a, k_p = jax.random.split(k_noise, 3)
            next_phys = noisy_step(curr_phys, action, k_a, k_p, noa, nop)
        else:
            next_phys = sim_dynamics_step(curr_phys, action, dt=DT_MPPI)
        h_val_for_log, curr_real_flags = h_x_jax(next_phys, t_now + DT_MPPI, time_vars, curr_real_flags)

        if (step + 1) % STEPS_PER_RL == 0:
            next_logic = window_logic(curr_full, next_phys, time_vars, controller.subgoals, controller.obs_params)
            logic_events(curr_full, next_logic, t_now + DT_MPPI)
            curr_real_flags = sync_reach_flags(curr_real_flags, curr_full, next_logic)
            if int(next_logic[2]) >= controller.subgoals.shape[0] and not task_completed_flag:
                print(f"🔁 [Switch] All goals completed at T={t_now + DT_MPPI:.2f}s")
                task_completed_flag = True
        else:
            next_logic = curr_full[4:]

        curr_full = jnp.concatenate([next_phys, next_logic])
        curr_phys = next_phys
        curr_full.block_until_ready()
        latencies.append(time.perf_counter() - loop_start)
        levels.append(level)
        if video:
            all_mppi_samples.append(np.asarray(mppi_trajs_jax[:20, ::5, :2]))
        log_pos.append(curr_phys)
        log_cbf.append(h_val_for_log)
        reach.update(curr_phys[:2], step + 1)

        if step % 50 == 0:
            valid_lats = latencies[1:] if len(latencies) > 1 else latencies
            freq = 1.0 / np.mean(valid_lats) if len(valid_lats) > 0 else 0.0
            status = "DONE" if task_completed_flag else f"G{int(curr_full[6])}"
            print(f"Step {step:04d} | Status={status} | Hz={freq:.1f}")

    total_wall_time = time.perf_counter() - total_sim_start
    total_compute_time = np.sum(latencies[STEPS_PER_RL:])
    avg_latency = np.mean(latencies[STEPS_PER_RL:])
    traj = np.array([init_phys] + log_pos)
    stl_traj, stl_robustness, rho_parts, gf, goal_times = evaluate(traj, controller.subgoals, controller.obs_params)
    success = stl_robustness > 0
    du = np.diff(np.array(jnp.stack(log_act)), axis=0) / np.array([mppi_cfg.MAX_OMEGA, mppi_cfg.MAX_ACCEL])
    du = np.concatenate([du, np.linalg.norm(du, axis=1, keepdims=True)], axis=1)
    du_rms, du_max = np.sqrt(np.mean(du ** 2, axis=0)), np.max(np.abs(du), axis=0)

    print(f"\n{'='*40}")
    print(f"⏱️  Total Time Spent Report")
    print(f"{'='*40}")
    print(f"Total steps                       : {TOTAL_STEPS}")
    print(f"Total Wall Time (Wall Time)       : {total_wall_time:.4f} s")
    print(f"Total Compute Time (Compute)      : {total_compute_time:.4f} s")
    print(f"Average Latency (Per Step)        : {avg_latency*1000:.2f} ms")
    print(f"Real-time Factor (RTF)            : {total_wall_time / SIM_DURATION:.2f}x")
    print(f"Average Frame Rate (FPS)          : {1.0 / avg_latency:.2f} Hz")
    print(f"STL Robustness                    : {stl_robustness:.4f}")
    print(f"Success                           : {success}")
    print(f"Goal-Reaching Time [s]            : {goal_times}")
    print(f"Robustness terms                  : {', '.join(f'{n} {v:+.3f}' for n, v in rho_parts.items())}")
    print(f"GF witness [s]                    : {', '.join(f'{n} {v}' for n, v in gf.items() if n != 'value')}")
    print(f"Control Increment RMS [w, a, norm]: {np.round(du_rms, 4)}, max {np.round(du_max, 4)}")
    if use_filter:
        names = ["full-U*", "full-avg", "full-nearest", "hard-U*", "hard-avg", "hard-nearest", "safe-U*", "safe-avg", "safe-nearest", "keep-U*"]
        codes, counts = np.unique(np.array(levels), return_counts=True)
        print("Filter Selections                 : " + ", ".join(f"{names[c]}={n}" for c, n in zip(codes, counts)))
    print(f"{'='*40}\n")

    history_states = np.array(log_pos)
    cbf_values = np.array(log_cbf)
    time_axis = np.linspace(0, len(cbf_values)*DT_MPPI, len(cbf_values))
    goal_windows = np.array(TGPOConfig.CUSTOM_TIME_WINDOWS)[np.array(controller.subgoals)[:, 3].astype(int)] * TGPOConfig.DT
    animation.plot_static_trajectory(history_states=history_states, rl_ref_trajs=all_ref_trajs, obstacles=controller.obs_params, subgoals=controller.subgoals, map_limit=TGPOConfig.X_LIMIT, save_path=os.path.join(save_dir, "rlmppi_tt.pdf"), goal_windows=goal_windows, stl_traj=stl_traj, stl_dt=TGPOConfig.DT)
    animation.plot_cbf_safety(time_axis=time_axis, cbf_values=cbf_values, save_path=os.path.join(save_dir, "rlmppi_tc.pdf"))
    if video:
        animation.generate_mppi_animation(history_states=history_states, rl_ref_trajs=all_ref_trajs, mppi_sampled_trajs=all_mppi_samples, obstacles=controller.obs_params, subgoals=controller.subgoals, map_limit=TGPOConfig.X_LIMIT, steps_per_rl=STEPS_PER_RL, dt=DT_MPPI, save_path=os.path.join(save_dir, "rlmppi.mp4"), goal_windows=goal_windows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="key for global rng")
    parser.add_argument("--filter", action="store_true", help="three-level feasibility check on the MPPI output")
    parser.add_argument("--noa", type=float, default=0.0, help="action noise: relative variance V, std sqrt(V) * (1 rad/s, 4 m/s^2) on the commanded (omega, a), clipped to the actuator limits")
    parser.add_argument("--nop", type=float, default=0.0, help="process noise: relative variance V, std sqrt(V) * (0.04 m, 0.04 m, 0.02 rad, 0.08 m/s) on (x, y, theta, v) per 0.02 s plant step")
    parser.add_argument("--ramppi", action="store_true", help="risk-aware MPPI: CVaR of the safety violation under the --noa/--nop noise")
    parser.add_argument("--video", action="store_true", help="save an MP4 of the rollout")
    parser.add_argument("--cand", action="store_true", help="MPPI also weighs three noise-free candidates: its current sequence and the planner's actions as planned and shifted to now")
    args = parser.parse_args()
    run_final_merged_ref_virtual(args.seed, args.filter, args.noa, args.nop, args.ramppi, args.video, args.cand)
