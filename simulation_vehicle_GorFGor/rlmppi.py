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
    from train_log import TGPOTrainer
    from planning.uniform import sample_uniform_times
    from planning.mcmc import metropolis_hastings_sampling
    from envs.dynamics import unicycle_step as rl_dynamics_step
    from envs.geometry import goal_margin, region_dists, vehicle_xy, road_sd, N_REG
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
    from cbf_functions_rl import h_x_jax, h_parts_jax, N_GOALS, HOLD_S
    import cbf_functions
    from cbf_functions import REGION_XY
    print("✅ The MPPI module loads successfully。")
except ImportError as e:
    print(f"❌ Failed to load MPPI: {e}")
    sys.exit(1)


# the planner (RLtrain/final.msgpack) as trained: RLtrain/config.py holds its settings, the actor's mean without the inner tanh
# (MEAN_TANH), the holds of HOLD_STEPS, the time allocations with consecutive goals at least MIN_GAPS apart (TIME_CONSTRAINTS)
assert not TGPOConfig.MEAN_TANH

DT_RL = TGPOConfig.DT       # 0.2s
DT_MPPI = mppi_cfg.dt       # 0.02s
STEPS_PER_RL = int(DT_RL / DT_MPPI) # 10

RL_HORIZON = 30             # 6.0s
MPPI_HORIZON = mppi_cfg.N   # 6.0s

N_SAMPLES = mppi_cfg.n_samples
R_MPPI = jnp.array(mppi_cfg.R)
# control cost u^T R u on u relative to the actuator limits (1 rad/s, 4 m/s^2), as simulation_vehicle_FandGF
U_NORM = jnp.array([mppi_cfg.MAX_OMEGA, mppi_cfg.MAX_ACCEL])
NOISE_SIGMA = jnp.array(mppi_cfg.NOISE_SIGMA)
Q_TRACK = jnp.diag(jnp.array([30.0, 30.0, 10.0, 0.0]))

RA_N_RISK, RA_K_RISK = 128, 50
RA_ALPHA, RA_CU, RA_B, RA_A = 0.9, 0.0, 1.0, 1e5
RA_H = 0  # CBF part in the RA risk: 0 h_full (all terms, as in the MPPI cost), 1 h_hard (no b_rl), 2 h_safe
RA_TRACK = 1  # 1: risk step cost = all state costs of the MPPI step (CBF + tracking, outer weight 1; l = q as in Yin et al.), 0: CBF part only


LOGIC_WINDOWS = jnp.array(TGPOConfig.SAMPLING_WINDOWS)
HOLD = float(TGPOConfig.HOLD_STEPS)
# upper bounds tau_k - tau_i <= c of TIME_CONSTRAINTS: the start deadline of goal k is also at most the actual start of goal i plus c
# (none in this task: only the MIN_GAPS lower bounds; the deadlines are the window ends, a G term's fixed time, an FG term's last start)
UPPER = [(max(w, key=w.get), min(w, key=w.get), hi) for w, lo, hi in TGPOConfig.TIME_CONSTRAINTS if len(w) == 2 and sorted(w.values()) == [-1, 1] and hi < float("inf")]
REGION_NAMES = [r[0] for r in TGPOConfig.REGIONS]
print(f"🔒 Logical decision window: \n{LOGIC_WINDOWS}\n   start deadlines also: {[f'tau_{k} <= tau_{i} + {c:g}' for k, i, c in UPPER]}")


def start_deadline(k, time_vars):
    # the latest RL step at which goal k's hold may start: the end of its window, and the upper bounds on it from goals before it
    # (their tau is the actual start once started)
    dead = LOGIC_WINDOWS[k, 1]
    for kk, i, c in UPPER:
        dead = jnp.where(k == kk, jnp.minimum(dead, jnp.round(time_vars[i]) + c), dead)
    return dead


def check_task_constants(subgoals, obs_params):
    # the funnels (MPPI/cbf_functions*.py) and the plots (animation.py) keep their own copy of the task constants
    goals = np.array(subgoals)
    C = cbf_functions
    assert np.allclose(np.array(obs_params), C.VEH)
    assert np.allclose(C.BLOCKS, TGPOConfig.BLOCKS) and C.MAP_SIZE == TGPOConfig.MAP_SIZE and C.ROAD_CLEAR == TGPOConfig.ROAD_CLEAR
    assert {n: (x, y) for n, x, y in TGPOConfig.REGIONS} == C.REGIONS and C.R_DISC == TGPOConfig.R_REGION
    assert np.isclose(HOLD_S, HOLD * DT_RL) and N_GOALS == len(goals) == len(TGPOConfig.TASKS)
    for k, t in enumerate(TGPOConfig.TASKS):    # subgoal k = term k, its disjunction mask
        assert [REGION_NAMES[j] for j in np.flatnonzero(goals[k, 4:4 + N_REG] > 0.5)] == sorted(t[2], key=REGION_NAMES.index)
    T = animation.TASK
    assert (T.REGIONS, T.R_REGION, T.TASKS, T.HOLD, T.MAP_SIZE, T.BLOCKS, T.N_VEH) == (
        TGPOConfig.REGIONS, TGPOConfig.R_REGION, TGPOConfig.TASKS, TGPOConfig.HOLD, TGPOConfig.MAP_SIZE, TGPOConfig.BLOCKS, TGPOConfig.N_VEH)


@jax.jit
def window_logic(aug_state, next_phys_state, time_vars, subgoals_array, obstacles_params):
    """the planner's automaton (RLtrain/envs/logic.py, hard goals) with a start window instead of the exact start: goal p's hold may
    start at an RL step in [round(tau_p), its start deadline] (start_deadline) when the robot is inside a region of its
    disjunction; tau_p is then set to that step (the planner, trained with holds that start exactly at tau, sees the actual start; the
    later deadlines use it). r = 1 while it holds, r = 2 for the step at tau_p + HOLD_STEPS still inside (p moves on), 0 after it.
    Left early: back to waiting (r = 0) while the start deadline has not passed (a new start), else failed. chi: 1 nominal, 0 once
    unsafe (latched), CHI_FAIL once the hold failed or the deadline passed without a start (latched, p stays; r = 4 for that step).
    Returns the logic part [tau, p_prev, p, r, chi] and the time variables"""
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
    dead = start_deadline(k, time_vars)
    inside = goal_margin(g, pos) >= 0.0

    active = p < max_p
    waiting = active & (r == 0)
    holding = active & (r == 1)
    start = waiting & (tau_next >= t_target) & (tau_next <= dead) & inside
    finish = holding & inside & (tau_next >= t_target + HOLD)
    broken = holding & ~inside
    restart = broken & (tau_next <= dead)
    fail_now = (broken & ~restart) | (waiting & (tau_next == jnp.floor(dead) + 1.0))
    r_next = jnp.where(r >= 2, 0.0, jnp.where(finish, 2.0, jnp.where(fail_now, 4.0, jnp.where(start, 1.0, jnp.where(restart, 0.0, r.astype(jnp.float32))))))
    p_next = jnp.minimum(p + (r_next == 2.0).astype(jnp.float32), max_p)
    time_vars = jnp.where(start, time_vars.at[k].set(tau_next), time_vars)

    veh_margin = jnp.sqrt(jnp.sum((pos - vehicle_xy(obstacles_params, t_now)) ** 2, axis=-1)) - TGPOConfig.VEH_SAFE
    is_safe = ((jnp.min(veh_margin) >= 0.0) & (road_sd(pos) - TGPOConfig.ROAD_CLEAR >= 0.0)).astype(jnp.float32)
    chi_next = chi * is_safe
    chi_next = jnp.where(active & (tau_next > dead) & (r_next != 1.0) & (r_next != 2.0), jnp.minimum(chi_next, TGPOConfig.CHI_FAIL), chi_next)
    return jnp.array([tau_next, p, p_next, r_next, chi_next]), time_vars


class HierarchicalController:
    def __init__(self, model_path):

        self.trainer = TGPOTrainer(scenario_name="vehicle_gorfgor")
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
            # the planner's own rollout: its dynamics (0.2 s) and its automaton (window_logic, with its time-variable updates),
            # deterministic actions tanh(mean)
            s, t_vars = carry
            mean, _ = self.actor_apply(self.actor_params, s[None], t_vars[None])
            a = jnp.tanh(mean[0])
            next_p = rl_dynamics_step(s[:4], a)
            logic, t_vars = window_logic(s, next_p, t_vars, subgoals, obs_params)
            s_next = jnp.concatenate([next_p, logic])
            return (s_next, t_vars), (next_p, a, s_next)

        def predict_fn(init_state, time_vars):
            _, (pred_traj, pred_actions, pred_full) = jax.lax.scan(predict_loop, (init_state, time_vars), None, length=RL_HORIZON)
            return pred_traj, pred_actions, pred_full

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


class RegionChoice:
    """the region of each goal for the funnels (MPPI/cbf_functions_rl.py), every RL step from the planner's reference (as
    simulation_vehicle_GFGorG's ChargerChoice, for every goal: all terms are disjunctions): the region of the goal's disjunction in
    which the reference starts that goal's hold (its automaton r = 1 at p = k); if it does not within the reference (6 s), the region
    of the goal's reward set (subgoal mask: its disjunction, or the filtered set) nearest to the reference at the goal's planned start
    (or at the reference's end). Locked once the hold has started (the region the robot is in). The changes are logged"""

    def __init__(self, subgoals):
        sg = np.asarray(subgoals)
        self.goals = list(range(len(sg)))
        self.disj = {k: sg[k, 4:4 + N_REG] > 0.5 for k in self.goals}
        self.mask = {k: sg[k, 4 + N_REG:4 + 2 * N_REG] > 0.5 for k in self.goals}
        self.choice = {k: int(np.flatnonzero(self.mask[k])[0]) for k in self.goals}
        self.locked = {k: False for k in self.goals}
        self.events = []

    def nearest(self, k, pos, mask):
        return int(np.argmin(np.where(mask, np.asarray(region_dists(jnp.asarray(pos))), np.inf)))

    def update(self, curr_full, time_vars, ref_full, t_now):
        p, r, tau = int(curr_full[6]), int(curr_full[7]), int(round(float(curr_full[4])))
        ref = np.asarray(ref_full)
        for k in self.goals:
            if self.locked[k] or p > k:
                continue
            if p == k and r == 1:
                c, why = self.nearest(k, curr_full[:2], self.disj[k]), "hold started"
                self.locked[k] = True
            else:
                j = np.flatnonzero((ref[:, 6] == k) & (ref[:, 7] == 1))
                if len(j):
                    c, why = self.nearest(k, ref[j[0], :2], self.disj[k]), "reference starts the hold there"
                else:
                    i = int(np.clip(round(float(time_vars[k])) - tau - 1, 0, len(ref) - 1))
                    c, why = self.nearest(k, ref[i, :2], self.mask[k]), "reward set, nearest to the reference"
            if c != self.choice[k] or (why == "hold started"):
                self.events.append([round(t_now, 2), TGPOConfig.GOAL_NAMES[k], REGION_NAMES[c], why])
                if c != self.choice[k]:
                    print(f"📍 [Region] {TGPOConfig.GOAL_NAMES[k]}: {REGION_NAMES[self.choice[k]]} -> {REGION_NAMES[c]} at T={t_now:.2f}s ({why})")
                else:
                    print(f"📍 [Region] {TGPOConfig.GOAL_NAMES[k]}: {REGION_NAMES[c]} locked at T={t_now:.2f}s")
            self.choice[k] = c

    def plan(self, subgoals, time_vars):
        # funnel plan (N_GOALS, 3): disc centre and start deadline [s] per goal
        xy = np.asarray(REGION_XY)[[self.choice[k] for k in self.goals]]
        dead = np.array([float(start_deadline(k, time_vars)) for k in self.goals]) * DT_RL
        return jnp.asarray(np.concatenate([xy, dead[:, None]], axis=1), dtype=jnp.float32)

    def summary(self):
        return {"final": {TGPOConfig.GOAL_NAMES[k]: REGION_NAMES[self.choice[k]] for k in self.goals},
                "locked": {TGPOConfig.GOAL_NAMES[k]: self.locked[k] for k in self.goals}, "changes": self.events}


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
def mppi_optimize_step(current_state, U_prev, rng_key, ref_traj, current_time, time_vars, plan, noise_scale=1.0, weight_scale=1.0, use_filter=False, ra=False, noa=0.0, nop=0.0, U_plan=None, plan_offset=0):
    # U_plan (--cand): the planner's actions held over each RL step, as planned plan_offset MPPI steps ago

    Q_TRACK_SCALED = Q_TRACK * weight_scale

    def single_rollout_full(subkey, noise_on=1.0, U_nominal=U_prev):
        noise = jax.random.normal(subkey, (MPPI_HORIZON, 2)) * NOISE_SIGMA * noise_on
        init_carry = (0.0, current_state, current_time, plan)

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
                _, l = lax.scan(step, (current_state, current_time, plan), (U_m[:RA_K_RISK], ref_traj[:RA_K_RISK], jax.random.split(k, RA_K_RISK)))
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


def logic_events(curr_full, next_logic, t_now):
    names = TGPOConfig.GOAL_NAMES
    curr_p, next_p, r0, r1 = int(curr_full[6]), int(next_logic[2]), int(curr_full[7]), int(next_logic[3])
    if r0 == 0 and r1 == 1:
        print(f"⏳ [Hold] {names[curr_p]} started at T={t_now:.2f}s")
    if r0 == 1 and r1 == 0:
        print(f"↩️ [Hold] {names[curr_p]} left early at T={t_now:.2f}s, waiting for a new start")
    if next_p != curr_p:
        print(f"✨ [Hold] {names[curr_p]} completed: goal {curr_p} -> {next_p} at T={t_now:.2f}s" + (" | 🎉 all goals done" if next_p == len(names) else ""))
    if float(next_logic[4]) == TGPOConfig.CHI_FAIL and float(curr_full[8]) != TGPOConfig.CHI_FAIL:
        print(f"⛔ [Fail] {names[curr_p]}: hold failed or its start deadline passed at T={t_now:.2f}s")
    if float(next_logic[4]) < float(curr_full[8]) and float(next_logic[4]) == 0.0:
        print(f"⚠️ [Unsafe] vehicles / map margin of the planner's automaton violated at T={t_now:.2f}s")


def evaluate(traj, obs_params):
    """specification (spec.py) on the 0.2 s samples; per term the region it used (spec.term_events), the route; goal times
    (spec.goal_times): G the arrival in its region, FG the first sample inside the charger"""
    stl_traj = traj[:len(traj) - 1:STEPS_PER_RL]
    p, obs = stl_traj[:, :2], np.asarray(obs_params)
    stl_robustness, rho_parts = spec.robustness(p, obs, TGPOConfig, DT_RL)
    terms = spec.term_events(p, TGPOConfig, DT_RL)
    goal_times = spec.goal_times(terms, TGPOConfig)
    route = [terms[t[0]]["region"] for t in TGPOConfig.TASKS]
    return stl_traj, stl_robustness, rho_parts, terms, route, goal_times


def report(stl_robustness, rho_parts, terms, route, goal_times, chooser):
    print(f"STL Robustness                    : {stl_robustness:.4f}")
    print(f"Success                           : {stl_robustness > 0}")
    print(f"Route (region per term)           : {' -> '.join(f'{t[0]} {r}' for t, r in zip(TGPOConfig.TASKS, route))}")
    print(f"Goal times [s]                    : {', '.join(f'{t[0]} {g}' for t, g in zip(TGPOConfig.TASKS, goal_times))}")
    print(f"Robustness terms                  : {', '.join(f'{n} {v:+.3f}' for n, v in rho_parts.items())}")
    if chooser is not None:
        print(f"Regions of the funnels            : {chooser.summary()['final']}")


def run_final_merged_ref_virtual(seed, use_filter, noa=0.0, nop=0.0, ra=False, video=False, cand=False):

    save_dir = os.path.join(current_dir, "results")
    os.makedirs(save_dir, exist_ok=True)
    print(f"📂 The visualization results are saved to: {save_dir}")

    SIM_DURATION = TGPOConfig.TIME_SCALE * DT_RL
    TOTAL_STEPS = int(round(SIM_DURATION / DT_MPPI))

    print(f"\n{'='*60}")
    print(f"🚀 Guided MPPI Simulation (vehicle G(or) and F G(or), charging)")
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
    planned_tv = time_vars
    print(f"🔒 RL Plan: {time_vars} (s: {np.round(np.asarray(time_vars) * DT_RL, 2).tolist()})")

    chooser = RegionChoice(controller.subgoals)
    print("\n⚡ [Init] ZOH: Initializing the U_mppi with RL action sequences...")
    current_coarse_ref, coarse_actions, ref_full = controller.get_reference_trajectory_and_actions(curr_full, time_vars)
    chooser.update(curr_full, time_vars, ref_full, 0.0)
    plan = chooser.plan(controller.subgoals, time_vars)
    fine_ref = interpolate_to_mppi(curr_phys, current_coarse_ref)
    action_scale = jnp.array([mppi_cfg.MAX_OMEGA, mppi_cfg.MAX_ACCEL])
    plan_actions = lambda a: jnp.repeat(a * action_scale, STEPS_PER_RL, axis=0)[:MPPI_HORIZON] if cand else None   # --cand candidates
    U_plan = plan_actions(coarse_actions)
    U_mppi = jnp.repeat(coarse_actions * action_scale, STEPS_PER_RL, axis=0)[:MPPI_HORIZON]

    print("\n🔥 [Init] Warm-up: Focused warm-up is underway (Low Noise, High Weight)...")
    for w in range(5):
        rng, k_mppi = jax.random.split(rng)
        _, U_mppi, _, _ = mppi_optimize_step(curr_phys, U_mppi, k_mppi, fine_ref, 0.0, time_vars, plan, noise_scale=0.1, weight_scale=10.0)
    print(f"✅ Warm-up completed.")

    log_pos, log_cbf, log_act = [], [], []
    all_ref_trajs, all_mppi_samples = [], []
    latencies, levels = [], []
    task_completed_flag = False

    print(f"\n⚡ Running Simulation ({SIM_DURATION}s)...")
    total_sim_start = time.perf_counter()
    for step in range(TOTAL_STEPS):
        loop_start = time.perf_counter()
        t_now = step * DT_MPPI
        rng, k_mppi = jax.random.split(rng)

        # --- A. RL reference (5 Hz), regions and funnel plan ---
        if step % STEPS_PER_RL == 0:
            current_coarse_ref, coarse_actions, ref_full = controller.get_reference_trajectory_and_actions(curr_full, time_vars)
            chooser.update(curr_full, time_vars, ref_full, t_now)
            plan = chooser.plan(controller.subgoals, time_vars)
            U_plan = plan_actions(coarse_actions)
            all_ref_trajs.append(np.array(current_coarse_ref[:, :2]))
        fine_ref = interpolate_to_mppi(curr_phys, current_coarse_ref)

        # --- B. MPPI control (50 Hz) ---
        action, U_mppi, mppi_trajs_jax, level = mppi_optimize_step(curr_phys, U_mppi, k_mppi, fine_ref, t_now, time_vars, plan, use_filter=use_filter, ra=ra, noa=noa, nop=nop, U_plan=U_plan, plan_offset=step % STEPS_PER_RL)

        # --- C. Physics update ---
        log_act.append(action)
        if noa or nop:
            k_noise, k_a, k_p = jax.random.split(k_noise, 3)
            next_phys = noisy_step(curr_phys, action, k_a, k_p, noa, nop)
        else:
            next_phys = sim_dynamics_step(curr_phys, action, dt=DT_MPPI)
        h_val_for_log, _ = h_x_jax(next_phys, t_now + DT_MPPI, time_vars, plan)

        if (step + 1) % STEPS_PER_RL == 0:
            next_logic, time_vars = window_logic(curr_full, next_phys, time_vars, controller.subgoals, controller.obs_params)
            logic_events(curr_full, next_logic, t_now + DT_MPPI)
            if int(next_logic[2]) >= controller.subgoals.shape[0] and not task_completed_flag:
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

        if step % 50 == 0:
            valid_lats = latencies[1:] if len(latencies) > 1 else latencies
            freq = 1.0 / np.mean(valid_lats) if len(valid_lats) > 0 else 0.0
            status = "DONE" if task_completed_flag else f"G{int(curr_full[6])}"
            print(f"Step {step:04d} | Status={status} | Hz={freq:.1f}")

    total_wall_time = time.perf_counter() - total_sim_start
    total_compute_time = np.sum(latencies[STEPS_PER_RL:])
    avg_latency = np.mean(latencies[STEPS_PER_RL:])
    traj = np.array([init_phys] + log_pos)
    stl_traj, stl_robustness, rho_parts, terms, route, goal_times = evaluate(traj, controller.obs_params)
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
    report(stl_robustness, rho_parts, terms, route, goal_times, chooser)
    print(f"Time variables [s] planned/actual : {np.round(np.asarray(planned_tv) * DT_RL, 2).tolist()} / {np.round(np.asarray(time_vars) * DT_RL, 2).tolist()}")
    print(f"Control Increment RMS [w, a, norm]: {np.round(du_rms, 4)}, max {np.round(du_max, 4)}")
    if use_filter:
        names = ["full-U*", "full-avg", "full-nearest", "hard-U*", "hard-avg", "hard-nearest", "safe-U*", "safe-avg", "safe-nearest", "keep-U*"]
        codes, counts = np.unique(np.array(levels), return_counts=True)
        print("Filter Selections                 : " + ", ".join(f"{names[c]}={n}" for c, n in zip(codes, counts)))
    print(f"{'='*40}\n")

    history_states = np.array(log_pos)
    cbf_values = np.array(log_cbf)
    time_axis = np.linspace(0, len(cbf_values)*DT_MPPI, len(cbf_values))
    # goal_windows: the terms' windows [s]
    work_windows = np.array([[lo, hi] for _, _, _, lo, hi in TGPOConfig.TASKS]) * DT_RL
    animation.plot_static_trajectory(history_states=history_states, rl_ref_trajs=all_ref_trajs, obstacles=controller.obs_params, subgoals=controller.subgoals, map_limit=TGPOConfig.X_LIMIT, save_path=os.path.join(save_dir, "rlmppi_tt.pdf"), goal_windows=work_windows, stl_traj=stl_traj, stl_dt=TGPOConfig.DT)
    animation.plot_cbf_safety(time_axis=time_axis, cbf_values=cbf_values, save_path=os.path.join(save_dir, "rlmppi_tc.pdf"))
    if video:
        animation.generate_mppi_animation(history_states=history_states, rl_ref_trajs=all_ref_trajs, mppi_sampled_trajs=all_mppi_samples, obstacles=controller.obs_params, subgoals=controller.subgoals, map_limit=TGPOConfig.X_LIMIT, steps_per_rl=STEPS_PER_RL, dt=DT_MPPI, save_path=os.path.join(save_dir, "rlmppi.mp4"), goal_windows=work_windows)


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
