import sys
import os
import time
import argparse
import jax
import jax.numpy as jnp
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from jax import random, lax
from functools import partial


import animation 


matplotlib.use('Agg')

# ==========================================
# 0. Module import is isolated from the environment
# ==========================================
current_dir = os.path.dirname(os.path.abspath(__file__))

# --- Loading RLtrain ---
rltrain_path = os.path.join(current_dir, "RLtrain")
sys.path.insert(0, rltrain_path)
try:
    if 'config' in sys.modules: del sys.modules['config']
    from config import TGPOConfig
    from train import TGPOTrainer
    from planning.uniform import sample_uniform_times
    from planning.mcmc import metropolis_hastings_sampling
    from envs.dynamics import unicycle_step as rl_dynamics_step
    print("✅ The RLtrain module loads successfully。")
except ImportError as e:
    print(f"❌ The RLtrain module failed to load: {e}")
    sys.exit(1)
finally:
    if rltrain_path in sys.path: sys.path.remove(rltrain_path)
    if 'config' in sys.modules: del sys.modules['config']

# --- Loading MPPI ---
mppi_path = os.path.join(current_dir, "MPPI")
sys.path.insert(0, mppi_path)
try:
    import config as mppi_cfg
    from model import jax_dynamics as sim_dynamics_step 
    from cbf_functions_rl import h_x_jax, h_parts_jax
    print("✅ The MPPI module loads successfully。")
except ImportError as e:
    print(f"❌ The MPPI module failed to load: {e}")
    sys.exit(1)

# ==========================================
# 1. Global configuration
# ==========================================
DT_RL = TGPOConfig.DT       # 0.2s
DT_MPPI = mppi_cfg.dt       # 0.02s
STEPS_PER_RL = int(DT_RL / DT_MPPI) # 10

RL_HORIZON = 20             # 6.0s
MPPI_HORIZON = mppi_cfg.N   # 6.0s

N_SAMPLES = mppi_cfg.n_samples
R_MPPI = jnp.array(mppi_cfg.R)
Q_TRACK = jnp.diag(jnp.array([30.0, 30.0, 10.0, 0.0]))

RA_N_RISK, RA_K_RISK = 128, 50
RA_ALPHA, RA_CU, RA_B, RA_A = 0.9, 0.0, 1.0, 1e4
RA_H = 0  # CBF part in the RA risk: 0 h_full (all terms, as in the MPPI cost), 1 h_hard (no b_rl), 2 h_safe
RA_TRACK = 1  # 1: risk step cost = all state costs of the MPPI step (CBF + tracking, outer weight 1; l = q as in Yin et al.), 0: CBF part only

# Prefer the sampling window in Config
try:
    LOGIC_WINDOWS = jnp.array(TGPOConfig.SAMPLING_WINDOWS)
except AttributeError:
    LOGIC_WINDOWS = jnp.array(TGPOConfig.CUSTOM_TIME_WINDOWS)

print(f"🔒 Logical decision window: \n{LOGIC_WINDOWS}")

# ==========================================
# 2. Minimalist window logic (Fixed Indexing)
# ==========================================
@jax.jit
def window_based_update(aug_state, next_phys_state, subgoals_array, obstacles_array, windows_array, time_vars):
    """
    Minimalist logic updates
    """
    tau = aug_state[4]
    p = aug_state[6].astype(jnp.int32)
    r = aug_state[7].astype(jnp.int32)
    chi = aug_state[8]
    
    # 1. Time passes naturally
    tau_next = tau + 1.0
    
    # 2. Get current goals
    max_p = subgoals_array.shape[0]
    safe_p = jnp.minimum(p, max_p - 1)
    
    curr_goal = subgoals_array[safe_p]
    goal_pos = curr_goal[:2]
    goal_radius = curr_goal[2]
    t_idx = curr_goal[3].astype(jnp.int32)
    
    # 3. Get the Config window [t_min, t_max]
    win_start = windows_array[t_idx, 0]
    win_end   = windows_array[t_idx, 1]
    time_var = time_vars[t_idx]

    # 4. Judgment conditions
    # A. Space arrives
    dist = jnp.linalg.norm(next_phys_state[:2] - goal_pos)
    is_spatial_reached = dist <= goal_radius
    
    # B. The time is in the window
    if TGPOConfig.GOAL_WINDOW is None:
        is_time_valid = (tau_next >= time_var) & (tau_next <= win_end)
    else:    # --window: the training rule (RLtrain/envs/logic.py), around the rounded planned time within the STL window
        a, b = jnp.array(TGPOConfig.CUSTOM_TIME_WINDOWS)[t_idx]
        is_time_valid = (tau_next >= jnp.maximum(a, jnp.round(time_var) - TGPOConfig.GOAL_WINDOW)) & (tau_next <= jnp.minimum(b, jnp.round(time_var) + TGPOConfig.GOAL_WINDOW))
    
    # 5. Status jumps
    all_completed = (p >= max_p)
    cond_finish = (r != 2) & is_spatial_reached & is_time_valid & (~all_completed)
    cond_reset = (r == 2)
    
    r_next = jnp.where(cond_reset, 0.0,
                jnp.where(cond_finish, 2.0, r))
    
    # 6. Progress updates
    p_increment = (r_next == 2.0).astype(jnp.float32)
    p_next = jnp.minimum(p + p_increment, max_p)
    p_prev_next = p
    
    # 7. Safety score
    diff = next_phys_state[:2] - obstacles_array[:, :2]
    dists_obs = jnp.linalg.norm(diff, axis=-1) - obstacles_array[:, 2]
    is_safe = (jnp.min(dists_obs) > 0.0).astype(jnp.float32)
    chi_next = chi * is_safe
    
    return jnp.array([tau_next, p_prev_next, p_next, r_next, chi_next])

# ==========================================
# 3. Controller and core algorithms
# ==========================================
class HierarchicalController:
    def __init__(self, model_path):
        self.trainer = TGPOTrainer(scenario_name="reach_avoid_simple")
        self.trainer.load_checkpoint(model_path)
        self.actor_apply = self.trainer.actor.apply
        self.actor_params = self.trainer.actor_state.params
        self.critic_apply = self.trainer.critic.apply
        self.critic_params = self.trainer.critic_state.params
        self.subgoals = self.trainer.scenario.subgoals 
        self.obstacles = self.trainer.scenario.obstacles
        self._compile_functions()

    def _compile_functions(self):
        # Modify the predict_loop to return the action
        def predict_loop(carry, _):
            s, rng, t_vars = carry
            rng, subkey = jax.random.split(rng)
            mean, _ = self.actor_apply(self.actor_params, s, t_vars)
            a = jnp.tanh(mean) 
            curr_p = s[..., :4]
            next_p = jax.vmap(rl_dynamics_step)(curr_p, a)
            s_next = s.at[..., :4].set(next_p) 
            # Return: (carry), (phys_state, action)
            return (s_next, rng, t_vars), (next_p, a)

        def predict_fn(init_state, time_vars, rng):
            # scan Return (traj, actions)
            _, (pred_traj, pred_actions) = jax.lax.scan(
                predict_loop, (init_state, rng, time_vars), None, length=RL_HORIZON
            )
            
            traj_out = jnp.swapaxes(pred_traj, 0, 1)[0]
            act_out = jnp.swapaxes(pred_actions, 0, 1)[0]
            return traj_out, act_out
            
        self.predict_fn = jax.jit(predict_fn)
        
        def score_fn(params, obs, times): return self.critic_apply(params, obs, times)
        self.mcmc_score_fn = score_fn

    def sample_initial_time(self, init_state, rng_key):
        rng_key, k_uni, k_mcmc = jax.random.split(rng_key, 3)
        init_times = sample_uniform_times(k_uni, 1, self.subgoals.shape[0])
        if init_state.ndim == 1: init_state = init_state[None, :]
        optimized_times = metropolis_hastings_sampling(
            k_mcmc, self.mcmc_score_fn, self.critic_params, init_state, init_times
        )
        return optimized_times[0], rng_key 

    
    def get_reference_trajectory_and_actions(self, full_state, time_vars, rng):
        if full_state.ndim == 1: full_state = full_state[None, :]
        if time_vars.ndim == 1: time_vars = time_vars[None, :]
        return self.predict_fn(full_state, time_vars, rng)

    
    def get_reference_trajectory(self, full_state, time_vars, rng):
        traj, _ = self.get_reference_trajectory_and_actions(full_state, time_vars, rng)
        return traj

@jax.jit
def interpolate_to_mppi(current_phys, coarse_traj):
    t_coarse = jnp.linspace(0.0, RL_HORIZON * DT_RL, RL_HORIZON + 1)
    traj_points = jnp.concatenate([current_phys[None, :], coarse_traj], axis=0)
    t_fine = jnp.linspace(DT_MPPI, MPPI_HORIZON * DT_MPPI, MPPI_HORIZON)
    def interp_dim(y_vals): return jnp.interp(t_fine, t_coarse, y_vals)
    return jax.vmap(interp_dim)(traj_points.T).T


# Gaussian noise of --noa / --nop, fixed and the same in all scenarios: std = sqrt(V) * NOA_STD on the commanded (omega, a)
# (clipped to the actuator limits afterwards), std = sqrt(V) * dt * NOP_SCALE on the state (x, y, theta, v) after each
# plant step of dt = 0.02 s, i.e. sqrt(V) * (0.04 m, 0.04 m, 0.02 rad, 0.08 m/s)
NOA_STD = jnp.array([1.0, 4.0])              # rad/s, m/s^2
NOP_SCALE = jnp.array([2.0, 2.0, 1.0, 4.0])  # m/s, m/s, rad/s, m/s^2


def noisy_step(x, u, k_a, k_p, noa, nop):
    lim = jnp.array([mppi_cfg.MAX_OMEGA, mppi_cfg.MAX_ACCEL])
    u = jnp.clip(u + noa ** 0.5 * NOA_STD * jax.random.normal(k_a, (2,)), -lim, lim)
    return sim_dynamics_step(x, u, dt=DT_MPPI) + nop ** 0.5 * DT_MPPI * NOP_SCALE * jax.random.normal(k_p, (4,))


# three-level check on the MPPI output: level 0 h_full, 1 h_hard (no b_rl), 2 h_safe (Always terms);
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
def mppi_optimize_step(current_state, U_prev, rng_key, ref_traj, current_time, time_vars, real_reach_flags,noise_scale=1.0, weight_scale=1.0, use_filter=False, ra=False, noa=0.0, nop=0.0, U_plan=None, plan_offset=0):
    # U_plan (--cand): the planner's actions held over each RL step, as planned plan_offset MPPI steps ago
    
   
    Q_TRACK_SCALED = Q_TRACK * weight_scale

    def rollout_scan(carry, inputs):

        cost_acc, state, t_now, sim_flags = carry
        u_nominal, noise, ref_state = inputs
        
   
        u = u_nominal + noise * noise_scale
        
        u = u.at[0].set(jnp.clip(u[0], -mppi_cfg.MAX_OMEGA, mppi_cfg.MAX_OMEGA))
        u = u.at[1].set(jnp.clip(u[1], -mppi_cfg.MAX_ACCEL, mppi_cfg.MAX_ACCEL))
        next_state = sim_dynamics_step(state, u, dt=DT_MPPI)
        t_next = t_now + DT_MPPI
        c_ctrl = jnp.dot(u, jnp.dot(R_MPPI, u))
        

        c_track = 1.0 * jnp.dot(next_state - ref_state, jnp.dot(Q_TRACK_SCALED, next_state - ref_state))
        
  
        h_val, next_sim_flags = h_x_jax(next_state, t_next, time_vars, sim_flags)
        c_cbf = 1e4 * jnp.clip(-h_val, 0.0, jnp.inf)
  
        return (cost_acc + c_ctrl + c_track + c_cbf, next_state, t_next, next_sim_flags), next_state

    def single_rollout(subkey):
     
        noise = jax.random.normal(subkey, (MPPI_HORIZON, 2)) * jnp.array(mppi_cfg.NOISE_SIGMA)

        init_carry = (0.0, current_state, current_time, real_reach_flags)
        scan_inputs = (U_prev, noise, ref_traj)
      
        (final_cost, _, _, _), rollout_states = lax.scan(rollout_scan, init_carry, scan_inputs)
        return final_cost, rollout_states

    def single_rollout_full(subkey, noise_on=1.0, U_nominal=U_prev):
        noise = jax.random.normal(subkey, (MPPI_HORIZON, 2)) * jnp.array(mppi_cfg.NOISE_SIGMA) * noise_on
  
        init_carry = (0.0, current_state, current_time, real_reach_flags)
        scan_inputs = (U_nominal, noise, ref_traj)
        
        def scan_fn_u(carry, inputs):
  
            cost_acc, state, t_now, sim_flags = carry
            u_nominal, noise, ref_state = inputs
            
   
            u = u_nominal + noise * noise_scale
            
            u = u.at[0].set(jnp.clip(u[0], -mppi_cfg.MAX_OMEGA, mppi_cfg.MAX_OMEGA))
            u = u.at[1].set(jnp.clip(u[1], -mppi_cfg.MAX_ACCEL, mppi_cfg.MAX_ACCEL))
            next_state = sim_dynamics_step(state, u, dt=DT_MPPI)
            t_next = t_now + DT_MPPI
            c_ctrl = jnp.dot(u, jnp.dot(R_MPPI, u))
            c_track = 1.0 * jnp.dot(next_state - ref_state, jnp.dot(Q_TRACK_SCALED, next_state - ref_state))
    
            hs, next_sim_flags = h_parts_jax(next_state, t_next, time_vars, sim_flags)
            c_cbf = 1e4 * jnp.clip(-hs[0], 0.0, jnp.inf)
    
            return (cost_acc + c_ctrl + c_track + c_cbf, next_state, t_next, next_sim_flags), (next_state, u, hs)


        (final_cost, _, _, _), (rollout_states, rollout_us, rollout_hs) = lax.scan(scan_fn_u, init_carry, scan_inputs)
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
                        c = RA_A * c + jnp.dot(x - ref, jnp.dot(Q_TRACK_SCALED, x - ref))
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

# ==========================================
# 4. Main program
# ==========================================
def run_final_merged_ref_virtual(seed, use_filter, noa=0.0, nop=0.0, ra=False, ckpt=None, video=False, cand=False, window=None):
  
    save_dir = os.path.join(current_dir, "results")
    os.makedirs(save_dir, exist_ok=True)
    print(f"📂 The visualization results are saved to: {save_dir}")

    SIM_DURATION = 60.0
    TOTAL_STEPS = int(SIM_DURATION / DT_MPPI)
    
    print(f"\n{'='*60}")
    print(f"🚀 Simulation of two-layer hierarchical control (Focus Warmup + Reach Avoid)")
    print(f"{'='*60}")
    
    model_path = os.path.join(current_dir, f"RLtrain/{ckpt}.msgpack" if ckpt else "RLtrain/tgpo_model_3goals_s_6.msgpack")
    controller = HierarchicalController(model_path)
    
    rng = jax.random.PRNGKey(seed)
    k_noise = jax.random.fold_in(rng, 1)
    print(f"Noise (relative variance): action {noa}, process {nop} | RA-MPPI: {ra} (N={RA_N_RISK}, K={RA_K_RISK}, alpha={RA_ALPHA}, A={RA_A:g}, Cu={RA_CU}, B={RA_B}, h={('full', 'hard', 'safe')[RA_H]}, track={RA_TRACK}) | noise-free candidates (--cand): {cand}")
    print(f"Goal time window (--window): {window}")
    rng, k_init, k_mcmc = jax.random.split(rng, 3)
    k_x, k_y, k_theta = jax.random.split(k_init, 3)

    # Initial state: Reach Avoid (x, y 在 -6.0 ~ -5.0)
    start_x = jax.random.uniform(k_x, minval=-6.0, maxval=-5.0)
    start_y = jax.random.uniform(k_y, minval=-6.0, maxval=-5.0)
    start_theta = jax.random.uniform(k_theta, minval=-jnp.pi, maxval=jnp.pi)
    curr_phys = init_phys = jnp.array([start_x, start_y, start_theta, 0.0])
    print(f"   Initial state: x={start_x:.4f}, y={start_y:.4f}, theta={start_theta:.4f} rad")
    curr_logic = jnp.array([0., 0., 0., 0., 1.])
    curr_full = jnp.concatenate([curr_phys, curr_logic])
    
    time_vars, _ = controller.sample_initial_time(curr_full, k_mcmc)
    print(f"🔒 RL Plan time variables: {time_vars}")

    # === [NEW] Initialize 3 target area fuse flag bits in the real world ===
    curr_real_flags = jnp.array([False, False, False])
    
     # === [Step 1] Initialize MPPI (ZOH) === with RL action sequences
    print("\n⚡ [Init] ZOH: Initializing U_mppi with RL action sequences...")
    
    rng, k_plan = jax.random.split(rng)
    # 1. Get RL rough tracks and actions
    current_coarse_ref, coarse_actions = controller.get_reference_trajectory_and_actions(curr_full, time_vars, k_plan)
    
    # 2. [Critical fix] fine_ref (interpolated reference track) must be calculated first! You may have mistakenly deleted this line before
    fine_ref = interpolate_to_mppi(curr_phys, current_coarse_ref)  # <--- Make up for this line

    # 3. [Fix 1] De-normalization
    # Assuming the RL output is [-1, 1], we need to map it to the physical limit
    # Please confirm the specific physical limit values according to the definitions in mppi_cfg
    # The order here must be consistent with your MPPI config definition, usually [Omega, Accel] or [Accel, Omega]
    action_scale = jnp.array([mppi_cfg.MAX_OMEGA, mppi_cfg.MAX_ACCEL]) 
    
  
    plan_actions = lambda a: jnp.repeat(a * action_scale, STEPS_PER_RL, axis=0)[:MPPI_HORIZON] if cand else None   # --cand candidates
    U_plan = plan_actions(coarse_actions)
    coarse_actions_physical = coarse_actions * action_scale
    
 
    k_ratio = int(DT_RL / DT_MPPI) # 10
    
  
    fine_actions_seeded = jnp.repeat(coarse_actions_physical, repeats=k_ratio, axis=0)
    
    if fine_actions_seeded.shape[0] >= MPPI_HORIZON:
        U_mppi = fine_actions_seeded[:MPPI_HORIZON]
    else:
        pad_len = MPPI_HORIZON - fine_actions_seeded.shape[0]
        last_action = fine_actions_seeded[-1:]
        padding = jnp.tile(last_action, (pad_len, 1))
        U_mppi = jnp.concatenate([fine_actions_seeded, padding], axis=0)
        
    print(f"   U_mppi Seed Shape: {U_mppi.shape}")
        

    # Historical data collection
    log_pos, log_cbf = [], []
    all_ref_trajs = []      
    all_mppi_samples = []   
    
    latencies, levels, log_u = [], [], []
    current_coarse_ref = None
    task_completed_flag = False
    tau_offset = 0.0
    
    # === (Focus Warm-up) ===
    print("\n🔥 [Init] Warm-up:  (Low Noise, High Weight)...")
    
    WARMUP_STEPS = 5
    for w in range(WARMUP_STEPS):
        rng, k_mppi = jax.random.split(rng)
   
        _, U_mppi, _, _ = mppi_optimize_step(
            curr_phys, U_mppi, k_mppi, fine_ref, 0.0, time_vars, curr_real_flags,
            noise_scale=0.1, weight_scale=10.0
        )
    
    print(f"✅ Preheating is complete. The control sequence is aligned。")
    
    print(f"\n⚡ Start the simulation (60s)...")
    goals, p = np.array(controller.subgoals), 0
    win = np.array(TGPOConfig.CUSTOM_TIME_WINDOWS)[goals[:, 3].astype(int)] * STEPS_PER_RL
    total_sim_start = time.perf_counter()
    for step in range(TOTAL_STEPS):
        loop_start = time.perf_counter()
        t_now = step * DT_MPPI
        rng, k_plan, k_mppi = jax.random.split(rng, 3)
        
        # --- A. RL Reference (5Hz) ---
        if step % STEPS_PER_RL == 0:
            virtual_tau = curr_full[4] #- tau_offset
            virtual_full = curr_full.at[4].set(virtual_tau)
            # No action is needed in the simulation, only a trajectory
            current_coarse_ref, coarse_actions = controller.get_reference_trajectory_and_actions(virtual_full, time_vars, k_plan)
            U_plan = plan_actions(coarse_actions)
            
        if step % STEPS_PER_RL == 0:
            all_ref_trajs.append(np.array(current_coarse_ref[:, :2]))
            
        if current_coarse_ref is None:
             current_coarse_ref, _ = controller.get_reference_trajectory_and_actions(curr_full, time_vars, k_plan)

        fine_ref = interpolate_to_mppi(curr_phys, current_coarse_ref)
        
        # --- B. MPPI Control (50Hz) ---
        # Normal operation: Use default noise_scale=1.0, weight_scale=1.0 (do not pass parameters)
        # [Modified] Normal operation: Added time_vars, curr_real_flags parameters
        action, U_mppi, mppi_trajs_jax, level = mppi_optimize_step(curr_phys, U_mppi, k_mppi, fine_ref, t_now, time_vars, curr_real_flags, use_filter=use_filter, ra=ra, noa=noa, nop=nop, U_plan=U_plan, plan_offset=step % STEPS_PER_RL)


        # ====================================================
        # === [ADDED] Absolute braking mechanism after mission completion (hard override) ===
        # ====================================================
        if task_completed_flag:
            action = jnp.array([0.0, 0.0])          
            curr_phys = curr_phys.at[3].set(0.0)     
        else:
            log_u.append(action)
        
        # --- C. Physics Update ---
        if noa or nop:
            k_noise, k_a, k_p = jax.random.split(k_noise, 3)
            on = 0.0 if task_completed_flag else 1.0
            next_phys = noisy_step(curr_phys, action, k_a, k_p, on * noa, on * nop)
        else:
            next_phys = sim_dynamics_step(curr_phys, action, dt=DT_MPPI)
        # === [NEW] D. Updating real-world latch state ===
        # Use real next_phys calculations to update real-world flags
        _, curr_real_flags = h_x_jax(next_phys, t_now + DT_MPPI, time_vars, curr_real_flags)
        
        # --- D. Logical Update ---
        should_inc_tau = ((step + 1) % STEPS_PER_RL == 0)
        
        if should_inc_tau:
            next_logic = window_based_update(
                curr_full, next_phys, 
                controller.subgoals, controller.obstacles, LOGIC_WINDOWS, time_vars
            )
            
            curr_p = int(curr_full[6])
            next_p = int(next_logic[2])
            
            if next_p != curr_p:
                print(f"🔁 [Switch] Goal {curr_p} -> {next_p} at T={t_now:.2f}s")
                plan_tau_finished = time_vars[curr_p] 
                tau_offset = curr_full[4] #- jnp.round(plan_tau_finished)
              
            
            if next_p >= 3 and not task_completed_flag:
                print(f"🔁 [Switch] All goals completed at T={t_now:.2f}s")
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
        pos = np.asarray(curr_phys[:2])
        if p < len(goals) and win[p, 0] <= step + 1 <= win[p, 1] and np.linalg.norm(pos - goals[p, :2]) <= goals[p, 2]:
            print(f"✨ [Reach] Goal {p} -> {p + 1} at T={(step + 1) * DT_MPPI:.2f}s")
            p += 1
            if p == len(goals):
                print(f"🎉 The task is completed at T={(step + 1) * DT_MPPI:.2f}s!")
        # [Modified] Extract the first value from the h_x_jax return tuple for logging
        h_val_for_log, _ = h_x_jax(curr_phys, t_now, time_vars, curr_real_flags)
        log_cbf.append(h_val_for_log)
        
        if step % 50 == 0:
            valid_lats = latencies[1:] if len(latencies) > 1 else latencies
            freq = 1.0 / np.mean(valid_lats) if len(valid_lats) > 0 else 0.0
            status = "DONE" if task_completed_flag else f"G{int(curr_full[6])}"
            print(f"Step {step:04d} | Status={status} | Hz={freq:.1f}")

    # Simulation end statistics
    total_sim_end = time.perf_counter()
    total_wall_time = total_sim_end - total_sim_start
    total_compute_time = np.sum(latencies[STEPS_PER_RL:])
    avg_latency = np.mean(latencies[STEPS_PER_RL:])
    traj, k = np.array([init_phys] + log_pos), np.arange(TOTAL_STEPS + 1)
    stl_traj = traj[:TOTAL_STEPS:STEPS_PER_RL]
    stl_robustness = float(controller.trainer.stl_evaluator.evaluate(stl_traj[None])[0])
    goal_times = []
    for g in np.array(controller.subgoals):
        lo, hi = TGPOConfig.CUSTOM_TIME_WINDOWS[int(g[3])]
        hit = (np.linalg.norm(traj[:, :2] - g[:2], axis=1) <= g[2]) & (k >= lo * STEPS_PER_RL) & (k <= hi * STEPS_PER_RL)
        goal_times.append(round(float(k[hit][0] * DT_MPPI), 2) if hit.any() else None)
    success = stl_robustness > 0
    du = np.diff(np.array(jnp.stack(log_u)), axis=0) / np.array([mppi_cfg.MAX_OMEGA, mppi_cfg.MAX_ACCEL])
    du = np.concatenate([du, np.linalg.norm(du, axis=1, keepdims=True)], axis=1)
    du_rms, du_max = np.sqrt(np.mean(du ** 2, axis=0)), np.max(np.abs(du), axis=0)
    
    print(f"\n{'='*40}")
    print(f"⏱️  Total Time Spent Report")
    print(f"{'='*40}")
    print(f"Total steps                 : {TOTAL_STEPS}")
    print(f"Total wall clock time (Wall Time) : {total_wall_time:.4f} s")
    print(f"Total calculation time (Compute)   : {total_compute_time:.4f} s")
    print(f"Average latency (per step)        : {avg_latency*1000:.2f} ms")
    print(f"Real-Time Factor (RTF)         : {total_wall_time / SIM_DURATION:.2f}x")
    print(f"Average frame rate (FPS)         : {1.0 / avg_latency:.2f} Hz")
    print(f"STL Robustness                    : {stl_robustness:.4f}")
    print(f"Success                           : {success}")
    print(f"Goal-Reaching Time [s]            : {goal_times}")
    print(f"Control Increment RMS [w, a, norm]: {np.round(du_rms, 4)}, max {np.round(du_max, 4)}")
    if use_filter:
        names = ["full-U*", "full-avg", "full-nearest", "hard-U*", "hard-avg", "hard-nearest", "safe-U*", "safe-avg", "safe-nearest", "keep-U*"]
        codes, counts = np.unique(np.array(levels), return_counts=True)
        print("Filter Selections                 : " + ", ".join(f"{names[c]}={n}" for c, n in zip(codes, counts)))
    print(f"{'='*40}\n")



    # ==========================================
    # 5. Save simulation data and call visualizations
    # ==========================================
    print("\n📊 Simulation data is being organized and saved...")
    
  
    history_states = np.array(log_pos)                  
    cbf_values = np.array(log_cbf)                      
    rl_ref_trajs_np = np.array(all_ref_trajs)         
    time_axis = np.linspace(0, len(cbf_values)*DT_MPPI, len(cbf_values))
    """
    # === [NEW] Save core data packages as .npz files ===
    data_save_path = os.path.join(save_dir, "v3_data.npz")
    np.savez_compressed(
        data_save_path,
        actual_trajectory=history_states,
        hx_values=cbf_values,
        rl_reference=rl_ref_trajs_np,
        mppi_predictions=mppi_samples_np,
        time_axis=time_axis,          
        time_vars=np.array(time_vars)  
    )
    print(f"💾 All track and status data have been safely deposited: {data_save_path}")
    print("\n📊 The visualization module is being called...")"""
    
    history_states = np.array(log_pos)
    cbf_values = np.array(log_cbf)
    time_axis = np.linspace(0, len(cbf_values)*DT_MPPI, len(cbf_values))
    
    # 1. Static trajectory diagram
    goal_windows = np.array(TGPOConfig.CUSTOM_TIME_WINDOWS)[np.array(controller.subgoals)[:, 3].astype(int)] * TGPOConfig.DT
    animation.plot_static_trajectory(
        history_states=history_states,
        rl_ref_trajs=all_ref_trajs,
        obstacles=controller.obstacles,
        subgoals=controller.subgoals,
        map_limit=TGPOConfig.X_LIMIT,
        save_path=os.path.join(save_dir, "rlmppi_v_t.pdf"),
        stl_traj=stl_traj,
        stl_dt=TGPOConfig.DT,
        goal_windows=goal_windows
    )
    
    # 2. CBF safety diagram
    animation.plot_cbf_safety(
        time_axis=time_axis,
        cbf_values=cbf_values,
        save_path=os.path.join(save_dir, "rlmppi_v_c.pdf")
    )
    if video:
        animation.generate_mppi_animation(history_states=history_states, rl_ref_trajs=all_ref_trajs, mppi_sampled_trajs=all_mppi_samples, obstacles=controller.obstacles, subgoals=controller.subgoals, map_limit=TGPOConfig.X_LIMIT, steps_per_rl=STEPS_PER_RL, dt=DT_MPPI, save_path=os.path.join(save_dir, "rlmppi.mp4"))
    """
    # 3. MPPI Animated video
    anim_path = os.path.join(save_dir, "reach_avoid_v2.mp4")

    animation.generate_mppi_animation(
        history_states=history_states,
        rl_ref_trajs=all_ref_trajs,
        mppi_sampled_trajs=all_mppi_samples,
        obstacles=controller.obstacles,
        subgoals=controller.subgoals,
        map_limit=TGPOConfig.X_LIMIT,
        steps_per_rl=STEPS_PER_RL,
        dt=DT_MPPI,
        save_path=anim_path
    )"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="key for global rng")
    parser.add_argument("--filter", action="store_true", help="three-level feasibility check on the MPPI output")
    parser.add_argument("--noa", type=float, default=0.0, help="action noise: relative variance V, std sqrt(V) * (1 rad/s, 4 m/s^2) on the commanded (omega, a), clipped to the actuator limits")
    parser.add_argument("--nop", type=float, default=0.0, help="process noise: relative variance V, std sqrt(V) * (0.04 m, 0.04 m, 0.02 rad, 0.08 m/s) on (x, y, theta, v) per 0.02 s plant step")
    parser.add_argument("--ramppi", action="store_true", help="risk-aware MPPI: CVaR of the safety violation under the --noa/--nop noise")
    parser.add_argument("--ckpt", default=None, help="checkpoint in RLtrain/ without extension, e.g. finetune_nop (default: the repository model)")
    parser.add_argument("--video", action="store_true", help="save an MP4 of the rollout")
    parser.add_argument("--cand", action="store_true", help="MPPI also weighs three noise-free candidates: its current sequence and the planner's actions as planned and shifted to now")
    parser.add_argument("--window", type=int, default=None, help="goal time window: a goal counts when reached within +-WINDOW RL steps of its planned time (within its STL window), the rule of the planners trained with a goal time window (--ckpt window_w5 / window_w20) (default: from the planned time to the end of its window)")
    args = parser.parse_args()
    TGPOConfig.GOAL_WINDOW = args.window
    run_final_merged_ref_virtual(args.seed, args.filter, args.noa, args.nop, args.ramppi, args.ckpt, args.video, args.cand, args.window)