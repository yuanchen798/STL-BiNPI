import jax
import jax.numpy as jnp
from config import TGPOConfig

# --- 1. Define the Dynamic Obstacle Parameter Matrix (modified) ---
# Format: [x_fixed, y_min, y_max, speed, radius, phase_offset]
# One-way length L = 9.0 (0.5->9.5)
# Obs 1: x=5.8, offset=0.0 -> Start at the bottom (0.5) and go up
# Obs 2: x=7.3, offset=9.0 -> Down from the top (9.5).
DYN_OBS_PARAMS = jnp.array([
    [7.3, 0.5, 9.5, 0.4, 0.5, 9.0]    # until + stay task: the second obstacle of simulation_maze_dualdyn (x = 7.3, from the top)
])


def sd_box(p, box_center, box_size):
    d = jnp.abs(p - box_center) - (box_size / 2.0)
    return jnp.linalg.norm(jnp.maximum(d, 0.0)) + jnp.minimum(jnp.maximum(d[0], d[1]), 0.0)


def compute_single_dyn_pos(params, t):
  
    x_fixed, y_min, y_max, speed, _, offset = params
    
    length = y_max - y_min
    cycle = 2.0 * length
    
    
    dist = t * speed + offset
    
    mod = dist % cycle
    
    y_pos = jnp.where(mod <= length, y_min + mod, y_max - (mod - length))
    return jnp.array([x_fixed, y_pos])

@jax.jit
def update_augmented_state(aug_state, next_phys_state, time_vars, subgoals_array, obstacles_array):
    """
    [Logic Update] 
    """
   
    tau = aug_state[TGPOConfig.IDX_TAU]
    p = aug_state[TGPOConfig.IDX_P].astype(jnp.int32)
    r = aug_state[TGPOConfig.IDX_R].astype(jnp.int32)
    chi = aug_state[TGPOConfig.IDX_CHI]
    
   
    tau_next = tau + 1.0
    

    max_p = subgoals_array.shape[0]
    safe_p = jnp.minimum(p, max_p - 1)
    
    curr_goal = subgoals_array[safe_p]
    goal_pos = curr_goal[:2]
    goal_radius = curr_goal[2]
    t_idx = curr_goal[3].astype(jnp.int32)
    
   
    t_target = jnp.round(time_vars[t_idx])
    
    # Spatial Satisfaction
    dist_to_goal = jnp.linalg.norm(next_phys_state[:2] - goal_pos)
    mu_satisfied = dist_to_goal <= goal_radius
    
    # until task: Inv(not G1) on [0, tau_0], tau_0 = round(time variable of G0), the step at which G0 is checked; G1 counts
    # as an obstacle there with a 0.3 m margin as the walls (0.1 m stricter than the 0.2 m of the spec). A violation (now, or
    # latched as chi == CHI_UNTIL) fails G0
    pos = next_phys_state[:2]
    avoid_goal = subgoals_array[TGPOConfig.AVOID_GOAL]
    t_until = jnp.round(time_vars[subgoals_array[TGPOConfig.UNTIL_GOAL][3].astype(jnp.int32)])
    avoid_margin = jnp.linalg.norm(pos - avoid_goal[:2]) - avoid_goal[2] - 0.3
    until_violated = (chi == TGPOConfig.CHI_UNTIL) | ((tau_next <= t_until) & (avoid_margin <= 0.0))

    # 5. r (Robustness Certificate)
    time_match = (tau_next == t_target)

    cond_reset = (r == 2)

    # stay task: reach-and-stay certificate of G1 (TGPO r in {0, 1, 2}): r = 1 when in G1 at tau_1, kept while in G1,
    # back to 0 when G1 is left (tau_1 has passed, so G1 can no longer be completed), r = 2 if still in G1 at tau_1 + HOLD_STEPS
    is_hold = (p == TGPOConfig.HOLD_GOAL)
    hold_start = is_hold & (r == 0) & time_match & mu_satisfied
    hold_keep = is_hold & (r == 1) & mu_satisfied
    hold_done = hold_keep & (tau_next == t_target + TGPOConfig.HOLD_STEPS)

    cond_finish = (r != 2) & ~is_hold & time_match & mu_satisfied & ~((p == TGPOConfig.UNTIL_GOAL) & until_violated)

    r_next = jnp.where(cond_reset, 0.0,
                jnp.where(cond_finish | hold_done, 2.0,
                jnp.where(hold_start | hold_keep, 1.0,
                jnp.where(is_hold, 0.0, r))))

    # 6.  p
    p_increment = (r_next == 2.0).astype(jnp.float32)
    p_next = jnp.minimum(p + p_increment, max_p)
    p_prev_next = p

    # 7.  chi (Safety)

    # --- A. (Static) ---
    def check_single_obs(obs_params):
        return sd_box(pos, obs_params[:2], obs_params[2:])
    
    # dists_static: (N_static,) SDF 
    dists_static = jax.vmap(check_single_obs)(obstacles_array)
    min_dist_static = jnp.min(dists_static)
    
    # --- B. Dynamic - Vectorized ---
    current_time = tau_next * TGPOConfig.DT
    
    
    
    # dyn_positions: (N_dyn, 2)
    dyn_positions = jax.vmap(compute_single_dyn_pos, in_axes=(0, None))(DYN_OBS_PARAMS, current_time)
    
   
    # pos(2,) - dyn_positions(N_dyn, 2) -> norm -> (N_dyn,)
  
    dists_dyn = jnp.linalg.norm(pos - dyn_positions, axis=1) - DYN_OBS_PARAMS[:, 4]
    
    
    min_dist_dyn = jnp.min(dists_dyn)
    
    # --- C. Comprehensive Judgment ---
    # Consider both static and dynamic obstacles
    # The distance from any object surface is required to be greater than 0.3 (robot safety radius buffer)
    total_min_dist = jnp.minimum(min_dist_static, min_dist_dyn)
    rect_safe = total_min_dist > 0.3
    #rect_safe = min_dist_static > 0.3# Only static obstacles are considered
    # --- D. Workspace Boundary ---
    x, y = pos[0], pos[1]
    ws_safe_x = (x >= 0.3) & (x <= 11.7)
    ws_safe_y = (y >= 0.3) & (y <= 9.7)
    workspace_safe = ws_safe_x & ws_safe_y
    
    # --- E. Final Security Status ---
    is_safe = (rect_safe & workspace_safe).astype(jnp.float32)
    
    # chi is a one-time invalidation (once it fails, it fails forever)
    chi_next = chi * is_safe
    chi_next = jnp.where(until_violated, jnp.minimum(chi_next, TGPOConfig.CHI_UNTIL), chi_next)
    # any other task failure latches chi to CHI_UNTIL too: the current goal can no longer be completed once its time
    # round(tau_p) has passed without completion (incl. a stay in G1 that was left before HOLD_STEPS)
    goal_failed = (p < max_p) & (tau_next >= t_target) & ~(cond_finish | hold_done | hold_start | hold_keep)
    chi_next = jnp.where(goal_failed, jnp.minimum(chi_next, TGPOConfig.CHI_UNTIL), chi_next)

    # 8. Assemble the new state
    return jnp.concatenate([
        jnp.array([tau_next, p_prev_next, p_next, r_next, chi_next])
    ])