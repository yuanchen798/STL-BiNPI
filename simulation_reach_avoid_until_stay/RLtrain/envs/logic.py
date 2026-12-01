import jax
import jax.numpy as jnp
from config import TGPOConfig

@jax.jit
def update_augmented_state(aug_state, next_phys_state, time_vars, subgoals_array, obstacles_array):
    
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
    

    dist = jnp.linalg.norm(next_phys_state[:2] - goal_pos)
    mu_satisfied = dist <= goal_radius


    # until task: Inv(not G1) on [0, tau_0], tau_0 = round(time variable of G0), the step at which G0 is checked;
    # G1 counts as an obstacle there (same 0.2 m margin). A violation (now, or latched as chi == CHI_UNTIL) fails G0
    pos = next_phys_state[:2]
    avoid_goal = subgoals_array[TGPOConfig.AVOID_GOAL]
    t_until = jnp.round(time_vars[subgoals_array[TGPOConfig.UNTIL_GOAL][3].astype(jnp.int32)])
    avoid_margin = jnp.linalg.norm(pos - avoid_goal[:2]) - avoid_goal[2] - 0.2
    until_violated = (chi == TGPOConfig.CHI_UNTIL) | ((tau_next <= t_until) & (avoid_margin <= 0.0))

    cond_reset = (r == 2)


    time_match = (tau_next == t_target)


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
    
   
    p_increment = (r_next == 2.0).astype(jnp.float32)
    p_next = p + p_increment
    p_next = jnp.minimum(p_next, max_p)

    p_prev_next = p
    

    diff = pos - obstacles_array[:, :2]
    dists_obs = jnp.linalg.norm(diff, axis=-1) 
    obs_margins = dists_obs - obstacles_array[:, 2]-0.2
    
    workspace_radius = 10.0  
    dist_to_origin = jnp.linalg.norm(pos) 
   
    ws_margin = workspace_radius - 0.2 - dist_to_origin
    
    
    min_obs_margin = jnp.min(obs_margins)


    total_min_margin = jnp.minimum(min_obs_margin, ws_margin)


    is_safe = (total_min_margin > 0.0).astype(jnp.float32)


    chi_next = chi * is_safe
    chi_next = jnp.where(until_violated, jnp.minimum(chi_next, TGPOConfig.CHI_UNTIL), chi_next)
    # any other task failure latches chi to CHI_UNTIL too: the current goal can no longer be completed once its time
    # round(tau_p) has passed without completion (incl. a stay in G1 that was left before HOLD_STEPS)
    goal_failed = (p < max_p) & (tau_next >= t_target) & ~(cond_finish | hold_done | hold_start | hold_keep)
    chi_next = jnp.where(goal_failed, jnp.minimum(chi_next, TGPOConfig.CHI_UNTIL), chi_next)

    return jnp.concatenate([
        jnp.array([tau_next, p_prev_next, p_next, r_next, chi_next])
    ])