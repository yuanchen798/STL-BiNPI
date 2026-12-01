import jax
import jax.numpy as jnp
from config import TGPOConfig

UNTIL_GOALS = jnp.array(TGPOConfig.UNTIL_GOALS)
HOLD_GOALS = jnp.array(TGPOConfig.HOLD_GOALS)
SOFT_GOALS = jnp.array(TGPOConfig.SOFT_GOALS, dtype=jnp.int32)

@jax.jit
def update_augmented_state(aug_state, next_phys_state, time_vars, subgoals_array, obstacles_params):


    tau = aug_state[TGPOConfig.IDX_TAU]
    p = aug_state[TGPOConfig.IDX_P].astype(jnp.int32)
    r = aug_state[TGPOConfig.IDX_R].astype(jnp.int32)
    chi = aug_state[TGPOConfig.IDX_CHI]


    tau_next = tau + 1.0
    current_time = tau_next * TGPOConfig.DT # 当前物理时间(s)


    obs_x_curr = obstacles_params[:, 0] + obstacles_params[:, 2] * current_time
    obs_y_curr = obstacles_params[:, 1]
    obs_radii = obstacles_params[:, 3]

    current_obs_pos = jnp.stack([obs_x_curr, obs_y_curr], axis=-1)


    max_p = subgoals_array.shape[0]
    safe_p = jnp.minimum(p, max_p - 1)
    curr_goal = subgoals_array[safe_p]

    offset_x = curr_goal[0]
    goal_y = curr_goal[1]
    goal_radius = curr_goal[2]
    t_idx = curr_goal[3].astype(jnp.int32)
    ref_obs_idx = curr_goal[4].astype(jnp.int32)


    target_obs_x = obs_x_curr[ref_obs_idx]
    goal_x_abs = target_obs_x + offset_x
    goal_pos_abs = jnp.array([goal_x_abs, goal_y])


    t_target = jnp.round(time_vars[t_idx])


    dist_goal = jnp.linalg.norm(next_phys_state[:2] - goal_pos_abs)
    mu_satisfied = dist_goal <= goal_radius

    # until: while the current goal is the approach region N0 (TGPOConfig.UNTIL_GOALS) and its time has not passed,
    # leaving the right lane (TGPOConfig.RIGHT_LANE_TRAIN) violates it, latched as chi == CHI_UNTIL, and blocks the region
    is_until = jnp.any(p == UNTIL_GOALS)
    right_margin = TGPOConfig.RIGHT_LANE_TRAIN[1] - jnp.abs(next_phys_state[1] - TGPOConfig.RIGHT_LANE_TRAIN[0])
    until_violated = (chi == TGPOConfig.CHI_UNTIL) | (is_until & (tau_next <= t_target) & (right_margin < 0.0))

    cond_reset = (r >= 2)


    time_match = (tau_next == t_target)

    # stay: reach-and-stay certificate of the held goals (TGPO r in {0, 1, 2}): r = 1 when in the goal at its time, kept
    # while in it, back to 0 when it is left (the time has passed, so the goal can no longer be completed), r = 2 if still
    # in it at its time + HOLD_STEPS
    is_hold = jnp.any(p == HOLD_GOALS)
    hold_start = is_hold & (r == 0) & time_match & mu_satisfied
    hold_keep = is_hold & (r == 1) & mu_satisfied
    hold_done = hold_keep & (tau_next == t_target + TGPOConfig.HOLD_STEPS)


    cond_finish = (r != 2) & ~is_hold & time_match & mu_satisfied & ~(is_until & until_violated)

    # a soft goal not reached at its time: p moves on, marked r = 3 (rewards.py), no task failure
    is_soft = jnp.any(p == SOFT_GOALS)
    cond_skip = is_soft & (r < 2) & (p < max_p) & (tau_next >= t_target) & ~cond_finish

    r_next = jnp.where(cond_reset, 0.0,
                jnp.where(cond_skip, 3.0,
                jnp.where(cond_finish | hold_done, 2.0,
                jnp.where(hold_start | hold_keep, 1.0,
                jnp.where(is_hold, 0.0, r)))))


    p_increment = (r_next >= 2.0).astype(jnp.float32)
    p_next = p + p_increment
    p_next = jnp.minimum(p_next, max_p)

    p_prev_next = p


    pos = next_phys_state[:2]
    # (1, 2) - (N_obs, 2)
    diff = pos - current_obs_pos
    dists_obs = jnp.linalg.norm(diff, axis=-1)


    margins = dists_obs[:TGPOConfig.N_VEH] - TGPOConfig.VEH_SAFE    # vehicles only (the rest are virtual references)


    y_curr = pos[1]
    in_bounds = (y_curr >= 0.6) & (y_curr <= TGPOConfig.ROAD_HI)


    min_margin = jnp.min(margins)
    is_safe = (min_margin >= 0.0) & in_bounds
    is_safe = is_safe.astype(jnp.float32)


    chi_next = chi * is_safe
    chi_next = jnp.where(until_violated, jnp.minimum(chi_next, TGPOConfig.CHI_UNTIL), chi_next)
    # any other task failure latches chi to CHI_UNTIL too: the current goal can no longer be completed once its time
    # round(tau_p) has passed without completion (incl. a stay that was left before HOLD_STEPS)
    goal_failed = (p < max_p) & ~is_soft & (tau_next >= t_target) & ~(cond_finish | hold_done | hold_start | hold_keep)
    chi_next = jnp.where(goal_failed, jnp.minimum(chi_next, TGPOConfig.CHI_UNTIL), chi_next)

    return jnp.concatenate([
        jnp.array([tau_next, p_prev_next, p_next, r_next, chi_next])
    ])
