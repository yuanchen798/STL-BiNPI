import jax
import jax.numpy as jnp
from config import TGPOConfig
from envs.geometry import goal_margin, vehicle_xy, road_sd

SOFT_GOALS = jnp.array(TGPOConfig.SOFT_GOALS, dtype=jnp.int32)


@jax.jit
def update_augmented_state(aug_state, next_phys_state, time_vars, subgoals_array, obstacles_params):
    # automaton of the task (simulation_vehicle_GFGorG): every goal p is a hold. r = 0 waiting; r = 1 holding: the robot was inside
    # the goal's region (a charge: any charger) at RL step round(tau_p) and has stayed inside since; r = 2 for the step at
    # round(tau_p) + HOLD_STEPS still inside (completed, p moves on). chi: 1 nominal, 0 once unsafe (vehicles VEH_SAFE, map
    # ROAD_CLEAR; latched), CHI_FAIL once a hold failed (not inside at round(tau_p), or left before its end; latched, p stays; r = 4
    # for the step it fails, for the one-time penalty of envs/rewards.py). A soft goal (SOFT_GOALS, first training stages) that fails
    # so is skipped: r = 3, p moves on. r >= 2 is reset to 0 the step after
    tau = aug_state[TGPOConfig.IDX_TAU]
    p = aug_state[TGPOConfig.IDX_P].astype(jnp.int32)
    r = aug_state[TGPOConfig.IDX_R].astype(jnp.int32)
    chi = aug_state[TGPOConfig.IDX_CHI]

    tau_next = tau + 1.0
    t_now = tau_next * TGPOConfig.DT
    pos = next_phys_state[:2]

    max_p = subgoals_array.shape[0]
    g = subgoals_array[jnp.minimum(p, max_p - 1)]
    t_target = jnp.round(time_vars[g[3].astype(jnp.int32)])
    t_end = t_target + TGPOConfig.HOLD_STEPS
    inside = goal_margin(g, pos) >= 0.0

    active = p < max_p
    cond_reset = r >= 2
    waiting = active & (r == 0) & ~cond_reset
    holding = active & (r == 1)
    time_match = tau_next == t_target
    start = waiting & time_match & inside
    finish = holding & inside & (tau_next >= t_end)
    broken = holding & ~inside
    is_soft = jnp.any(p == SOFT_GOALS)
    cond_skip = is_soft & ((waiting & (tau_next >= t_target) & ~start) | broken)
    fail_now = ~is_soft & ((waiting & time_match & ~start) | broken)

    r_next = jnp.where(cond_reset, 0.0, jnp.where(cond_skip, 3.0, jnp.where(finish, 2.0, jnp.where(fail_now, 4.0,
             jnp.where(start, 1.0, r.astype(jnp.float32))))))
    p_next = jnp.minimum(p + ((r_next == 2.0) | (r_next == 3.0)).astype(jnp.float32), max_p)

    veh_margin = jnp.sqrt(jnp.sum((pos - vehicle_xy(obstacles_params, t_now)) ** 2, axis=-1)) - TGPOConfig.VEH_SAFE
    is_safe = ((jnp.min(veh_margin) >= 0.0) & (road_sd(pos) - TGPOConfig.ROAD_CLEAR >= 0.0)).astype(jnp.float32)
    chi_next = chi * is_safe
    # a hard goal whose start has come and that is neither held nor completed has failed
    goal_failed = active & ~is_soft & (tau_next >= t_target) & (r_next != 1.0) & (r_next != 2.0)
    chi_next = jnp.where(goal_failed, jnp.minimum(chi_next, TGPOConfig.CHI_FAIL), chi_next)

    return jnp.array([tau_next, p, p_next, r_next, chi_next])
