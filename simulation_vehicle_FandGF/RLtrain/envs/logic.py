import jax
import jax.numpy as jnp
from config import TGPOConfig
from envs.geometry import goal_margin, vehicle_xy, road_sd

SOFT_GOALS = jnp.array(TGPOConfig.SOFT_GOALS, dtype=jnp.int32)


@jax.jit
def update_augmented_state(aug_state, next_phys_state, time_vars, subgoals_array, obstacles_params):
    # automaton of the task (simulation_vehicle_FandGF): goal p is completed when the robot is inside it (an F goal: inside both
    # regions of its pair; M1-M3: inside φ9) exactly at RL step round(tau_p); r = 2 for the step that completes it, 0 again after
    # it. chi: 1 nominal, 0 once unsafe (vehicles VEH_SAFE, map ROAD_CLEAR; latched), CHI_FAIL once a goal's time passed without it
    # (latched; p stays; r = 4 for the step it fails, whatever chi, for the one-time penalty of envs/rewards.py). A soft goal
    # (SOFT_GOALS, first training stages) not reached at its time is skipped: r = 3, p moves on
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
    inside = goal_margin(g, pos, t_now) >= 0.0

    cond_reset = r >= 2
    time_match = tau_next == t_target
    cond_finish = (r < 2) & (p < max_p) & time_match & inside
    is_soft = jnp.any(p == SOFT_GOALS)
    cond_skip = is_soft & (r < 2) & (p < max_p) & (tau_next >= t_target) & ~cond_finish

    fail_now = ~is_soft & (r < 2) & (p < max_p) & time_match & ~cond_finish
    r_next = jnp.where(cond_reset, 0.0, jnp.where(cond_skip, 3.0, jnp.where(cond_finish, 2.0, jnp.where(fail_now, 4.0, r))))
    p_next = jnp.minimum(p + ((r_next == 2.0) | (r_next == 3.0)).astype(jnp.float32), max_p)

    veh_margin = jnp.sqrt(jnp.sum((pos - vehicle_xy(obstacles_params, t_now)) ** 2, axis=-1)) - TGPOConfig.VEH_SAFE
    is_safe = ((jnp.min(veh_margin) >= 0.0) & (road_sd(pos) - TGPOConfig.ROAD_CLEAR >= 0.0)).astype(jnp.float32)
    chi_next = chi * is_safe
    goal_failed = (p < max_p) & ~is_soft & (tau_next >= t_target) & ~cond_finish
    chi_next = jnp.where(goal_failed, jnp.minimum(chi_next, TGPOConfig.CHI_FAIL), chi_next)

    return jnp.array([tau_next, p, p_next, r_next, chi_next])
