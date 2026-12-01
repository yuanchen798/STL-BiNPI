import jax.numpy as jnp
from config import TGPOConfig
from envs.geometry import reward_dist, vehicle_xy, road_sd


def compute_dense_reward(aug_state, next_aug_state, next_phys_state, subgoals_array, obstacles_params):
    # reward of one RL step (TGPOConfig, training part), as simulation_vehicle_FandGF: distance to the current goal (a charge: the
    # nearest charger of its reward mask), progress, success while safe after the last hold, safety and task-failure penalties, and
    # the one-time penalty of a failed (hard) or skipped (soft) hold
    tau = aug_state[TGPOConfig.IDX_TAU]
    p = aug_state[TGPOConfig.IDX_P].astype(jnp.int32)
    p_next = next_aug_state[TGPOConfig.IDX_P]
    r_next = next_aug_state[TGPOConfig.IDX_R]
    chi_next = next_aug_state[TGPOConfig.IDX_CHI]

    max_p = subgoals_array.shape[0]
    g = subgoals_array[jnp.minimum(p, max_p - 1)]
    t_now = (tau + 1.0) * TGPOConfig.DT
    pos = next_phys_state[:2]
    d = reward_dist(g, pos)
    all_done_before = p == max_p

    r_dist = -TGPOConfig.LAMBDA_DIST * d * (1.0 - all_done_before)

    r_prog = (p_next - p) * TGPOConfig.LAMBDA_PROG
    edge = jnp.maximum(d - g[2], 0.0)
    miss_penalty = TGPOConfig.MISS_BASE + TGPOConfig.MISS_DIST_X * jnp.minimum(edge / TGPOConfig.MISS_DIST_M, 1.0)
    # soft goal skipped (r = 3): no progress reward, the one-time penalty; hard goal failed (r = 4): the same penalty
    r_prog = r_prog - (r_next == 3.0) * (TGPOConfig.LAMBDA_PROG + miss_penalty) - (r_next == 4.0) * miss_penalty

    # success bonus once all holds are done, and already while the last one runs (r = 1): otherwise a late arrival that skips the
    # last hold (soft goals) collects the bonus from its start on and pays more than holding it
    last_running = (p == max_p - 1) & (r_next == 1.0)
    r_succ = (((p_next == max_p) | last_running) & (chi_next == 1.0)) * TGPOConfig.LAMBDA_SUCC
    veh_margin = jnp.sqrt(jnp.sum((pos - vehicle_xy(obstacles_params, t_now)) ** 2, axis=-1)) - TGPOConfig.VEH_SAFE
    road_margin = road_sd(pos) - TGPOConfig.ROAD_CLEAR
    unsafe_now = (jnp.min(veh_margin) < 0.0) | (road_margin < 0.0)
    r_inv = unsafe_now * TGPOConfig.LAMBDA_INV - TGPOConfig.ROAD_DEPTH_X * jnp.maximum(-road_margin, 0.0) \
        - TGPOConfig.VEH_DEPTH_X * jnp.maximum(-jnp.min(veh_margin), 0.0)
    r_fail = (chi_next == TGPOConfig.CHI_FAIL) * TGPOConfig.LAMBDA_FAIL
    return r_dist + r_prog + r_succ + r_inv + r_fail
