import jax.numpy as jnp
from config import TGPOConfig
from envs.geometry import region_dists, vehicle_xy, road_sd


def compute_dense_reward(aug_state, next_aug_state, next_phys_state, subgoals_array, obstacles_params):
    # reward of one RL step (TGPOConfig, training part): distance to the current goal, progress, success while safe after the last
    # goal (the robot keeps avoiding the vehicles), safety and task-failure penalties, and the one-time penalty of a skipped soft goal
    tau = aug_state[TGPOConfig.IDX_TAU]
    p = aug_state[TGPOConfig.IDX_P].astype(jnp.int32)
    p_next = next_aug_state[TGPOConfig.IDX_P]
    chi_next = next_aug_state[TGPOConfig.IDX_CHI]

    max_p = subgoals_array.shape[0]
    g = subgoals_array[jnp.minimum(p, max_p - 1)]
    t_now = (tau + 1.0) * TGPOConfig.DT
    da, db, r_a, r_b = region_dists(g, next_phys_state[:2], t_now)
    all_done_before = p == max_p

    # an F goal is reached inside both discs: the farther one decides (for M1-M3 both are φ9)
    r_dist = -TGPOConfig.LAMBDA_DIST * jnp.maximum(da, db) * (1.0 - all_done_before)

    r_prog = (p_next - p) * TGPOConfig.LAMBDA_PROG
    # a soft goal skipped (envs/logic.py r = 3): no progress reward, once a penalty that grows with the distance to the goal's edge
    edge = jnp.maximum(jnp.maximum(da - r_a, db - r_b), 0.0)
    miss_penalty = TGPOConfig.MISS_BASE + TGPOConfig.MISS_DIST_X * jnp.minimum(edge / TGPOConfig.MISS_DIST_M, 1.0)
    r_prog = r_prog - (next_aug_state[TGPOConfig.IDX_R] == 3.0) * (TGPOConfig.LAMBDA_PROG + miss_penalty)
    # a hard goal failed at this step (envs/logic.py r = 4, whatever chi: its time passed without it, p stays): the same one-time
    # penalty, so that a late arrival costs more than LAMBDA_FAIL per step and less the closer the robot got
    r_prog = r_prog - (next_aug_state[TGPOConfig.IDX_R] == 4.0) * miss_penalty

    r_succ = ((p_next == max_p) & (chi_next == 1.0)) * TGPOConfig.LAMBDA_SUCC
    # safety per step on the current state (chi stays latched for the success bonus and the evaluation): every unsafe step costs, so
    # leaving the road or hitting a vehicle again is never free
    pos = next_phys_state[:2]
    veh_margin = jnp.sqrt(jnp.sum((pos - vehicle_xy(obstacles_params, t_now)) ** 2, axis=-1)) - TGPOConfig.VEH_SAFE
    road_margin = road_sd(pos) - TGPOConfig.ROAD_CLEAR
    unsafe_now = (jnp.min(veh_margin) < 0.0) | (road_margin < 0.0)
    # plus per m of depth (ROAD_DEPTH_X, VEH_DEPTH_X; 0: off): a deeper violation costs more, so there is a gradient back out
    r_inv = unsafe_now * TGPOConfig.LAMBDA_INV - TGPOConfig.ROAD_DEPTH_X * jnp.maximum(-road_margin, 0.0) \
        - TGPOConfig.VEH_DEPTH_X * jnp.maximum(-jnp.min(veh_margin), 0.0)
    r_fail = (chi_next == TGPOConfig.CHI_FAIL) * TGPOConfig.LAMBDA_FAIL
    return r_dist + r_prog + r_succ + r_inv + r_fail
