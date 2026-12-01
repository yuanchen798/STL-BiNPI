# cbf_functions.py
import numpy as np
import jax
import jax.numpy as jnp
from jax import nn as jax_nn

# FUFG overtaking (RLtrain/config.py GOAL_NAMES: N0, G0, G1, N2a, G2, N2b, G3; regions move with their reference: the vehicles
# O0-O3, for N2a / N2b the right-lane slot N2 = its virtual reference REF 4, x = -2 + 1.3 t), goal parameters as in cbf_functions.py;
# deadlines = ends of the planner's SAMPLING_WINDOWS for N2a, G2, N2b, ends of CUSTOM_TIME_WINDOWS otherwise. Per goal: b_rl converges at
# the planner's time t_rl (slope 2), b_hard at the deadline (slope 1.5), both to d <= r - 0.06 as simulation_overtake_normal; held goals
# keep both for GOAL_HOLD s. Reach flags carried through the rollouts: [done (7), start of the current stay (7, inf: none)]; a goal is
# done once inside within [t_rl, deadline], a held goal once inside for GOAL_HOLD from such a start. The right lane (|y - 1| <= 0.45)
# is enforced while the until runs: N0 not done, up to its deadline.
REF_X0 = jnp.array([4.0, 8.0, 12.0, 16.0, -2.0])
REF_VX = jnp.array([0.5, 0.5, 0.8, 1.0, 1.3])
N_VEH = 4
OBS_Y = jnp.array([1.0, 3.0, 1.0, 3.0])
GOAL_OFFSET = jnp.array([-2.0, 2.0, 2.0, 0.0, 2.0, 0.0, 2.0])
GOAL_Y = jnp.array([1.0, 3.0, 1.0, 1.0, 3.0, 1.0, 1.0])
GOAL_R = jnp.array([0.75, 0.5, 0.5, 0.75, 0.5, 0.75, 0.5])
GOAL_REF = jnp.array([0, 0, 1, 4, 2, 4, 3])
GOAL_DEADLINE = jnp.array([4.4, 9.0, 18.0, 26.0, 30.0, 34.0, 45.0])
GOAL_HOLD = jnp.array([0.0, 2.0, 0.0, 0.0, 2.0, 0.0, 0.0])
UNTIL_GOAL = jnp.array([0])
UNTIL_FROM = jnp.array([-1])
LANE_FINAL = 45.0
N_GOALS = 7

INIT_REACH_FLAGS = jnp.concatenate([jnp.zeros(N_GOALS), jnp.full(N_GOALS, jnp.inf)])


@jax.jit
def h_parts_jax(x, t, time_vars, reach_flags):
    x1 = x[0]
    x2 = x[1]

    x_obs_t = REF_X0 + REF_VX * t
    b_safe = -1.22 + jnp.square(x1 - x_obs_t[:N_VEH]) + jnp.square(x2 - OBS_Y)

    done, start = reach_flags[:N_GOALS] > 0.5, reach_flags[N_GOALS:]
    t_rl = jnp.round(time_vars[:N_GOALS]) * 0.2
    dist = jnp.sqrt(jnp.square(x1 - (x_obs_t[GOAL_REF] + GOAL_OFFSET)) + jnp.square(x2 - GOAL_Y))
    inside = dist <= GOAL_R - 0.06
    in_win = (t > t_rl - 1e-4) & (t <= GOAL_DEADLINE)
    held = GOAL_HOLD > 0.0
    start_new = jnp.where(held & inside, jnp.where(jnp.isinf(start) & in_win, t, start), jnp.inf)
    done_new = done | jnp.where(held, inside & (t - start_new >= GOAL_HOLD - 1e-4), in_win & inside)

    b_rl_val = 2.0 * jnp.maximum(t_rl - t, 0.0) + GOAL_R - 0.06 - dist
    b_hard_val = 1.5 * jnp.maximum(GOAL_DEADLINE - t, 0.0) + GOAL_R - 0.06 - dist
    b_rl = jnp.where((t > t_rl + GOAL_HOLD) | done_new, jnp.inf, b_rl_val)
    b_hard = jnp.where((t > GOAL_DEADLINE + GOAL_HOLD) | done_new, jnp.inf, b_hard_val)

    until_on = jnp.any(~done_new[UNTIL_GOAL] & (t <= GOAL_DEADLINE[UNTIL_GOAL]) & ((UNTIL_FROM < 0) | done_new[jnp.maximum(UNTIL_FROM, 0)]))
    b_right = jnp.where(until_on, 0.2025 - jnp.square(x2 - 1.0), jnp.inf)

    b_lane = jnp.where(t >= LANE_FINAL, jnp.inf, 1.95 - jnp.square(x2 - 2.0))
    b_lane_final = jnp.where(t < LANE_FINAL, jnp.inf, 0.15 - jnp.square(x2 - 1.0))

    all_b = jnp.concatenate([b_safe, b_rl, b_hard, jnp.array([b_lane, b_lane_final, b_right])])
    h = jnp.min(all_b)
    h_safe = jnp.min(jnp.concatenate([b_safe, jnp.array([b_lane, b_lane_final])]))
    h_hard = jnp.minimum(jnp.minimum(h_safe, jnp.min(b_hard)), b_right)

    new_reach_flags = jnp.concatenate([done_new.astype(jnp.float32), start_new])
    return jnp.stack([h, h_hard, h_safe], axis=-1), new_reach_flags

@jax.jit
def h_x_jax(x, t, time_vars, reach_flags):
    hs, new_reach_flags = h_parts_jax(x, t, time_vars, reach_flags)
    return hs[..., 0], new_reach_flags
