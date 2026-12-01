# cbf_functions_rl.py
import numpy as np
import jax
import jax.numpy as jnp
from jax import nn as jax_nn

# until + stay task on the maze (RLtrain/config.py), geometry as MPPI/cbf_functions.py. Per goal, as simulation_maze_singledyn:
# b_rl converges at the planner's time t_rl (slope 1), b_hard at the deadline (slope 1.5), both to d <= r - 0.01. The stay goal G1
# keeps both for HOLD s after their convergence (TV-CBF of Always) and releases them once a HOLD s stay that started within
# [t_rl, deadline] is done; G1 (0.2 m robot margin) is kept out until G0 is reached or its deadline has passed.
# Reach flags carried through the MPPI rollouts: [G0 reached, start of the current stay in G1 (inf: none), G1 stay done, G2 reached]
OBS_CENTERS = jnp.array([[2.0, 1.0], [1.5, 4.25], [2.0, 7.0], [4.75, 7.0], [8.25, 4.0], [11.25, 3.5], [9.25, 5.5], [11.5, 9.0]])
OBS_EXTENTS = jnp.array([[1.0, 1.0], [1.5, 0.25], [1.0, 1.0], [0.25, 3.0], [0.25, 4.0], [0.75, 0.5], [0.75, 0.5], [0.5, 1.0]])
DYN_X, DYN_PHASE, DYN_RADIUS = jnp.array([7.3]), jnp.array([9.0]), 0.5
GOALS = jnp.array([[1.0, 3.0], [5.0, 3.0], [2.25, 9.0]])
GOAL_R = 0.6
DEADLINE = jnp.array([30.0, 35.0, 50.0])    # ends of the STL windows of G0 / G1 / G2 [s]
HOLD = 5.0                                  # stay length of G1 [s]
ROBOT_RADIUS = 0.2

INIT_REACH_FLAGS = jnp.array([0.0, jnp.inf, 0.0, 0.0])


@jax.jit
def h_parts_jax(x, t, time_vars, reach_flags):
    flag0, start1, flag1, flag2 = reach_flags[0] > 0.5, reach_flags[1], reach_flags[2] > 0.5, reach_flags[3] > 0.5
    pos = x[:2]

    # walls, moving obstacle, workspace
    d_static = jnp.abs(pos - OBS_CENTERS) - OBS_EXTENTS
    b_static = jnp.linalg.norm(jnp.maximum(d_static, 0.0), axis=1) + jnp.minimum(jnp.max(d_static, axis=1), 0.0) - ROBOT_RADIUS - 0.01
    dyn_y = 0.5 + 9.0 - jnp.abs(((0.4 * t + DYN_PHASE) % 18.0) - 9.0)
    b_dynamic = jnp.linalg.norm(pos - jnp.stack([DYN_X, dyn_y], axis=1), axis=1) - (ROBOT_RADIUS + DYN_RADIUS)
    d_ws = jnp.abs(pos - jnp.array([6.0, 5.0])) - jnp.array([6.0, 5.0])
    b_boundary = jnp.array([-(jnp.linalg.norm(jnp.maximum(d_ws, 0.0)) + jnp.minimum(jnp.max(d_ws), 0.0)) - ROBOT_RADIUS - 0.01])

    t_rl = jnp.round(time_vars[:3]) * 0.2
    d = jnp.linalg.norm(pos - GOALS, axis=1)
    inside = d <= GOAL_R - 0.01

    # G0 and G2: reached once inside within [t_rl, deadline]
    flag0_new = flag0 | ((t > t_rl[0] - 1e-4) & (t <= DEADLINE[0]) & inside[0])
    flag2_new = flag2 | ((t > t_rl[2] - 1e-4) & (t <= DEADLINE[2]) & inside[2])
    # G1: stay start = first step inside within [t_rl, deadline] (reset when G1 is left), done after HOLD s inside from it
    start1_new = jnp.where(inside[1], jnp.where(jnp.isinf(start1) & (t > t_rl[1] - 1e-4) & (t <= DEADLINE[1]), t, start1), jnp.inf)
    flag1_new = flag1 | (inside[1] & (t - start1_new >= HOLD - 1e-4))

    # funnels: the stay goal is held after convergence (min(t, T)), the others end there
    t_hold = jnp.array([t, jnp.minimum(t, t_rl[1]), t])
    t_hold_hard = jnp.array([t, jnp.minimum(t, DEADLINE[1]), t])
    b_rl_val = 1.0 * (t_rl - t_hold) + GOAL_R - 0.01 - d
    b_hard_val = 1.5 * (DEADLINE - t_hold_hard) + GOAL_R - 0.01 - d
    done = jnp.array([flag0_new, flag1_new, flag2_new])
    hold = jnp.array([0.0, HOLD, 0.0])
    b_rl = jnp.where((t > t_rl + hold) | done, jnp.inf, b_rl_val)
    b_hard = jnp.where((t > DEADLINE + hold) | done, jnp.inf, b_hard_val)

    # until: G1 kept out until G0 is reached or its deadline has passed
    b_avoid = jnp.where(flag0_new | (t > DEADLINE[0]), jnp.inf, d[1] - GOAL_R - ROBOT_RADIUS - 0.01)

    all_b = jnp.concatenate([b_static, b_dynamic, b_boundary, b_rl, b_hard, jnp.array([b_avoid])])
    h = jnp.min(all_b)
    h_safe = jnp.min(jnp.concatenate([b_static, b_dynamic, b_boundary]))
    h_hard = jnp.minimum(jnp.minimum(h_safe, jnp.min(b_hard)), b_avoid)

    new_reach_flags = jnp.array([flag0_new.astype(jnp.float32), start1_new, flag1_new.astype(jnp.float32), flag2_new.astype(jnp.float32)])
    return jnp.stack([h, h_hard, h_safe], axis=-1), new_reach_flags


@jax.jit
def h_x_jax(x, t, time_vars, reach_flags):
    hs, new_reach_flags = h_parts_jax(x, t, time_vars, reach_flags)
    return hs[..., 0], new_reach_flags
