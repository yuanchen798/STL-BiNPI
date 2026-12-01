# cbf_functions.py
import numpy as np
import jax
import jax.numpy as jnp
from jax import nn as jax_nn

# until + stay task on the maze (RLtrain/config.py): (not G1) U G0, F G_[0,5s] G1, F G2. Walls as simulation_maze_singledyn
# except Obs 4 (its part y 2-4 removed, G1 there); one moving obstacle, the second one of simulation_maze_dualdyn.
# Goals keep the maze funnels (slope 2 m/s to d <= r - 0.01 at the deadline); G1's funnel converges at its deadline and is
# held for HOLD s (TV-CBF of Always) before it is released; G1 (0.2 m robot margin) is kept out of until G0's deadline.
OBS_CENTERS = jnp.array([[2.0, 1.0], [1.5, 4.25], [2.0, 7.0], [4.75, 7.0], [8.25, 4.0], [11.25, 3.5], [9.25, 5.5], [11.5, 9.0]])
OBS_EXTENTS = jnp.array([[1.0, 1.0], [1.5, 0.25], [1.0, 1.0], [0.25, 3.0], [0.25, 4.0], [0.75, 0.5], [0.75, 0.5], [0.5, 1.0]])
DYN_X, DYN_PHASE, DYN_RADIUS = jnp.array([7.3]), jnp.array([9.0]), 0.5
GOALS = jnp.array([[1.0, 3.0], [5.0, 3.0], [2.25, 9.0]])
GOAL_R = 0.6
DEADLINE = jnp.array([30.0, 35.0, 50.0])    # ends of the STL windows of G0 / G1 / G2 [s]
HOLD = 5.0                                  # stay length of G1 [s]
ROBOT_RADIUS = 0.2


@jax.jit
def h_parts_jax(x, t):
    pos = x[:2]

    # walls (signed distance to the boxes)
    d_static = jnp.abs(pos - OBS_CENTERS) - OBS_EXTENTS
    b_static = jnp.linalg.norm(jnp.maximum(d_static, 0.0), axis=1) + jnp.minimum(jnp.max(d_static, axis=1), 0.0) - ROBOT_RADIUS - 0.01

    # moving obstacle (triangle wave between y 0.5 and 9.5 at 0.4 m/s)
    dyn_y = 0.5 + 9.0 - jnp.abs(((0.4 * t + DYN_PHASE) % 18.0) - 9.0)
    b_dynamic = jnp.linalg.norm(pos - jnp.stack([DYN_X, dyn_y], axis=1), axis=1) - (ROBOT_RADIUS + DYN_RADIUS) - 0.01

    # workspace [0, 12] x [0, 10]
    d_ws = jnp.abs(pos - jnp.array([6.0, 5.0])) - jnp.array([6.0, 5.0])
    b_boundary = jnp.array([-(jnp.linalg.norm(jnp.maximum(d_ws, 0.0)) + jnp.minimum(jnp.max(d_ws), 0.0)) - ROBOT_RADIUS - 0.01])

    # goals: G0 released after its deadline, G1 held for HOLD s after its deadline, G2 to the end
    d_goal = jnp.linalg.norm(pos - GOALS, axis=1)
    b_goal_raw = 2.0 * (DEADLINE - jnp.minimum(t, DEADLINE)) + GOAL_R - 0.01 - d_goal
    release = jnp.array([DEADLINE[0], DEADLINE[1] + HOLD, jnp.inf])
    b_goals = jnp.where(t > release, jnp.inf, b_goal_raw)

    # until: G1 kept out (goal radius + robot margin) until G0's deadline (by time only)
    b_avoid = jnp.where(t > DEADLINE[0], jnp.inf, d_goal[1] - GOAL_R - ROBOT_RADIUS - 0.01)

    all_b = jnp.concatenate([b_static, b_dynamic, b_boundary, b_goals, jnp.array([b_avoid])])
    alpha = 500.0
    h = -jax_nn.logsumexp(-all_b * alpha) / alpha
    h_safe = jnp.min(jnp.concatenate([b_static, b_dynamic, b_boundary]))
    return jnp.stack([h, h_safe])


@jax.jit
def h_x_jax(x, t):
    return h_parts_jax(x, t)[0]


def h_x_numpy(x, t):
    return float(h_x_jax(jnp.asarray(x), t))
