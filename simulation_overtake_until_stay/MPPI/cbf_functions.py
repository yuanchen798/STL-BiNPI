# cbf_functions.py
import numpy as np
import jax
import jax.numpy as jnp
from jax import nn as jax_nn

# until + stay overtaking (RLtrain/config.py GOAL_NAMES: N0, G0, G1, N2, G2, G3; the regions move with their vehicles).
# A funnel per goal converges to it at its deadline (end of its STL window, d <= r - 0.06); the held goals G0 / G2 keep the
# converged funnel for GOAL_HOLD s (TV-CBF of Always) before it is released. The right lane (|y - 1| <= 0.45, inside the
# final lane keeping 0.5 - |y - 1|) is enforced while the untils run: until N0 is due, and from G1's deadline until N2 is due.
# Margins as in simulation_overtake_normal (comparability). Tested with mppi.py, seeds 0-9: funnel end d <= r - 0.2
# and |y - 1| <= 0.35 doubled the noise-free robustness (0.06 -> 0.12) and raised nop 0.2 from 5/10 to 9/10 (normal: 9/10).
OBS_X0 = jnp.array([4.0, 8.0, 12.0, 16.0])
OBS_Y = jnp.array([1.0, 3.0, 1.0, 3.0])
OBS_VX = jnp.array([0.5, 0.5, 0.8, 1.0])
GOAL_OFFSET = jnp.array([-2.0, 2.0, 2.0, -2.0, 2.0, 2.0])
GOAL_Y = jnp.array([1.0, 3.0, 1.0, 1.0, 3.0, 1.0])
GOAL_R = jnp.array([0.75, 0.5, 0.5, 0.75, 0.5, 0.5])
GOAL_REF = jnp.array([0, 0, 1, 2, 2, 3])
GOAL_DEADLINE = jnp.array([4.4, 9.0, 18.0, 24.0, 30.0, 45.0])
GOAL_HOLD = jnp.array([0.0, 2.0, 0.0, 0.0, 2.0, 0.0])
FUNNEL_SLOPE = 1.5
UNTIL_ON = jnp.array([[0.0, 4.4], [18.0, 24.0]])
LANE_FINAL = 45.0


@jax.jit
def h_parts_jax(x, t):
    x1 = x[0]
    x2 = x[1]

    x_obs_t = OBS_X0 + OBS_VX * t
    b_safe = -1.22 + jnp.square(x1 - x_obs_t) + jnp.square(x2 - OBS_Y)

    d_goal = jnp.sqrt(jnp.square(x1 - (x_obs_t[GOAL_REF] + GOAL_OFFSET)) + jnp.square(x2 - GOAL_Y))
    b_goal_raw = FUNNEL_SLOPE * jnp.maximum(GOAL_DEADLINE - t, 0.0) + GOAL_R - 0.06 - d_goal
    b_goal = jnp.where(t > GOAL_DEADLINE + GOAL_HOLD, jnp.inf, b_goal_raw)

    b_lane = jnp.where(t >= LANE_FINAL, jnp.inf, 1.95 - jnp.square(x2 - 2.0))
    b_lane_final = jnp.where(t < LANE_FINAL, jnp.inf, 0.15 - jnp.square(x2 - 1.0))
    until_on = jnp.any((t >= UNTIL_ON[:, 0]) & (t <= UNTIL_ON[:, 1]))
    b_right = jnp.where(until_on, 0.2025 - jnp.square(x2 - 1.0), jnp.inf)

    all_neg_b = jnp.concatenate([-b_safe, jnp.array([-b_lane]), -b_goal, jnp.array([-b_lane_final, -b_right])])
    alpha = 500.0
    h = -jax_nn.logsumexp(all_neg_b * alpha) / alpha
    h_safe = jnp.min(jnp.concatenate([b_safe, jnp.array([b_lane, b_lane_final])]))
    return jnp.stack([h, h_safe])

@jax.jit
def h_x_jax(x, t):
    return h_parts_jax(x, t)[0]


def h_x_numpy(x, t):
    return float(h_x_jax(jnp.asarray(x), t))
