# cbf_functions.py
import numpy as np
import jax
import jax.numpy as jnp
from jax import nn as jax_nn

# FUFG overtaking (RLtrain/config.py GOAL_NAMES: N0, G0, G1, N2a, G2, N2b, G3; regions move with their reference: the vehicles
# O0-O3, for N2a / N2b the right-lane slot N2 = its virtual reference REF 4, x = -2 + 1.3 t). A funnel per goal converges to it
# at its deadline (d <= r - 0.06); the held goals G0 / G2 keep the converged funnel for GOAL_HOLD s (TV-CBF of Always) before it
# is released. The right lane (|y - 1| <= 0.45, inside the final lane keeping 0.5 - |y - 1|) is enforced until N0 is due.
# Margins as in simulation_overtake_until_stay. The FUFG until couples the times of G1, N2a, G2 and N2b (RLtrain/config.py FUFG);
# without a planner, the deadlines are one allocation that satisfies it: N2a - G1 in [4, 12] s, G2 - G1 in [11, 16] s,
# N2b >= G2 + 2 s and >= G1 + 15 s, at most 8 s outside the slot between N2a and N2b (on the 0.2 s samples N2b - N2a <= 8.2 s,
# the windows are inclusive). Tested with mppi.py, seeds 0-9:
# G1 / N2a / G2 / N2b = 16.5 / 24.5 / 28 / 32 s 10/10, robustness 0.043-0.109 (mean 0.063), time outside the slot 7.0-7.4 s;
# 17 / 25 / 28.5 / 32.5 s 10/10, 0.020-0.100 (mean 0.062)
REF_X0 = jnp.array([4.0, 8.0, 12.0, 16.0, -2.0])
REF_VX = jnp.array([0.5, 0.5, 0.8, 1.0, 1.3])
N_VEH = 4
OBS_Y = jnp.array([1.0, 3.0, 1.0, 3.0])
GOAL_OFFSET = jnp.array([-2.0, 2.0, 2.0, 0.0, 2.0, 0.0, 2.0])
GOAL_Y = jnp.array([1.0, 3.0, 1.0, 1.0, 3.0, 1.0, 1.0])
GOAL_R = jnp.array([0.75, 0.5, 0.5, 0.75, 0.5, 0.75, 0.5])
GOAL_REF = jnp.array([0, 0, 1, 4, 2, 4, 3])
GOAL_DEADLINE = jnp.array([4.4, 9.0, 16.5, 24.5, 28.0, 32.0, 45.0])
GOAL_HOLD = jnp.array([0.0, 2.0, 0.0, 0.0, 2.0, 0.0, 0.0])
FUNNEL_SLOPE = 1.5
UNTIL_ON = jnp.array([[0.0, 4.4]])
LANE_FINAL = 45.0


@jax.jit
def h_parts_jax(x, t):
    x1 = x[0]
    x2 = x[1]

    ref_x_t = REF_X0 + REF_VX * t
    b_safe = -1.22 + jnp.square(x1 - ref_x_t[:N_VEH]) + jnp.square(x2 - OBS_Y)

    d_goal = jnp.sqrt(jnp.square(x1 - (ref_x_t[GOAL_REF] + GOAL_OFFSET)) + jnp.square(x2 - GOAL_Y))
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
