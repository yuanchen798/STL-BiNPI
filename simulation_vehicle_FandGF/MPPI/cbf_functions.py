# cbf_functions.py
import numpy as np
import jax
import jax.numpy as jnp
from jax import nn as jax_nn

# simulation_vehicle_FandGF (RLtrain/config.py GOAL_NAMES: F1, M1, F2, M2, F3, M3, F4; map, regions and vehicles as RLtrain/config.py
# and envs/scenarios.py). A funnel per region of a goal converges to it at the goal's deadline (d <= r - 0.06), so at the deadline
# the robot is inside both regions of an F goal (the lens of its pair); a goal's funnels are released after its deadline. Vehicles
# 1.105 m (as the overtake configs), the map 0.6 m (signed distance to the outside of the square and to the blocks, RLtrain/config.py
# ROAD_CLEAR). Without a planner, the deadlines are one allocation that satisfies the GF constraints: M1 in [8, 24] s,
# M2 - M1 <= 16.2 s, M3 - M2 <= 16.2 s, M3 >= 39 s; F goals at the crossings of their pair. mppi.py seeds 0-9: 10/10, robustness
# 0.012-0.067 (median 0.035), the legs back to the centre driven in reverse (about 16-18 s per run)
VEH = jnp.array([    # [start x, start y, dir x, dir y, length, speed, s0, r], back and forth along the track
    [2.0, 1.0, 1.0, 0.0, 20.0, 0.8, 24.4, 0.5],
    [23.0, 2.0, 0.0, 1.0, 20.0, 0.7, 13.9, 0.5],
    [2.0, 23.0, 1.0, 0.0, 20.0, 0.7, 2.7, 0.5],
    [1.0, 2.0, 0.0, 1.0, 20.0, 0.6, 17.0, 0.5],
])
P1, P2 = (12.0, 2.0, 0.75, 1.0, 8.0, 3.0, 1), (12.0, 2.0, 0.75, -1.0, 8.0, 3.0, 1)
P3, P4 = (22.0, 12.0, 0.75, -1.0, 8.0, 3.0, 0), (22.0, 12.0, 0.75, 1.0, 8.0, 3.0, 0)
P5, P6 = (12.0, 22.0, 0.75, 1.0, 8.0, 3.0, 1), (12.0, 22.0, 0.75, -1.0, 8.0, 3.0, 1)
P7, P8 = (2.0, 12.0, 0.75, -1.0, 8.0, 3.0, 0), (2.0, 12.0, 0.75, 1.0, 8.0, 3.0, 0)
BAY = (12.0, 12.0, 0.5, 0.0, 1.0, 0.0, 0)
GOAL_A = jnp.array([P1, BAY, P3, BAY, P5, BAY, P7])    # [x, y, r, amplitude, period, phase, axis]
GOAL_B = jnp.array([P2, BAY, P4, BAY, P6, BAY, P8])
GOAL_PAIR = jnp.array([True, False, True, False, True, False, True])    # region b differs from region a
GOAL_DEADLINE = jnp.array([7.0, 15.4, 23.0, 31.0, 39.0, 46.6, 55.0])
FUNNEL_SLOPE = 1.5
MAP_SIZE = 24.0
BLOCKS = jnp.array([[4.0, 10.0, 4.0, 10.0], [14.0, 20.0, 4.0, 10.0], [4.0, 10.0, 14.0, 20.0], [14.0, 20.0, 14.0, 20.0]])
ROAD_CLEAR = 0.6


def _tri(u):
    return 1.0 - 4.0 * jnp.abs(jnp.mod(u + 0.25, 1.0) - 0.5)


def _dist(x1, x2, R, t):
    off = R[:, 3] * _tri((t - R[:, 5]) / R[:, 4])
    gx = R[:, 0] + jnp.where(R[:, 6] == 0, off, 0.0)
    gy = R[:, 1] + jnp.where(R[:, 6] == 1, off, 0.0)
    return jnp.sqrt(jnp.square(x1 - gx) + jnp.square(x2 - gy))


def vehicle_xy(t):
    L = VEH[:, 4]
    u = jnp.mod(VEH[:, 6] + VEH[:, 5] * t, 2 * L)
    s = jnp.where(u <= L, u, 2 * L - u)
    return VEH[:, 0] + VEH[:, 2] * s, VEH[:, 1] + VEH[:, 3] * s


def road_barrier(x1, x2):
    # signed distance to the outside of the map (spec.py road_margin) minus ROAD_CLEAR
    qx = jnp.abs(x1 - (BLOCKS[:, 0] + BLOCKS[:, 1]) / 2) - (BLOCKS[:, 1] - BLOCKS[:, 0]) / 2
    qy = jnp.abs(x2 - (BLOCKS[:, 2] + BLOCKS[:, 3]) / 2) - (BLOCKS[:, 3] - BLOCKS[:, 2]) / 2
    sd_blocks = jnp.sqrt(jnp.square(jnp.maximum(qx, 0.0)) + jnp.square(jnp.maximum(qy, 0.0))) + jnp.minimum(jnp.maximum(qx, qy), 0.0)
    sd = jnp.minimum(jnp.minimum(jnp.minimum(x1, MAP_SIZE - x1), jnp.minimum(x2, MAP_SIZE - x2)), jnp.min(sd_blocks))
    return sd - ROAD_CLEAR


@jax.jit
def h_parts_jax(x, t):
    x1 = x[0]
    x2 = x[1]

    vx, vy = vehicle_xy(t)
    b_safe = -1.22 + jnp.square(x1 - vx) + jnp.square(x2 - vy)

    funnel = FUNNEL_SLOPE * jnp.maximum(GOAL_DEADLINE - t, 0.0) - 0.06
    b_a = funnel + GOAL_A[:, 2] - _dist(x1, x2, GOAL_A, t)
    b_b = funnel + GOAL_B[:, 2] - _dist(x1, x2, GOAL_B, t)
    done = t > GOAL_DEADLINE
    b_a = jnp.where(done, jnp.inf, b_a)
    b_b = jnp.where(done | ~GOAL_PAIR, jnp.inf, b_b)

    b_road = road_barrier(x1, x2)

    all_neg_b = jnp.concatenate([-b_safe, jnp.array([-b_road]), -b_a, -b_b])
    alpha = 500.0
    h = -jax_nn.logsumexp(all_neg_b * alpha) / alpha
    h_safe = jnp.minimum(jnp.min(b_safe), b_road)
    return jnp.stack([h, h_safe])

@jax.jit
def h_x_jax(x, t):
    return h_parts_jax(x, t)[0]


def h_x_numpy(x, t):
    return float(h_x_jax(jnp.asarray(x), t))
