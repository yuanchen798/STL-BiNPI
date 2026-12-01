# cbf_functions.py
import jax
import jax.numpy as jnp
from jax import nn as jax_nn

# simulation_vehicle_GFGorG (map, vehicles, work points and chargers as RLtrain/config.py and envs/scenarios.py). Without a planner
# (phase 0): one fixed allocation of five holds, each in a region during [HOLD_T0, HOLD_T1]: work P_SE [8, 12] s, a charge [16, 20] s,
# work P_C [26, 30] s, a charge [34, 38] s, work P_NW [42, 46] s. The charges start at 16 s <= D = 20 s and 34 s >= T = 30 s, 18 s apart
# (limit 20.2 s), and last H = 4 s. A charge may use any of the four chargers (default: MPPI picks, as simulation_vehicle_GorFGor's
# baseline) or a given one (set_plan, mppi.py --chargers). A funnel per region converges at FUNNEL_SPEED, reaching d <= r - HOLD_MARGIN
# at HOLD_T0, and holds it until HOLD_T1; a hold's funnel is the largest over its regions (inside any of them), released after
# HOLD_T1. mppi.py seeds 0-9 (CPU): default 4/10, the other 6 go back to C_S for the second charge (the trap); --chargers C_E C_N
# 10/10, median robustness 0.159. HOLD_MARGIN 0.35: with 0.06 (simulation_vehicle_FandGF's funnels) the robot sat at the edge of the holds, robustness
# 0.000 ... -0.056 in 3 of 20 runs (phase-0 scratch). Vehicles 1.105 m (as the overtake configs), the map 0.6 m (signed distance to the
# outside of the square and to the blocks, RLtrain/config.py ROAD_CLEAR)
VEH = jnp.array([    # [start x, start y, dir x, dir y, length, speed, s0, r], back and forth along the track
    [2.0, 1.0, 1.0, 0.0, 20.0, 0.8, 24.4, 0.5],
    [23.0, 2.0, 0.0, 1.0, 20.0, 0.7, 13.9, 0.5],
    [2.0, 23.0, 1.0, 0.0, 20.0, 0.7, 2.7, 0.5],
    [1.0, 2.0, 0.0, 1.0, 20.0, 0.6, 17.0, 0.5],
])
WORK = {"P_SE": (22.0, 2.0), "P_C": (12.0, 12.0), "P_NW": (2.0, 22.0)}
CHARGERS = {"C_S": (12.0, 3.0), "C_E": (21.0, 12.0), "C_N": (12.0, 21.0), "C_W": (3.0, 12.0)}
R_DISC = 0.75    # work points and chargers
MAP_SIZE = 24.0
BLOCKS = jnp.array([[4.0, 10.0, 4.0, 10.0], [14.0, 20.0, 4.0, 10.0], [4.0, 10.0, 14.0, 20.0], [14.0, 20.0, 14.0, 20.0]])
ROAD_CLEAR = 0.6
FUNNEL_SPEED = 3.0
HOLD_MARGIN = 0.35
HOLD_T0 = jnp.array([8.0, 16.0, 26.0, 34.0, 42.0])
HOLD_T1 = jnp.array([12.0, 20.0, 30.0, 38.0, 46.0])
REGIONS = {**WORK, **CHARGERS}
REGION_XY = jnp.array(list(REGIONS.values()))
PLAN = None         # the regions of the five holds
HOLD_MASK = None    # (holds, regions): the regions a hold may use


def set_plan(c1=None, c2=None):
    # the chargers of the two charges; None: any of the four (MPPI picks). Call before the first MPPI step: the jitted functions take
    # HOLD_MASK when they are traced
    global PLAN, HOLD_MASK
    every = tuple(CHARGERS)
    PLAN = (("P_SE",), every if c1 is None else (c1,), ("P_C",), every if c2 is None else (c2,), ("P_NW",))
    HOLD_MASK = jnp.array([[n in h for n in REGIONS] for h in PLAN])


set_plan()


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

    d = jnp.sqrt(jnp.square(x1 - REGION_XY[:, 0]) + jnp.square(x2 - REGION_XY[:, 1]))    # (regions,)
    b_reg = FUNNEL_SPEED * jnp.maximum(HOLD_T0 - t, 0.0)[:, None] + R_DISC - HOLD_MARGIN - d[None, :]    # (holds, regions)
    b_hold = jnp.max(jnp.where(HOLD_MASK, b_reg, -jnp.inf), axis=1)    # a hold in any of its regions
    b_hold = jnp.where(t > HOLD_T1, jnp.inf, b_hold)

    b_road = road_barrier(x1, x2)

    all_neg_b = jnp.concatenate([-b_safe, jnp.array([-b_road]), -b_hold])
    alpha = 500.0
    h = -jax_nn.logsumexp(all_neg_b * alpha) / alpha
    h_safe = jnp.minimum(jnp.min(b_safe), b_road)
    return jnp.stack([h, h_safe])

@jax.jit
def h_x_jax(x, t):
    return h_parts_jax(x, t)[0]


def h_x_numpy(x, t):
    return float(h_x_jax(jnp.asarray(x), t))
