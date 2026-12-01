# cbf_functions_rl.py
import jax
import jax.numpy as jnp
from cbf_functions import VEH, WORK, CHARGERS, R_DISC, HOLD_MARGIN, FUNNEL_SPEED, vehicle_xy, road_barrier

# simulation_vehicle_GFGorG with the planner (rlmppi.py; RLtrain/config.py GOAL_NAMES: W1, C1, W2, C2, W3, all holds of HOLD_S).
# Geometry as cbf_functions.py: the vehicles, the map, the work points and chargers (discs of R_DISC). The plan (rlmppi.py, every RL
# step) gives per goal the centre of its disc (a charge: the charger the planner chose, MPPI/rlmppi.py choose_chargers) and its start
# deadline [s] (the latest RL step at which its hold may start: a work goal its fixed time, C1 the end of its window, C2 also at
# most D + 1 steps after the actual start of C1). Per goal: b_rl converges at FUNNEL_SPEED to d <= r - HOLD_MARGIN at the planner's
# time t_rl = round(tau) * 0.2 s (rlmppi.py sets tau to the actual start once a hold starts) and holds it until t_rl + HOLD_S;
# b_hard converges to the same disc at the deadline. Both are off after their time, so no reach flags are needed. HOLD_MARGIN 0.35
# as the phase-0 funnels (0.06 left the robot at the edge of the holds). Safety as cbf_functions.py: vehicles 1.105 m, the map 0.6 m
N_GOALS = 5
HOLD_S = 4.0
WORK_XY = jnp.array(list(WORK.values()))
CHARGER_XY = jnp.array(list(CHARGERS.values()))


@jax.jit
def h_parts_jax(x, t, time_vars, plan):
    # plan (N_GOALS, 3): [centre x, centre y, start deadline s]; returned unchanged (the rollouts carry it as the reach flags were)
    x1 = x[0]
    x2 = x[1]

    vx, vy = vehicle_xy(t)
    b_safe = -1.22 + jnp.square(x1 - vx) + jnp.square(x2 - vy)
    b_road = road_barrier(x1, x2)

    t_rl = jnp.round(time_vars[:N_GOALS]) * 0.2
    d = jnp.sqrt(jnp.square(x1 - plan[:, 0]) + jnp.square(x2 - plan[:, 1]))
    r = R_DISC - HOLD_MARGIN
    b_rl = jnp.where(t > t_rl + HOLD_S + 1e-4, jnp.inf, FUNNEL_SPEED * jnp.maximum(t_rl - t, 0.0) + r - d)
    b_hard = jnp.where(t > plan[:, 2] + 1e-4, jnp.inf, FUNNEL_SPEED * jnp.maximum(plan[:, 2] - t, 0.0) + r - d)

    h_safe = jnp.minimum(jnp.min(b_safe), b_road)
    h_hard = jnp.minimum(h_safe, jnp.min(b_hard))
    h = jnp.minimum(h_hard, jnp.min(b_rl))
    return jnp.stack([h, h_hard, h_safe], axis=-1), plan


@jax.jit
def h_x_jax(x, t, time_vars, plan):
    hs, plan = h_parts_jax(x, t, time_vars, plan)
    return hs[..., 0], plan
