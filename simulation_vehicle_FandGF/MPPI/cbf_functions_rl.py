# cbf_functions_rl.py
import jax
import jax.numpy as jnp
from cbf_functions import VEH, GOAL_A, GOAL_B, GOAL_PAIR, _dist, vehicle_xy, road_barrier

# simulation_vehicle_FandGF with the planner (rlmppi.py; RLtrain/config.py GOAL_NAMES: F1, M1, F2, M2, F3, M3, F4). Geometry as
# cbf_functions.py: the vehicles, the region pair of each goal (F goals: two discs moving across their road, the goal is their lens;
# M1-M3: φ9 alone), the map. Per goal, on the farther of its regions: b_rl converges at the planner's time t_rl = round(tau) * 0.2 s,
# b_hard at the goal's deadline, both to d <= r - 0.06, so at those times the robot is inside the lens (or φ9). Both shrink at
# FUNNEL_SPEED = 3 m/s, the speed limit: they only bind once the goal can no longer be reached in time at full speed (the legs between
# the centre and the F goals are about 10 m and the planner may put 4 s between them: the overtake configs' 2 / 1.5 m/s made the
# robot leave the centre before its planned M time, rlmppi.py seeds 2 and 5).
# Deadlines: the ends of the goal windows (RLtrain/config.py CUSTOM_TIME_WINDOWS, checked in rlmppi.py). Reach flags carried through
# the rollouts: done (7); a goal is done once inside within [t_rl, deadline], and its funnels are released then (and after the
# deadline). Safety as cbf_functions.py: vehicles 1.105 m, the map ROAD_CLEAR 0.6 m.
GOAL_DEADLINE = jnp.array([8.0, 23.8, 24.0, 39.8, 40.0, 55.8, 56.0])
N_GOALS = 7
FUNNEL_SPEED = 3.0

INIT_REACH_FLAGS = jnp.zeros(N_GOALS)


@jax.jit
def h_parts_jax(x, t, time_vars, reach_flags):
    x1 = x[0]
    x2 = x[1]

    vx, vy = vehicle_xy(t)
    b_safe = -1.22 + jnp.square(x1 - vx) + jnp.square(x2 - vy)
    b_road = road_barrier(x1, x2)

    done = reach_flags > 0.5
    t_rl = jnp.round(time_vars[:N_GOALS]) * 0.2
    da = _dist(x1, x2, GOAL_A, t)
    db = jnp.where(GOAL_PAIR, _dist(x1, x2, GOAL_B, t), da)
    d = jnp.maximum(da, db)
    r = GOAL_A[:, 2] - 0.06
    in_win = (t > t_rl - 1e-4) & (t <= GOAL_DEADLINE)
    done_new = done | (in_win & (d <= r))

    b_rl = jnp.where((t > t_rl) | done_new, jnp.inf, FUNNEL_SPEED * jnp.maximum(t_rl - t, 0.0) + r - d)
    b_hard = jnp.where((t > GOAL_DEADLINE) | done_new, jnp.inf, FUNNEL_SPEED * jnp.maximum(GOAL_DEADLINE - t, 0.0) + r - d)

    h_safe = jnp.minimum(jnp.min(b_safe), b_road)
    h_hard = jnp.minimum(h_safe, jnp.min(b_hard))
    h = jnp.minimum(h_hard, jnp.min(b_rl))
    return jnp.stack([h, h_hard, h_safe], axis=-1), done_new.astype(jnp.float32)


@jax.jit
def h_x_jax(x, t, time_vars, reach_flags):
    hs, new_reach_flags = h_parts_jax(x, t, time_vars, reach_flags)
    return hs[..., 0], new_reach_flags
