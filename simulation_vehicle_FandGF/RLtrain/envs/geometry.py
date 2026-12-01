import jax.numpy as jnp
from config import TGPOConfig

# geometry of simulation_vehicle_FandGF in JAX, shared by envs/logic.py, envs/rewards.py and utils/stljax_evaluator.py (the same
# formulas as spec.py and MPPI/cbf_functions.py). Subgoal rows: [x, y, r, time index, amplitude, period, phase, axis] of region a,
# then the seven of region b. Vehicle rows: [start x, start y, dir x, dir y, length, speed, s0, r], back and forth along the track
BLOCKS = jnp.array(TGPOConfig.BLOCKS)


def tri(u):
    # triangle wave, tri(0) = 0 rising, period 1, values in [-1, 1]
    return 1.0 - 4.0 * jnp.abs(jnp.mod(u + 0.25, 1.0) - 0.5)


def region_center(reg, t):
    # reg (..., 7) [x, y, r, amplitude, period, phase, axis]: the centre moves along its axis (0: x, 1: y)
    off = reg[..., 3] * tri((t - reg[..., 5]) / reg[..., 4])
    return reg[..., 0] + jnp.where(reg[..., 6] == 0, off, 0.0), reg[..., 1] + jnp.where(reg[..., 6] == 1, off, 0.0)


def regions(g):
    # the two regions of subgoal row(s) g (..., 15)
    return jnp.concatenate([g[..., 0:3], g[..., 4:8]], axis=-1), g[..., 8:15]


def region_dists(g, pos, t):
    # distances of pos (..., 2) to the centres of the two regions of g at time t, and their radii
    ra, rb = regions(g)
    (ax, ay), (bx, by) = region_center(ra, t), region_center(rb, t)
    da = jnp.sqrt((pos[..., 0] - ax) ** 2 + (pos[..., 1] - ay) ** 2)
    db = jnp.sqrt((pos[..., 0] - bx) ** 2 + (pos[..., 1] - by) ** 2)
    return da, db, ra[..., 2], rb[..., 2]


def goal_margin(g, pos, t):
    # radius - distance, inside both regions (the smaller margin)
    da, db, r_a, r_b = region_dists(g, pos, t)
    return jnp.minimum(r_a - da, r_b - db)


def vehicle_xy(veh, t):
    # positions (..., n, 2) of the vehicles veh (n, 8) at times t (...)
    t = jnp.asarray(t)[..., None]
    L = veh[:, 4]
    u = jnp.mod(veh[:, 6] + veh[:, 5] * t, 2 * L)
    s = jnp.where(u <= L, u, 2 * L - u)
    return jnp.stack([veh[:, 0] + veh[:, 2] * s, veh[:, 1] + veh[:, 3] * s], axis=-1)


def road_sd(pos):
    # signed distance of pos (..., 2) to the outside of the map: the square [0, MAP_SIZE]^2 without the blocks
    x, y, size = pos[..., 0], pos[..., 1], TGPOConfig.MAP_SIZE
    qx = jnp.abs(x[..., None] - (BLOCKS[:, 0] + BLOCKS[:, 1]) / 2) - (BLOCKS[:, 1] - BLOCKS[:, 0]) / 2
    qy = jnp.abs(y[..., None] - (BLOCKS[:, 2] + BLOCKS[:, 3]) / 2) - (BLOCKS[:, 3] - BLOCKS[:, 2]) / 2
    sd_blocks = jnp.sqrt(jnp.maximum(qx, 0.0) ** 2 + jnp.maximum(qy, 0.0) ** 2) + jnp.minimum(jnp.maximum(qx, qy), 0.0)
    return jnp.minimum(jnp.minimum(jnp.minimum(x, size - x), jnp.minimum(y, size - y)), jnp.min(sd_blocks, axis=-1))
