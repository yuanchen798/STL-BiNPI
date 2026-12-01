import jax.numpy as jnp
from config import TGPOConfig

# geometry of simulation_vehicle_GorFGor in JAX, shared by envs/logic.py, envs/rewards.py and utils/stljax_evaluator.py (the same
# formulas as spec.py and MPPI/cbf_functions.py). Subgoal rows (envs/scenarios.py): [0, 0, r, time index, mask of the disjunction
# (len(REGIONS)), mask of the reward set (len(REGIONS))]. Vehicle rows: [start x, start y, dir x, dir y, length, speed, s0, r], back
# and forth along the track
BLOCKS = jnp.array(TGPOConfig.BLOCKS)
REGION_XY = jnp.array([[x, y] for _, x, y in TGPOConfig.REGIONS])
N_REG = len(TGPOConfig.REGIONS)


def region_dists(pos):
    # distances (..., n regions) of pos (..., 2) to the region centres
    return jnp.sqrt(jnp.sum((pos[..., None, :] - REGION_XY) ** 2, axis=-1))


def goal_margin(g, pos):
    # radius - distance to the nearest region of the goal's disjunction (any one counts)
    d = jnp.min(jnp.where(g[..., 4:4 + N_REG] > 0.5, region_dists(pos), jnp.inf), axis=-1)
    return g[..., 2] - d


def reward_dist(g, pos):
    # distance for the shaping: the nearest region of the goal's reward set
    return jnp.min(jnp.where(g[..., 4 + N_REG:4 + 2 * N_REG] > 0.5, region_dists(pos), jnp.inf), axis=-1)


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
