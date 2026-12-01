import jax
import jax.numpy as jnp
import numpy as np
from functools import partial
from config import TGPOConfig
from envs.geometry import region_dists, vehicle_xy, road_sd, N_REG


class STLEvaluator:
    """robustness of simulation_vehicle_GorFGor on the RL samples (time k * DT), exact min / max as spec.py:
      G_[8,12](P_SE ∨ P_NW) ∧ F_[14,20] G_[0,4](C) ∧ G_[26,30](P_C ∨ P_SW) ∧ F_[32,38] G_[0,4](C) ∧ G_[42,46](P_NW ∨ P_NE)
      ∧ G vehicles ∧ G road,   C = C_S ∨ C_E ∨ C_N ∨ C_W
    on the specification itself (TGPOConfig.TASKS), not the decomposition: a disjunction's margin is the largest of its regions; G the
    smallest over the window, FG the largest over the starts in the window of the smallest over [s, s + HOLD]. Safety with the
    training thresholds (TGPOConfig.VEH_SAFE, ROAD_CLEAR; spec.py uses 1.0 / 0.5), read when the evaluator is built. Radii as given in the subgoal rows (the curriculum's), the disjunctions from their masks"""

    def __init__(self, obstacles_params, subgoals):
        self.veh = jnp.asarray(obstacles_params)
        sg = np.asarray(subgoals)
        self.T = int(TGPOConfig.TIME_SCALE)
        self.times = jnp.arange(self.T) * TGPOConfig.DT
        self.H = int(TGPOConfig.HOLD)
        # per term: radius, disjunction mask, kind, window (subgoal row k is term k)
        self.terms = [(float(sg[k, 2]), jnp.asarray(sg[k, 4:4 + N_REG] > 0.5), kind, lo, hi)
                      for k, (_, kind, _, lo, hi) in enumerate(TGPOConfig.TASKS)]
        self.veh_safe, self.road_clear = TGPOConfig.VEH_SAFE, TGPOConfig.ROAD_CLEAR

    def evaluate_single(self, trajectory):
        pos = trajectory[:, :2]
        vxy = vehicle_xy(self.veh, self.times)    # (T, n, 2)
        safe = jnp.min(jnp.sqrt(jnp.sum((pos[:, None, :] - vxy) ** 2, axis=-1)) - self.veh_safe)
        road = jnp.min(road_sd(pos) - self.road_clear)
        scores = [safe, road]
        d = region_dists(pos)    # (T, regions)
        for r, mask, kind, lo, hi in self.terms:
            m = jnp.max(jnp.where(mask, r - d, -jnp.inf), axis=-1)
            if kind == "G":
                scores.append(jnp.min(m[lo:hi + 1]))
            else:
                idx = jnp.arange(lo, hi + 1)[:, None] + jnp.arange(self.H + 1)[None, :]
                scores.append(jnp.max(jnp.min(m[idx], axis=1)))
        return jnp.min(jnp.stack(scores))

    @partial(jax.jit, static_argnums=(0,))
    def evaluate(self, batch_trajectories):
        """batch_trajectories: (Batch, T, 4)"""
        return jax.vmap(self.evaluate_single)(batch_trajectories)
