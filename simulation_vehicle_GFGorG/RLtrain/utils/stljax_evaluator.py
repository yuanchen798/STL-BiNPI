import jax
import jax.numpy as jnp
import numpy as np
from functools import partial
from config import TGPOConfig
from envs.geometry import charger_dists, vehicle_xy, road_sd


class STLEvaluator:
    """robustness of simulation_vehicle_GFGorG on the RL samples (time k * DT), exact min / max as spec.py:
      G_[w1] P_SE ∧ G_[w2] P_C ∧ G_[w3] P_NW ∧ G_[0,T] F_[0,D] G_[0,H] (C_S ∨ C_E ∨ C_N ∨ C_W) ∧ G vehicles ∧ G road
    on the specification itself, not the decomposition (any number of charges counts). Safety with the training thresholds
    (TGPOConfig.VEH_SAFE, ROAD_CLEAR; spec.py uses 1.0 / 0.5), read when the evaluator is built. Radii as given in the subgoal rows (the curriculum's): the work rows, and the chargers from the first charge row"""

    def __init__(self, obstacles_params, subgoals):
        self.veh = jnp.asarray(obstacles_params)
        sg = np.asarray(subgoals)
        self.T = int(TGPOConfig.TIME_SCALE)
        self.times = jnp.arange(self.T) * TGPOConfig.DT
        work_rows = [i for i in range(len(sg)) if sg[i, 4] < 0.5]
        self.work = [(jnp.asarray(sg[i, :2]), float(sg[i, 2]), int(w[3]), int(w[4])) for i, w in zip(work_rows, TGPOConfig.WORK)]
        self.r_charger = float(sg[[i for i in range(len(sg)) if sg[i, 4] > 0.5][0], 2])
        C = TGPOConfig.CHARGE
        self.H, self.Tc, self.D = C["H"], C["T"], C["D"]
        self.stay_idx = jnp.arange(self.T - self.H)[:, None] + jnp.arange(self.H + 1)[None, :]
        self.f_idx = jnp.arange(self.Tc + 1)[:, None] + jnp.arange(self.D + 1)[None, :]
        self.veh_safe, self.road_clear = TGPOConfig.VEH_SAFE, TGPOConfig.ROAD_CLEAR

    def evaluate_single(self, trajectory):
        pos = trajectory[:, :2]
        vxy = vehicle_xy(self.veh, self.times)    # (T, n, 2)
        safe = jnp.min(jnp.sqrt(jnp.sum((pos[:, None, :] - vxy) ** 2, axis=-1)) - self.veh_safe)
        road = jnp.min(road_sd(pos) - self.road_clear)
        scores = [safe, road]
        for c, r, lo, hi in self.work:
            m = r - jnp.sqrt(jnp.sum((pos - c) ** 2, axis=-1))
            scores.append(jnp.min(m[lo:hi + 1]))
        mc = self.r_charger - jnp.min(charger_dists(pos), axis=-1)
        stay = jnp.min(mc[self.stay_idx], axis=1)
        scores.append(jnp.min(jnp.max(stay[self.f_idx], axis=1)))
        return jnp.min(jnp.stack(scores))

    @partial(jax.jit, static_argnums=(0,))
    def evaluate(self, batch_trajectories):
        """batch_trajectories: (Batch, T, 4)"""
        return jax.vmap(self.evaluate_single)(batch_trajectories)
