import jax
import jax.numpy as jnp
import numpy as np
from functools import partial
from config import TGPOConfig
from envs.geometry import goal_margin, vehicle_xy, road_sd


class STLEvaluator:
    """robustness of simulation_vehicle_FandGF on the RL samples (time k * DT), exact min / max as spec.py:
      F_[w1](φ1 ∧ φ2) ∧ F_[w2](φ3 ∧ φ4) ∧ F_[w3](φ5 ∧ φ6) ∧ F_[w4](φ7 ∧ φ8) ∧ G_[a,b] F_[c,d] φ9 ∧ G vehicles ∧ G road,
    an F goal max over its window of min(margin a, margin b), GF min over t in [a, b] of max over [t + c, t + d]. Safety with the
    training thresholds (TGPOConfig.VEH_SAFE, ROAD_CLEAR; spec.py uses 1.0 / 0.5), read when the evaluator is built. Goal radii and vehicles as given (the curriculum's)"""

    def __init__(self, obstacles_params, subgoals):
        self.veh = jnp.asarray(obstacles_params)
        self.subgoals = jnp.asarray(subgoals)
        self.T = int(TGPOConfig.TIME_SCALE)
        self.times = jnp.arange(self.T) * TGPOConfig.DT
        self.windows = [tuple(int(round(v)) for v in TGPOConfig.CUSTOM_TIME_WINDOWS[int(g[3])]) for g in np.asarray(subgoals)]
        self.f_goals = [i for i in range(len(self.windows)) if i not in TGPOConfig.GF["visits"]]
        G = TGPOConfig.GF
        self.gf_idx = jnp.arange(G["a"], G["b"] + 1)[:, None] + jnp.arange(G["c"], G["d"] + 1)[None, :]    # windows [t + c, t + d]
        self.bay = TGPOConfig.GF["visits"][0]
        self.veh_safe, self.road_clear = TGPOConfig.VEH_SAFE, TGPOConfig.ROAD_CLEAR

    def evaluate_single(self, trajectory):
        pos = trajectory[:, :2]
        vxy = vehicle_xy(self.veh, self.times)    # (T, n, 2)
        safe = jnp.min(jnp.sqrt(jnp.sum((pos[:, None, :] - vxy) ** 2, axis=-1)) - self.veh_safe)
        road = jnp.min(road_sd(pos) - self.road_clear)
        scores = [safe, road]
        for i in self.f_goals:
            lo, hi = self.windows[i]
            scores.append(jnp.max(goal_margin(self.subgoals[i], pos, self.times)[lo:hi + 1]))
        m9 = goal_margin(self.subgoals[self.bay], pos, self.times)
        scores.append(jnp.min(jnp.max(m9[self.gf_idx], axis=1)))
        return jnp.min(jnp.stack(scores))

    @partial(jax.jit, static_argnums=(0,))
    def evaluate(self, batch_trajectories):
        """batch_trajectories: (Batch, T, 4)"""
        return jax.vmap(self.evaluate_single)(batch_trajectories)
