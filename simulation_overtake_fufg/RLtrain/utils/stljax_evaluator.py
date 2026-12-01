import jax
import jax.numpy as jnp
import numpy as np
from stljax.formula import Predicate, DifferentiableAlways, DifferentiableEventually
from functools import partial
from config import TGPOConfig

class STLEvaluator:
    def __init__(self, obstacles_params, subgoals):

        self.obs_params = obstacles_params
        self.subgoals = subgoals
        self.T = int(TGPOConfig.TIME_SCALE)
        self.num_goals = subgoals.shape[0]
        self.dt = TGPOConfig.DT


        times = jnp.arange(self.T) * self.dt # (T,) -> [0.0, 0.2, ..., 19.8]

        # x(t) = x0 + vx * t
        obs_x_traj = self.obs_params[None, :, 0] + times[:, None] * self.obs_params[None, :, 2]
        obs_y_traj = self.obs_params[None, :, 1]

        obs_y_traj = jnp.tile(obs_y_traj, (self.T, 1))


        self.obs_traj = jnp.stack([obs_x_traj, obs_y_traj], axis=-1)


        def dynamic_safety(states):
            """states: (T, 4)"""
            pos = states[:, :2] # (T, 2)

            diff = pos[:, None, :] - self.obs_traj[:, :TGPOConfig.N_VEH]    # vehicles only (the rest are virtual references)
            dist = jnp.linalg.norm(diff, axis=-1)

            return jnp.min(dist - TGPOConfig.VEH_SAFE, axis=-1)

        def workspace_margin(states):

            y = states[:, 1]
            return jnp.minimum(y - 0.6, TGPOConfig.ROAD_HI - y)

        self.safe_pred = Predicate("safety", predicate_function=dynamic_safety)
        self.safety_formula = DifferentiableAlways(self.safe_pred > 0.0)

        self.boundary_pred = Predicate("boundary", predicate_function=workspace_margin)
        self.boundary_formula = DifferentiableAlways(self.boundary_pred > 0.0)


        def lane_keeping(states):

            y = states[:, 1]
            return 0.4 - jnp.abs(y - TGPOConfig.CRUISE_Y)

        self.lane_pred = Predicate("lane_keep", predicate_function=lane_keeping)
        self.lane_formula = DifferentiableAlways(self.lane_pred > 0.0)


        lk_start_abs, lk_end_abs = TGPOConfig.LANE_KEEP_WINDOW
        self.lane_t_start = lk_start_abs / self.T
        self.lane_t_end = lk_end_abs / self.T

        # goals (circles moving with their vehicles or virtual references), with exact max / min over their windows (inclusive RL
        # steps): (R U N0) ∧ F G_[0,H] G0 ∧ F (G1 ∧ (F N2) U (F G_[0,H] G2)) ∧ F G3, R = RIGHT_LANE_TRAIN (as spec.py with 0.4)
        self.windows = [tuple(int(round(v)) for v in TGPOConfig.CUSTOM_TIME_WINDOWS[int(g[3])]) for g in subgoals]
        self.until_from = dict(zip(TGPOConfig.UNTIL_GOALS, TGPOConfig.UNTIL_FROM))

    def goal_margins(self, trajectory):
        # (num_goals, T) radius - distance of each goal on the samples
        pos = trajectory[:, :2]
        out = []
        for g in np.asarray(self.subgoals):     # concrete goal rows (iterating the jnp array under jit gives tracers)
            gx = self.obs_traj[:, int(g[4]), 0] + g[0]
            out.append(g[2] - jnp.sqrt((pos[:, 0] - gx) ** 2 + (pos[:, 1] - g[1]) ** 2))
        return out

    def evaluate_single(self, trajectory):

        safe_score = self.safety_formula.robustness(trajectory, t_start=0.0, t_end=1.0, scale=10.0)
        bound_score = self.boundary_formula.robustness(trajectory, t_start=0.0, t_end=1.0, scale=10.0)


        lane_score = self.lane_formula.robustness(
            trajectory,
            t_start=self.lane_t_start,
            t_end=self.lane_t_end,
            scale=10.0
        )


        m = self.goal_margins(trajectory)
        right = TGPOConfig.RIGHT_LANE_TRAIN[1] - jnp.abs(trajectory[:, 1] - TGPOConfig.RIGHT_LANE_TRAIN[0])
        H = TGPOConfig.HOLD_STEPS

        def until(near, lo, hi, start):
            # max_{t' in [max(lo, start), hi]} min(near(t'), min_{s in [start, t']} right(s))
            run = jax.lax.cummin(right[start:hi + 1])
            return jnp.max(jnp.minimum(near[start:hi + 1], run)[max(lo, start) - start:])

        F = TGPOConfig.FUFG
        inner = set(F["slot"]) | {F["goal"]}
        goal_scores = []
        for i in range(self.num_goals):
            lo, hi = self.windows[i]
            if i in inner:
                continue    # inside the FUFG term of its start goal
            if i in self.until_from:    # (untils from t = 0 only here)
                goal_scores.append(until(m[i], lo, hi, 0))
            elif i == F["start"]:
                goal_scores.append(self.fufg(m[i], m[F["slot"][0]], m[F["goal"]], (lo, hi)))
            elif i in TGPOConfig.HOLD_GOALS:
                goal_scores.append(jnp.max(jnp.stack([m[i][lo + k:hi + 1 + k] for k in range(H + 1)]).min(axis=0)))
            else:
                goal_scores.append(jnp.max(m[i][lo:hi + 1]))


        all_scores = jnp.array([safe_score, bound_score, lane_score] + goal_scores)
        return jnp.min(all_scores)

    def fufg(self, m_start, m_slot, m_goal, t1_window):
        # F_[t1_window] (start ∧ (F_[a,b] slot) U_[c,d] (F_[e,f] G_[0,H] goal)), windows relative to t1 (TGPOConfig.FUFG), exact
        # max / min as spec.fufg: left(s) = max slot over s + [a, b], held(k) = min goal over [k, k + H], right(t') = max held over
        # t' + [e, f]; windows reaching past the last sample count as unsatisfiable (-inf)
        F, H, T = TGPOConfig.FUFG, TGPOConfig.HOLD_STEPS, self.T

        def sliding(x, lo, hi, fn):    # out[k] = fn(x[k + lo : k + hi + 1]) for k + hi < T, else -inf
            n = T - hi
            return jnp.concatenate([fn(jnp.stack([x[lo + j:lo + j + n] for j in range(hi - lo + 1)]), axis=0), jnp.full(hi, -jnp.inf)])

        left = sliding(m_slot, F["a"], F["b"], jnp.max)
        held = sliding(m_goal, 0, H, jnp.min)
        right = sliding(held, F["e"], F["f"], jnp.max)
        vals = []
        for t1 in range(t1_window[0], t1_window[1] + 1):
            lo, hi = t1 + F["c"], min(t1 + F["d"], T - 1)
            if lo > hi:
                continue
            run = jax.lax.cummin(left[t1:hi + 1])[lo - t1:]
            vals.append(jnp.minimum(m_start[t1], jnp.max(jnp.minimum(right[lo:hi + 1], run))))
        return jnp.max(jnp.stack(vals))

    @partial(jax.jit, static_argnums=(0,))
    def evaluate(self, batch_trajectories):
        """

        Args:
            batch_trajectories: (Batch, T, 4)
        """
        return jax.vmap(self.evaluate_single)(batch_trajectories)
