import jax
import jax.numpy as jnp
from stljax.formula import Predicate, DifferentiableAlways, DifferentiableEventually
from functools import partial
from config import TGPOConfig

class STLEvaluator:
    def __init__(self, obstacles, subgoals):
        
        self.obstacles = obstacles
        self.subgoals = subgoals
        self.workspace_radius = TGPOConfig.X_LIMIT
        self.T = int(TGPOConfig.TIME_SCALE)
        self.num_goals = subgoals.shape[0]
        
        print(f"[STL Init] T={self.T}, Goals={self.num_goals}, Obstacles={obstacles.shape[0]}")
        
        
        def min_obstacle_margin(states):
            """states: (T, state_dim) -> (T,)"""
            pos = states[:, :2]
            diff = pos[:, None, :] - self.obstacles[None, :, :2]
            dist = jnp.linalg.norm(diff, axis=-1)
            margin = dist - self.obstacles[None, :, 2]-0.2
            return jnp.min(margin, axis=-1)
        
        def workspace_margin(states):
           
            pos = states[:, :2]
            
            dist_to_origin = jnp.linalg.norm(pos, axis=-1)
            
            return self.workspace_radius - dist_to_origin-0.2

        
        self.goal_predicates = []
        for i in range(self.num_goals):
            gx, gy, gr = self.subgoals[i, :3]
            def goal_pred(states, gx=gx, gy=gy, gr=gr):
                pos = states[:, :2]
                dist = jnp.linalg.norm(pos - jnp.array([gx, gy]), axis=-1)
                return gr - dist
            pred = Predicate(f"goal_{i}", predicate_function=goal_pred)
            self.goal_predicates.append(pred)

        
        # Safety: DifferentiableAlways(Safe > 0) for entire trajectory
        self.safe_pred = Predicate("safety", predicate_function=min_obstacle_margin)
        self.safety_formula = DifferentiableAlways(self.safe_pred > 0.0)
        self.workspace_pred = Predicate("workspace_safety", predicate_function=workspace_margin)
        self.workspace_formula = DifferentiableAlways(self.workspace_pred > 0.0)

        # until task: (not G1) U_[a, b] G0 over G0's STL window [a, b] (RL steps, inclusive as the windows below),
        # robustness max_{r in [a, b]} min(G0(r), min_{s in [0, r]} notG1(s)) with notG1 = |p - c_G1| - r_G1 - 0.2;
        # it replaces Eventually(G0); exact max / min (the formulas below only scale their two window edges by ~0.5)
        self.until_goal = jnp.asarray(self.subgoals[TGPOConfig.UNTIL_GOAL, :3])
        self.avoid_goal = jnp.asarray(self.subgoals[TGPOConfig.AVOID_GOAL, :3])
        lo, hi = TGPOConfig.CUSTOM_TIME_WINDOWS[int(self.subgoals[TGPOConfig.UNTIL_GOAL, 3])]
        self.until_window = (int(round(lo)), int(round(hi)))
        # stay task: F_[a, b] G_[0, HOLD_STEPS] G1 over G1's STL window [a, b], robustness
        # max_{t' in [a, b]} min_{s in [t', t' + HOLD_STEPS]} G1(s); it replaces Eventually(G1), exact max / min as above
        self.hold_goal = jnp.asarray(self.subgoals[TGPOConfig.HOLD_GOAL, :3])
        lo, hi = TGPOConfig.CUSTOM_TIME_WINDOWS[int(self.subgoals[TGPOConfig.HOLD_GOAL, 3])]
        self.hold_window = (int(round(lo)), int(round(hi)))
        
        # Reachability: DifferentiableEventually for each goal
        self.goal_formulas = []
        for i in range(self.num_goals):
            formula = DifferentiableEventually(self.goal_predicates[i] > 0.0)
            self.goal_formulas.append(formula)
        
  
        custom_windows_abs = TGPOConfig.CUSTOM_TIME_WINDOWS
        self.time_windows = []
        for i in range(self.num_goals):
            start_abs, end_abs = custom_windows_abs[i]
        
            t_start_norm = start_abs / self.T
            t_end_norm = end_abs / self.T
            self.time_windows.append((t_start_norm, t_end_norm))
            #t_start_abs = int(t_start_norm * self.T)
            #t_end_abs = int(t_end_norm * self.T)
            #print(f"  Goal {i}: window [{t_start_abs}, {t_end_abs}), target=({self.subgoals[i, 0]:.1f}, {self.subgoals[i, 1]:.1f})")
        
      

    def evaluate_single(self, trajectory):
        
        safety_score = self.safety_formula.robustness(
            trajectory,
            t_start=0.0,
            t_end=1.0,
            scale=10.0  
        )
       
        boundary_score = self.workspace_formula.robustness(
            trajectory, t_start=0.0, t_end=1.0, scale=10.0
        )
        
       
        goal_scores = []
        for i, (t_start, t_end) in enumerate(self.time_windows):
            if i in (TGPOConfig.UNTIL_GOAL, TGPOConfig.HOLD_GOAL):
                continue    # evaluated as the until / the stay below
            score = self.goal_formulas[i].robustness(
                trajectory,
                t_start=t_start,
                t_end=t_end,
                scale=10.0
            )
            goal_scores.append(score)
        
        
        pos = trajectory[:, :2]
        reach = self.until_goal[2] - jnp.linalg.norm(pos - self.until_goal[:2], axis=-1)
        avoid = jnp.linalg.norm(pos - self.avoid_goal[:2], axis=-1) - self.avoid_goal[2] - 0.2
        lo, hi = self.until_window
        until_score = jnp.max(jnp.minimum(reach, jax.lax.cummin(avoid))[lo:hi + 1])

        hold = self.hold_goal[2] - jnp.linalg.norm(pos - self.hold_goal[:2], axis=-1)
        lo, hi = self.hold_window
        stay_score = jnp.max(jnp.stack([hold[lo + k:hi + 1 + k] for k in range(TGPOConfig.HOLD_STEPS + 1)]).min(axis=0))

        all_scores = jnp.array([safety_score, boundary_score, until_score, stay_score] + goal_scores)
        return jnp.min(all_scores)

    @partial(jax.jit, static_argnums=(0,))
    def evaluate(self, batch_trajectories):
       
        return jax.vmap(self.evaluate_single)(batch_trajectories)