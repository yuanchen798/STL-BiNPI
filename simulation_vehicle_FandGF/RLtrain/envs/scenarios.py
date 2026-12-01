import jax.numpy as jnp
from config import TGPOConfig

class TaskScenario:
    def __init__(self, name="default"):
        self.name = name
        self.obstacles = None
        self.subgoals = None
     
        self.dynamic_obs_params = None 
        
        if name == "reach_avoid_simple":
            self._setup_reach_avoid_simple()
        elif name == "vehicle_fandgf":
            self._setup_vehicle_fandgf()
        else:
            raise ValueError(f"Unknown scenario: {name}")

    def _setup_reach_avoid_simple(self):
  
        self.obstacles = jnp.array([
            [4.0,  1.0, 0.5], 
            [8.0,  3.0, 0.5], 
            [12.0, 1.0, 0.5], 
            [16.0, 3.0, 0.5], 
        ])
        # [x, y, r, time_idx]
        self.subgoals = jnp.array([
            [6.0, 3.0, 0.5, 0], 
            [10.0, 1.0, 0.5, 1], 
            [14.0, 3.0, 0.5, 2],
            [18.0, 1.0, 0.5, 3]   
        ])

    def _setup_vehicle_fandgf(self):
        # the four vehicles, obstacles only, one per side in its outer lane, going back and forth along it: [start x, start y,
        # direction x, direction y, track length, speed, s0, radius]. The track runs from the start point along the direction; the
        # distance travelled s0 + speed * t folds back at both ends (period 2 * length / speed): position at u = mod(s0 + v t, 2 L),
        # u if u <= L, else 2 L - u (s0 in [L, 2 L): moving back at t = 0)
        self.dynamic_obs_params = jnp.array([
            [2.0, 1.0, 1.0, 0.0, 20.0, 0.8, 24.4, 0.5],    # O0: bottom side, at F1's midpoint at 7 s
            [23.0, 2.0, 0.0, 1.0, 20.0, 0.7, 13.9, 0.5],   # O1: right side, at F2's midpoint at 23 s
            [2.0, 23.0, 1.0, 0.0, 20.0, 0.7, 2.7, 0.5],    # O2: top side, at F3's midpoint at 39 s
            [1.0, 2.0, 0.0, 1.0, 20.0, 0.6, 17.0, 0.5],    # O3: left side, at F4's midpoint at 55 s
        ])
        self.obstacles = self.dynamic_obs_params[:, [0, 1, 7]]
        # subgoals (TGPOConfig.GOAL_NAMES) [region a (x, y, r), time index, region a (amplitude, period, phase, axis), region b (all
        # seven)]: inside both regions at once; M1-M3 are visits of φ9 (region b = region a)
        R, B = TGPOConfig.REGIONS, TGPOConfig.REGION_BAY
        row = lambda ra, rb, k: [*ra[:3], k, *ra[3:], *rb]
        self.subgoals = jnp.array([
            row(R[0], R[1], 0),   # F1: φ1 ∧ φ2 (bottom)
            row(B, B, 1),         # M1: φ9
            row(R[2], R[3], 2),   # F2: φ3 ∧ φ4 (right)
            row(B, B, 3),         # M2
            row(R[4], R[5], 4),   # F3: φ5 ∧ φ6 (top)
            row(B, B, 5),         # M3
            row(R[6], R[7], 6),   # F4: φ7 ∧ φ8 (left)
        ])

def get_scenario(name="reach_avoid_simple"):
    return TaskScenario(name)