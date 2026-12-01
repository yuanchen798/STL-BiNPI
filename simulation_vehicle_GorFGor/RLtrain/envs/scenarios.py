import jax.numpy as jnp
from config import TGPOConfig

class TaskScenario:
    def __init__(self, name="default"):
        self.name = name
        self.obstacles = None
        self.subgoals = None
        self.regions = None

        self.dynamic_obs_params = None

        if name == "vehicle_gorfgor":
            self._setup_vehicle_gorfgor()
        else:
            raise ValueError(f"Unknown scenario: {name}")

    def _setup_vehicle_gorfgor(self):
        # the four vehicles of simulation_vehicle_FandGF, obstacles only, one per side in its outer lane, going back and forth along it:
        # [start x, start y, direction x, direction y, track length, speed, s0, radius]. The track runs from the start point along the
        # direction; the distance travelled s0 + speed * t folds back at both ends (period 2 * length / speed): position at
        # u = mod(s0 + v t, 2 L), u if u <= L, else 2 L - u (s0 in [L, 2 L): moving back at t = 0)
        self.dynamic_obs_params = jnp.array([
            [2.0, 1.0, 1.0, 0.0, 20.0, 0.8, 24.4, 0.5],    # O0: bottom side
            [23.0, 2.0, 0.0, 1.0, 20.0, 0.7, 13.9, 0.5],   # O1: right side
            [2.0, 23.0, 1.0, 0.0, 20.0, 0.7, 2.7, 0.5],    # O2: top side
            [1.0, 2.0, 0.0, 1.0, 20.0, 0.6, 17.0, 0.5],    # O3: left side
        ])
        self.obstacles = self.dynamic_obs_params[:, [0, 1, 7]]
        # the static discs [x, y, r] of the task (TGPOConfig.REGIONS order)
        self.regions = jnp.array([[x, y, TGPOConfig.R_REGION] for _, x, y in TGPOConfig.REGIONS])
        # subgoals (TGPOConfig.GOAL_NAMES, one per term, all holds of TGPOConfig.HOLD_STEPS): [0, 0, r, time index, mask of the
        # term's disjunction over the regions (9), mask of its reward set (9)]. The hold is done in any region of the first mask
        # (radius r, centres envs/geometry.py REGION_XY); the distance reward goes to the nearest region of the second (the whole
        # disjunction, or TGPOConfig.REWARD_SET with TGPOConfig.REWARD_FILTER). Columns 0-1 unused (kept for the column layout of the
        # other configs: r at 2, the time index at 3)
        names = [r[0] for r in TGPOConfig.REGIONS]

        def row(k, task):
            name, _, regs, _, _ = task
            keep = TGPOConfig.REWARD_SET.get(name, regs) if TGPOConfig.REWARD_FILTER else regs
            return [0.0, 0.0, TGPOConfig.R_REGION, float(k)] + [1.0 if n in regs else 0.0 for n in names] + [1.0 if n in keep else 0.0 for n in names]
        self.subgoals = jnp.array([row(k, t) for k, t in enumerate(TGPOConfig.TASKS)])

def get_scenario(name="vehicle_gorfgor"):
    return TaskScenario(name)
