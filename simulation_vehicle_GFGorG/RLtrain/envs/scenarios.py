import jax.numpy as jnp
from config import TGPOConfig

class TaskScenario:
    def __init__(self, name="default"):
        self.name = name
        self.obstacles = None
        self.subgoals = None
        self.regions = None

        self.dynamic_obs_params = None

        if name == "vehicle_gfgorg":
            self._setup_vehicle_gfgorg()
        else:
            raise ValueError(f"Unknown scenario: {name}")

    def _setup_vehicle_gfgorg(self):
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
        # the static discs [x, y, r] of the task: the work points (TGPOConfig.WORK), then the chargers (TGPOConfig.CHARGERS)
        self.regions = jnp.array([[x, y, TGPOConfig.R_WORK] for _, x, y, _, _ in TGPOConfig.WORK] +
                                 [[x, y, TGPOConfig.R_CHARGER] for _, x, y in TGPOConfig.CHARGERS])
        # subgoals (TGPOConfig.GOAL_NAMES, all holds of TGPOConfig.HOLD_STEPS) [x, y, r, time index, charge, reward mask of the four
        # chargers (TGPOConfig.CHARGERS order)]: a work point is its disc (charge 0, mask unused); a charge (charge 1) is done in any
        # charger (radius r, centres envs/geometry.py CHARGER_XY), its distance reward goes to the nearest charger with mask 1 (all
        # four, or the reward set with TGPOConfig.CHARGE_REWARD_FILTER)
        names = [c[0] for c in TGPOConfig.CHARGERS]

        def charge_row(k):
            keep = TGPOConfig.CHARGE_REWARD_SET[k] if TGPOConfig.CHARGE_REWARD_FILTER else names
            return [0.0, 0.0, TGPOConfig.R_CHARGER, k, 1.0] + [1.0 if n in keep else 0.0 for n in names]
        W = TGPOConfig.WORK
        work_row = lambda i, k: [W[i][1], W[i][2], TGPOConfig.R_WORK, k, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.subgoals = jnp.array([work_row(0, 0), charge_row(1), work_row(1, 2), charge_row(3), work_row(2, 4)])

def get_scenario(name="vehicle_gfgorg"):
    return TaskScenario(name)
