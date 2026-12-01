import jax.numpy as jnp

class TGPOConfig:

    # the task, the map and the start states (also mppi.py, spec.py, animation.py), then the training part

    DT = 0.2
    X_LIMIT = 24.0

    ACTION_SCALE = jnp.array([1.0, 4.0])
    # position and speed scales of the network input (models/networks.py: x / 24, y / 24, cos theta, sin theta, v / 3); PHYS_SCALES[3]
    # is also the speed limit (envs/dynamics.py)
    PHYS_SCALES = jnp.array([24.0, 24.0, jnp.pi, 3.0])

    BATCH_SIZE = 512
    HIDDEN_SIZES = (512, 512, 512)
    LR = 1e-5                 # Learning rate
    WEIGHT_DECAY = 0.1
    GRAD_NORM_CLIP = 0.5
    PPO_EPOCHS = 10
    GAMMA = 0.995
    GAE_LAMBDA = 0.95
    CLIP_EPS = 0.2
    ENT_COEF = 0.01

    # horizon in RL steps (55 s): the endurance term looks up to T + D + H = 54 s ahead
    TIME_SCALE = 275.0

    # Task (simulation_vehicle_GFGorG), windows in s:
    #   G_[8,12] P_SE ∧ G_[26,30] P_C ∧ G_[42,46] P_NW ∧ G_[0,30] F_[0,20] G_[0,4] (C_S ∨ C_E ∨ C_N ∨ C_W) ∧ G(vehicles ∧ road)
    # Map and vehicles as simulation_vehicle_FandGF: a square ring road with a cross through its centre, 24 m, roads 4 m wide (two
    # lanes), four 6 m blocks between them; four vehicles, obstacles only, one per side in its outer lane, going back and forth along
    # it (envs/scenarios.py). Work (WORK): presence in a disc for a whole fixed window, at two corners of the ring (P_SE bottom right,
    # P_NW top left) and the centre of the cross (P_C). Charging (CHARGE): a charge is a stay of H in any of the four chargers
    # (CHARGERS, the inner lane at the midpoints of the sides), and within every D of [0, T] one must begin; no charger is ever
    # occupied in this version. The charges fit between the work windows, one after P_SE (C_S or C_E, 10 m from it; C_N and C_W are
    # out of reach before 20 s) and one after P_C: all four chargers are 9 m from P_C, but only C_N and C_W are 10 m from P_NW, C_S
    # and C_E about 30 m, too far to make P_NW at 42 s, so this choice must look ahead
    WORK = (("P_SE", 22.0, 2.0, 40, 60), ("P_C", 12.0, 12.0, 130, 150), ("P_NW", 2.0, 22.0, 210, 230))    # name, x, y, window [RL steps]
    R_WORK = 0.75
    CHARGERS = (("C_S", 12.0, 3.0), ("C_E", 21.0, 12.0), ("C_N", 12.0, 21.0), ("C_W", 3.0, 12.0))    # name, x, y
    R_CHARGER = 0.75
    # G_[0,T] F_[0,D] G_[0,H] in RL steps (30 / 20 / 4 s; inclusive windows). Charges whose first starts are s_1 < s_2 < ... satisfy it
    # when s_1 <= D, every next one begins at most D + 1 samples after the latest start of the one before, and one begins at >= T
    CHARGE = dict(T=150, D=100, H=20)
    # the map: drivable the square [0, MAP_SIZE]^2 without the four blocks [x0, x1, y0, y1]; the robot centre keeps ROAD_CLEAR from
    # their edges (MPPI; spec.py uses 0.5, the robot radius, as the other configs)
    MAP_SIZE = 24.0
    ROAD_W = 4.0
    BLOCKS = ((4.0, 10.0, 4.0, 10.0), (14.0, 20.0, 4.0, 10.0), (4.0, 10.0, 14.0, 20.0), (14.0, 20.0, 14.0, 20.0))
    ROAD_CLEAR = 0.6
    N_VEH = 4
    VEH_SAFE = 1.1
    # start states (v = 1): the bottom-left corner of the ring, heading along the bottom road (+x), as simulation_vehicle_FandGF
    START_X = (1.0, 2.0)
    START_Y = (1.5, 2.5)
    START_THETA = (-jnp.pi / 12.0, jnp.pi / 12.0)

    # ---- training ----
    # subgoals (envs/scenarios.py, GOAL_NAMES): five holds in order, W1 P_SE, C1 a charge, W2 P_C, C2 a charge, W3 P_NW. A hold is
    # completed when the robot is inside its region at RL step round(tau_i) and still at round(tau_i) + HOLD_STEPS (every step in
    # between; envs/logic.py). The work times are fixed (one-point windows), the charge starts s1 = tau_1, s2 = tau_3 are sampled. Two
    # charges suffice for the endurance term: s1 <= D, s2 - s1 <= D + 1, s2 >= T (TIME_CONSTRAINTS); every satisfying run needs a
    # charge start in about [33, 35] s anyway (between P_C and P_NW), so only runs with three or more charges are left out
    GOAL_NAMES = ("W1", "C1", "W2", "C2", "W3")
    HOLD_STEPS = CHARGE["H"]    # 20 steps, 4 s, for the work stays and the charges alike
    CUSTOM_TIME_WINDOWS = [
        (40.0, 40.0),     # W1: P_SE from 8 s
        (60.0, 100.0),    # C1: after W1, s1 <= D
        (130.0, 130.0),   # W2: P_C from 26 s
        (150.0, 190.0),   # C2: s2 >= T, its hold ends by W3
        (210.0, 210.0),   # W3: P_NW from 42 s
    ]
    TIME_CONSTRAINTS = [({3: 1, 1: -1}, -float("inf"), CHARGE["D"] + 1)]
    # charges: done in any of the four chargers (the spec's disjunction). Distance reward (and the miss penalty's distance) to the
    # nearest charger of the reward set of each charge: CHARGE_REWARD_FILTER False all four; True only the chargers from which the
    # next work point can still be made (C1 {C_S, C_E}: C_N / C_W are about 29 m from P_SE, out of reach before s1 <= 20 s; C2
    # {C_N, C_W}: C_S / C_E are about 30 m from P_NW, too far between the charge and 42 s). The filter is domain knowledge given by
    # the shaping, the choice after P_C is then not learned from the task alone. The repository model is unfiltered (False) and chooses
    # C_N after P_C by itself
    CHARGE_REWARD_FILTER = False
    CHARGE_REWARD_SET = {1: ("C_S", "C_E"), 3: ("C_N", "C_W")}

    # reward per RL step (envs/rewards.py), as simulation_vehicle_FandGF: -LAMBDA_DIST * distance to the current goal (a charge: the
    # nearest charger of its reward set), LAMBDA_PROG per hold completed, LAMBDA_SUCC per step once all are done while safe,
    # LAMBDA_INV per unsafe step (vehicles VEH_SAFE, map ROAD_CLEAR), LAMBDA_FAIL per step after a task failure (chi = CHI_FAIL)
    LAMBDA_DIST = 0.3
    LAMBDA_PROG = 20.0
    LAMBDA_SUCC = 20.0
    LAMBDA_INV = -3.5
    LAMBDA_FAIL = -1.0
    CHI_FAIL = 0.75
    ROAD_DEPTH_X = 0.0        # as simulation_vehicle_FandGF
    VEH_DEPTH_X = 0.0
    # PPO and actor as the final simulation_vehicle_FandGF planner
    LOGP_PRETANH = True
    PRE_PEN_COEF = 1e-3
    PRE_PEN_FREE = 3.0
    MEAN_TANH = False

    N_MCMC = 500
    N_WARMUP = 200
    RATIO_UNI = 0.50
    RATIO_MCMC = 0.40
    RATIO_ELITE = 0.10

    # time sampling (planning/uniform.py, mcmc.py): the windows, TIME_CONSTRAINTS and the order, consecutive goals at least MIN_GAPS
    # RL steps apart: the hold (20) plus the travel between the regions at about 3 m/s (10 m: 17, 9 m: 15). Leaves s1 in [77, 95],
    # s2 in [165, 173]
    SAMPLING_WINDOWS = CUSTOM_TIME_WINDOWS
    MIN_GAPS = (37, 35, 35, 37)
    TIME_CONSTRAINTS = TIME_CONSTRAINTS + [({k + 1: 1, k: -1}, g, float("inf")) for k, g in enumerate(MIN_GAPS)]

    # value of the progress index p (and p_prev) as a network input
    P_INPUT = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
    # one-time penalty MISS_BASE + MISS_DIST_X * min(1, distance to the goal region's edge / MISS_DIST_M) (envs/rewards.py) when a hold
    # fails (not inside at its start, or left before its end; hard goals: chi -> CHI_FAIL, p stays) or a soft goal is skipped for the
    # same reasons (SOFT_GOALS: p moves on, no progress reward; the first training stages)
    SOFT_GOALS = ()
    MISS_BASE = 250.0
    MISS_DIST_X = 500.0
    MISS_DIST_M = 10.0

    IDX_PHYS = slice(0, 4)
    IDX_TAU = 4
    IDX_P_PREV = 5
    IDX_P = 6
    IDX_R = 7
    IDX_CHI = 8

    AUG_STATE_DIM = 9
    PHYS_STATE_DIM = 4
