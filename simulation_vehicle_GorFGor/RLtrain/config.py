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

    # horizon in RL steps (50 s): the last term ends at 46 s
    TIME_SCALE = 250.0

    # Task (simulation_vehicle_GorFGor), windows in s:
    #   G_[8,12](P_SE ∨ P_NW) ∧ F_[14,20] G_[0,4](C) ∧ G_[26,30](P_C ∨ P_SW) ∧ F_[32,38] G_[0,4](C) ∧ G_[42,46](P_NW ∨ P_NE)
    #   ∧ G(vehicles ∧ road),   C = C_S ∨ C_E ∨ C_N ∨ C_W
    # Map and vehicles as simulation_vehicle_FandGF / GFGorG: a square ring road with a cross through its centre, 24 m, roads 4 m wide
    # (two lanes), four 6 m blocks; four vehicles, one per side in its outer lane, back and forth along it (envs/scenarios.py). The
    # regions (REGIONS, all discs of R_REGION): work points at the four corners of the ring and the centre of the cross, chargers in
    # the inner lane at the middle of each side. Terms (TASKS): G, presence in any region of the set during the whole window; FG, a
    # stay of HOLD steps in any region of the set that starts within the window. Every term is a choice. The choices chain through
    # the distances (about 10 m between a corner and the chargers of its two sides, 9 m from the centre to every charger, about 30 m
    # otherwise): from P_SE only C_S / C_E can be reached for the first charge, from P_NW only C_N / C_W; P_SW only from C_S / C_W;
    # the second charge has to start by about 34.6 s and P_NW / P_NE (W3) are 10 m from C_N, C_W, C_E but 30 m from C_S, so the
    # second charge at C_S fails the task, although all four chargers are 9 m from P_C (a lookahead trap). 18 of the 128 choices of
    # one region per term are feasible (phase 0, mppi.py --plan)
    REGIONS = (("P_SW", 2.0, 2.0), ("P_SE", 22.0, 2.0), ("P_NE", 22.0, 22.0), ("P_NW", 2.0, 22.0), ("P_C", 12.0, 12.0),
               ("C_S", 12.0, 3.0), ("C_E", 21.0, 12.0), ("C_N", 12.0, 21.0), ("C_W", 3.0, 12.0))    # name, x, y
    R_REGION = 0.75
    CHARGERS = ("C_S", "C_E", "C_N", "C_W")
    # name, kind, the disjunction, window [RL steps]: G the window of the presence, FG the window of the start of a HOLD-step stay
    TASKS = (("W1", "G", ("P_SE", "P_NW"), 40, 60), ("C1", "FG", CHARGERS, 70, 100), ("W2", "G", ("P_C", "P_SW"), 130, 150),
             ("C2", "FG", CHARGERS, 160, 190), ("W3", "G", ("P_NW", "P_NE"), 210, 230))
    HOLD = 20    # the G_[0,4] of the FG terms, RL steps
    # the map: drivable the square [0, MAP_SIZE]^2 without the four blocks [x0, x1, y0, y1]; the robot centre keeps ROAD_CLEAR from
    # their edges (MPPI; spec.py uses 0.5, the robot radius, as the other configs)
    MAP_SIZE = 24.0
    ROAD_W = 4.0
    BLOCKS = ((4.0, 10.0, 4.0, 10.0), (14.0, 20.0, 4.0, 10.0), (4.0, 10.0, 14.0, 20.0), (14.0, 20.0, 14.0, 20.0))
    ROAD_CLEAR = 0.6
    N_VEH = 4
    VEH_SAFE = 1.1
    # start states (v = 1): the bottom-left corner of the ring (inside P_SW, which is only required at 26-30 s), heading along the
    # bottom road (+x), as simulation_vehicle_FandGF
    START_X = (1.0, 2.0)
    START_Y = (1.5, 2.5)
    START_THETA = (-jnp.pi / 12.0, jnp.pi / 12.0)

    # ---- training ----
    # subgoals (envs/scenarios.py, GOAL_NAMES): the five terms in order, each a hold of HOLD_STEPS in any region of its disjunction (a
    # mask over REGIONS). A hold is completed when the robot is inside one of its regions at RL step round(tau_i) and still at
    # round(tau_i) + HOLD_STEPS, every step in between in that region set (envs/logic.py; the regions are disjoint, so it is one
    # region). G terms: the hold covers the whole window (tau fixed at its start, HOLD_STEPS = the window's length); FG terms: the
    # start is sampled in the window
    GOAL_NAMES = tuple(t[0] for t in TASKS)
    HOLD_STEPS = HOLD    # 20 steps, 4 s, the G windows and the FG stays alike
    CUSTOM_TIME_WINDOWS = [(float(lo), float(lo if kind == "G" else hi)) for _, kind, _, lo, hi in TASKS]    # W1 40, C1 [70, 100],
    # W2 130, C2 [160, 190], W3 210
    # distance reward (and the miss penalty's distance) to the nearest region of each goal's reward set: REWARD_FILTER False its
    # whole disjunction; True the sets of REWARD_SET instead (C2 without C_S: from C_S the W3 points are about 30 m away, too far
    # between the charge and 42 s, the lookahead trap). Elsewhere the nearest region of the disjunction is a feasible one anyway
    # (C1 after P_SE: C_S / C_E, after P_NW: C_N / C_W; C2 after P_SW: C_W once C_S is out). The filter is domain knowledge given by
    # the shaping; the completion (envs/logic.py) accepts the whole disjunction in both
    REWARD_FILTER = False
    REWARD_SET = {"C2": ("C_E", "C_N", "C_W")}

    # reward per RL step (envs/rewards.py), as simulation_vehicle_GFGorG: -LAMBDA_DIST * distance to the current goal (the nearest
    # region of its reward set), LAMBDA_PROG per hold completed, LAMBDA_SUCC per step once all are done (and while the last runs)
    # while safe, LAMBDA_INV per unsafe step (vehicles VEH_SAFE, map ROAD_CLEAR), LAMBDA_FAIL per step after a task failure
    # (chi = CHI_FAIL)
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

    # time sampling (planning/uniform.py, mcmc.py): the windows and the order, consecutive goals at least MIN_GAPS RL steps apart:
    # the hold (20) plus the travel at about 3 m/s (17 steps for 10 m). All 37: the links via P_SW are 10 m (C_S / C_W -> P_SW ->
    # C_W), so every sample admits all 18 feasible plans (35 for the 9 m links of P_C would rule out P_SW for C1 94-95 or C2
    # 165-166). Leaves C1 in [77, 93], C2 in [167, 173]
    SAMPLING_WINDOWS = CUSTOM_TIME_WINDOWS
    MIN_GAPS = (37, 37, 37, 37)
    TIME_CONSTRAINTS = [({k + 1: 1, k: -1}, g, float("inf")) for k, g in enumerate(MIN_GAPS)]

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
