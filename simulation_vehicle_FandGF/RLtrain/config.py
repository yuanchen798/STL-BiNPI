import jax.numpy as jnp

class TGPOConfig:

   
    DT = 0.2
    X_LIMIT = 24.0
   
    ACTION_SCALE = jnp.array([1.0, 4.0]) 
    
   
    # position and speed scales of the network input (models/networks.py: x / 24, y / 24, cos theta, sin theta, v / 3); PHYS_SCALES[3]
    # is also the speed limit (envs/dynamics.py)
    PHYS_SCALES = jnp.array([24.0, 24.0, jnp.pi, 3.0])
    
    
    BATCH_SIZE = 512
    HIDDEN_SIZES = (512, 512, 512)
    LR = 1e-5               # Learning rate
    WEIGHT_DECAY = 0.1        # Weight decay 
    GRAD_NORM_CLIP = 0.5      # Grad norm clip 
    PPO_EPOCHS = 10
    
   
    GAMMA = 0.995
    GAE_LAMBDA = 0.95
    CLIP_EPS = 0.2
    ENT_COEF = 0.01
    


    


    
   
    # horizon in RL steps (60 s), also the scale of the time inputs
    TIME_SCALE = 300.0

    # Task (simulation_vehicle_FandGF), goals in the order of GOAL_NAMES (envs/scenarios.py), windows in s:
    #   F_[6,8](φ1 ∧ φ2) ∧ F_[22,24](φ3 ∧ φ4) ∧ F_[38,40](φ5 ∧ φ6) ∧ F_[54,56](φ7 ∧ φ8) ∧ G_[8,39] F_[0,16] φ9 ∧ G(vehicles ∧ road)
    # Map (MAP): a square ring road with a cross through its centre, 24 m, roads 4 m wide (two lanes), four 6 m blocks between them.
    # The F goals lie at the midpoints of the sides, counterclockwise from the bottom (F1 bottom, F2 right, F3 top, F4 left), each
    # with its own pair of regions (REGIONS) that move across its road in opposite directions; the discs of a pair coincide at their
    # crossings at t = 3, 7, 11, ... s and overlap for 1.5 s around them, so φ1 ∧ φ2 is a lens about the side's midpoint that grows
    # and shrinks. The F windows are crossings (7, 23, 39, 55 s) +- 1 s. φ9 is the centre of the cross. The four vehicles are obstacles
    # only, one per side in its outer lane, going back and forth along it (envs/scenarios.py). G F is decomposed into three visits M1,
    # M2, M3 of φ9 between the F goals
    GOAL_NAMES = ("F1", "M1", "F2", "M2", "F3", "M3", "F4")
    # G_[a,b] F_[c,d] φ9 in RL steps (8 / 39 / 0 / 16 s); visits: the subgoals that are its visits. Single visits v1 < v2 < v3 satisfy
    # it when v1 in [a + c, a + d], v2 - v1 <= d - c + 1, v3 - v2 <= d - c + 1 (inclusive windows: up to d - c + 1 samples apart) and
    # v3 >= b + c (TIME_CONSTRAINTS and the windows of M1 / M3). The term itself forces a visit between every two F goals, from the
    # speed limit alone (|v| <= 3 m/s: at least 15 samples between φ9 and an F lens, 8.75 m apart) and its windows, checked by brute
    # force over all F times in their windows:
    #   a + c >= F1 end (visits before F1 do not count),
    #   a + d < F2 start + 15 (the first window ends before a visit after F2 is possible),
    #   F3 start - F2 end + 30 > d - c + 1 (without a visit between F2 and F3 two visits are too far apart),
    #   b + c > F3 end - 15 and b + d < F4 start + 15 (the last window lies between F3 and F4)
    GF = dict(visits=(1, 3, 5), a=40, b=195, c=0, d=80)
    # windows: the F windows; for M1, M2, M3 the hulls of the times the GF constraints and the order (between the F windows) allow
    CUSTOM_TIME_WINDOWS = [
        (30.0, 40.0),     # F1: crossing at 7 s
        (40.0, 119.0),    # M1: [a + c, F2 hi - 1]
        (110.0, 120.0),   # F2: crossing at 23 s
        (114.0, 199.0),   # M2: [M3 lo - (d - c + 1), F3 hi - 1]
        (190.0, 200.0),   # F3: crossing at 39 s
        (195.0, 279.0),   # M3: [b + c, F4 hi - 1]
        (270.0, 280.0),   # F4: crossing at 55 s
    ]
    # the GF decomposition as linear constraints on the rounded time variables (RL steps; planning/constraints.py), ({goal index:
    # coefficient}, lo, hi) for lo <= sum <= hi; M1 in [a + c, a + d] and M3 >= b + c are window bounds
    TIME_CONSTRAINTS = [
        ({3: 1, 1: -1}, -float("inf"), GF["d"] - GF["c"] + 1),
        ({5: 1, 3: -1}, -float("inf"), GF["d"] - GF["c"] + 1),
    ]
    # regions [x, y, radius, amplitude, period, phase, axis] (m, s): the centre moves along the axis (0: x, 1: y) by amplitude *
    # tri((t - phase) / period), tri a triangle wave with tri(0) = 0 rising, values in [-1, 1]; amplitude 0: static. The discs move at
    # 0.5 m/s across their road, a pair separates at 1 m/s; neighbouring pairs start in opposite directions
    REGIONS = (
        (12.0, 2.0, 0.75, 1.0, 8.0, 3.0, 1), (12.0, 2.0, 0.75, -1.0, 8.0, 3.0, 1),      # φ1, φ2 (F1, bottom)
        (22.0, 12.0, 0.75, -1.0, 8.0, 3.0, 0), (22.0, 12.0, 0.75, 1.0, 8.0, 3.0, 0),    # φ3, φ4 (F2, right)
        (12.0, 22.0, 0.75, 1.0, 8.0, 3.0, 1), (12.0, 22.0, 0.75, -1.0, 8.0, 3.0, 1),    # φ5, φ6 (F3, top)
        (2.0, 12.0, 0.75, -1.0, 8.0, 3.0, 0), (2.0, 12.0, 0.75, 1.0, 8.0, 3.0, 0),      # φ7, φ8 (F4, left)
    )
    REGION_BAY = (12.0, 12.0, 0.5, 0.0, 1.0, 0.0, 0)    # φ9, the centre of the cross
    # the map: drivable the square [0, MAP_SIZE]^2 without the four blocks [x0, x1, y0, y1]; the robot centre keeps ROAD_CLEAR from
    # their edges (training logic, MPPI; spec.py uses 0.5, the robot radius, as the overtake configs)
    MAP_SIZE = 24.0
    ROAD_W = 4.0
    BLOCKS = ((4.0, 10.0, 4.0, 10.0), (14.0, 20.0, 4.0, 10.0), (4.0, 10.0, 14.0, 20.0), (14.0, 20.0, 14.0, 20.0))
    ROAD_CLEAR = 0.6
    N_VEH = 4
    VEH_SAFE = 1.1
    # start states (v = 1; training and runners): the bottom-left corner of the ring, heading along the bottom road (+x)
    START_X = (1.0, 2.0)
    START_Y = (1.5, 2.5)
    START_THETA = (-jnp.pi / 12.0, jnp.pi / 12.0)

    # ---- training ----
    # reward per RL step (envs/rewards.py): -LAMBDA_DIST * distance to the current goal (an F goal: the farther of its two discs),
    # LAMBDA_PROG per goal completed, LAMBDA_SUCC per step once all goals are done while safe (chi = 1: after F4 the robot keeps
    # avoiding the vehicles), LAMBDA_INV per step that is unsafe now (vehicles VEH_SAFE, map ROAD_CLEAR; not the latched chi, which let
    # the robot leave the road for free once it had),
    # LAMBDA_FAIL per step after a task failure (chi = CHI_FAIL: a goal time passed without the goal). No cruise reward
    LAMBDA_DIST = 0.3
    LAMBDA_PROG = 20.0
    LAMBDA_SUCC = 20.0
    LAMBDA_INV = -3.5
    LAMBDA_FAIL = -1.0
    CHI_FAIL = 0.75
    # per step and m of depth below ROAD_CLEAR / VEH_SAFE, on top of LAMBDA_INV. The
    # schedule adds the road one from the progress gate on: from the start it kept the policy on the outer ring, away from the centre
    # during training; once the routes are learned it removes the corner cutting the flat LAMBDA_INV left
    ROAD_DEPTH_X = 0.0
    VEH_DEPTH_X = 0.0
    # PPO (algo/ppo.py, planning/rollout.py). The rollout acts with tanh(mean + std * noise).
    # LOGP_PRETANH: the log-prob of the sample before that tanh, which the rollout stores, as it was drawn (the original code took the
    # action after the tanh as Gaussian around the mean). PRE_PEN_COEF * (|mean| - PRE_PEN_FREE)^2 beyond PRE_PEN_FREE against a mean
    # drifting where the action is saturated anyway (tanh(3) = 0.995)
    LOGP_PRETANH = True
    PRE_PEN_COEF = 1e-3
    PRE_PEN_FREE = 3.0
    # MEAN_TANH: the actor's mean through a tanh before the rollout's tanh, as in the original code. False (this planner): the mean is
    # the network output itself. With the inner tanh deterministic actions stop at tanh(1) = 0.76 of the limits and a saturated mean
    # gets no gradient: the turning after F3 stayed at the limit and cut a block corner
    MEAN_TANH = False

    N_MCMC = 500
    N_WARMUP = 200
    RATIO_UNI = 0.50
    RATIO_MCMC = 0.40
    RATIO_ELITE = 0.10

    # time sampling (planning/uniform.py, mcmc.py; also rl.py and rlmppi.py): the windows of the goals, the GF constraints and the
    # order of the goals, consecutive goals at least MIN_GAPS RL steps apart (4 s, F3 -> M3 6 s).
    # The GF gap limit alone pushed M1 against F2 and M3 against F3, and with such allocations the policy learned to stay at the
    # centre; F3 -> M3 also needs the turn back to the centre
    SAMPLING_WINDOWS = CUSTOM_TIME_WINDOWS
    MIN_GAPS = (20, 20, 20, 20, 30, 20)
    TIME_CONSTRAINTS = TIME_CONSTRAINTS + [({k + 1: 1, k: -1}, g, float("inf")) for k, g in enumerate(MIN_GAPS)]

    # value of the progress index p (and p_prev) as a network input
    P_INPUT = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0)
    # one-time penalty MISS_BASE + MISS_DIST_X * min(1, distance to the goal region's edge / MISS_DIST_M) (envs/rewards.py) when a goal
    # fails at its time (hard goals: chi 1 -> CHI_FAIL, p stays) or a soft goal is skipped (SOFT_GOALS:
    # p moves on, envs/logic.py r = 3, no progress reward; the first training stages). MISS_DIST_M = 10 m, about one leg of the
    # map (simulation_overtake_fufg used 2 m, where misses were 1-2 m off; here every far skip then cost the same and whole goal classes
    # were skipped); without a failure penalty a late arrival cost only LAMBDA_FAIL per step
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