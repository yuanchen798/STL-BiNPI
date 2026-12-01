import jax.numpy as jnp

class TGPOConfig:

   
    DT = 0.2
    X_LIMIT = 70.0
   
    ACTION_SCALE = jnp.array([1.0, 4.0]) 
    
   
    PHYS_SCALES = jnp.array([70.0, 4.0, jnp.pi/4.0, 3.0])
    
    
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
    


    


    
   
    TIME_SCALE = 250.0 
    
    # FUFG task (simulation_overtake_until_stay with its second until replaced), goals in the order of GOAL_NAMES (scenarios.py):
    #   (R U_[0,4.4] N0) ∧ F_[0,9] G_[0,2] G0 ∧ F_[9,18](G1 ∧ (F_[4,12] N2) U_[11,14] (F_[0,2] G_[0,2] G2)) ∧ F_[30,45] G3
    #   ∧ G(road ∧ veh) ∧ G_[45,50] R, the windows inside F_[9,18] relative to the time t1 G1 is reached (FUFG below).
    # Windows in RL steps; N0, G0, G1, G3 as timing W3 of simulation_overtake_until_stay. N2a, G2 and N2b get the hulls of the
    # times the FUFG constraints allow (t1 in G1's window): N2a in t1 + [a, b], the G2 stay start in t1 + [c + e, d + f],
    # N2b in [t1 + c + a, t1 + b + (b - a)]; the constraints between the times themselves are FUFG's
    CUSTOM_TIME_WINDOWS = [
        (0.0, 22.0),      # N0: approach O0 (until: right lane before it)
        (0.0, 45.0),      # G0: overtake O0, start of the stay
        (45.0, 90.0),     # G1: overtake O1 (t1, start of the FUFG until)
        (65.0, 150.0),    # N2a: slot behind O2, before the overtake
        (100.0, 170.0),   # G2: overtake O2, start of the stay
        (120.0, 190.0),   # N2b: slot ahead of O2, after the G2 stay
        (150.0, 225.0)    # G3: overtake O3
    ]
    LANE_KEEP_WINDOW = (225.0, 250.0)


    # high-level training. N0, G0, G3 as simulation_overtake_until_stay; G1, N2a, G2, N2b around the allocations that pure MPPI
    # completes (16.5 / 24.5 / 28 / 32 s and 17 / 25 / 28.5 / 32.5 s, MPPI/cbf_functions.py); 62% of the box satisfy TIME_CONSTRAINTS
    SAMPLING_WINDOWS = [
        (12.0, 22.0),
        (35.0, 45.0),
        (80.0, 85.0),
        (120.0, 130.0),
        (140.0, 150.0),
        (160.0, 170.0),
        (205.0, 225.0)
    ]
    GOAL_NAMES = ("N0", "G0", "G1", "N2a", "G2", "N2b", "G3")
    # until: (right lane) U N0, the right lane as in the final lane keeping (0.5 - |y - 1| >= 0); UNTIL_GOALS[j] is the
    # approach goal, UNTIL_FROM[j] the goal whose completion starts the invariant (-1: from t = 0)
    RIGHT_LANE = (1.0, 0.5)   # centre y, half width (runners, spec.py)
    RIGHT_LANE_TRAIN = (1.0, 0.4)   # training logic / evaluator: 0.1 stricter, as their lane (0.6-1.4) and road (0.6-3.4) bounds
    UNTIL_GOALS = (0,)
    UNTIL_FROM = (-1,)
    # FUFG: start = G1 (its arrival t1 starts the until), slot = the rows of the slot N2 (N2a, N2b; one region), goal = G2;
    # (F_[a,b] N2) U_[c,d] (F_[e,f] G_[0,HOLD_STEPS] G2) evaluated at t1, in RL steps (4 / 12 / 11 / 14 / 0 / 2 s). Visits of the
    # slot: one in [t1 + a, t1 + b], at most b - a samples outside the slot between two (visits up to b - a + 1 samples apart:
    # the windows are inclusive), the last >= t' + a. a >= f + HOLD_STEPS forces a visit after the G2 stay,
    # c + e + HOLD_STEPS > b one before it, d <= 2 (b - a) makes two visits (N2a, N2b) enough
    FUFG = dict(start=2, slot=(3, 5), goal=4, a=20, b=60, c=55, d=70, e=0, f=10)
    # slot N2 (scenarios.py, virtual reference vehicle after the N_VEH vehicles): x = SLOT_X0 + SLOT_VX t in the right lane, i.e.
    # 0.5 m/s faster than O2 (x = 12 + 0.8 t): 2 m behind it at 24 s, level at 28 s, 2 m ahead at 32 s
    N_VEH = 4
    SLOT_X0 = -2.0
    SLOT_VX = 1.3
    SLOT_REF_Y = -5.0         # lane of the virtual reference: off the road (the slot's own lane is its subgoal row's y)
    # stay: F G_[0, HOLD_STEPS] on the overtakes of the right-lane vehicles
    HOLD_GOALS = (1, 4)
    HOLD_STEPS = 10           # 2 s in RL steps
    # the FUFG until as linear constraints on the rounded time variables (RL steps; planning/constraints.py, used by the uniform and
    # MCMC sampling of training and deployment), ({goal index: coefficient}, lo, hi) for lo <= sum <= hi: N2a in t1 + [a, b]; the
    # G2 stay start in t1 + [c + e, d + f]; N2b after the stay (HOLD_STEPS + 2: the stay completes at + HOLD_STEPS, the step after it
    # only clears r, so the logic checks N2b from + HOLD_STEPS + 2; the formula needs HOLD_STEPS) and >= t1 + c + a; N2b - N2a <= b - a + 1 (inclusive windows: at most b - a samples
    # outside N2). With single-sample visits at these times the FUFG term holds exactly when they are met (checked on all boundaries)
    TIME_CONSTRAINTS = [
        ({3: 1, 2: -1}, FUFG["a"], FUFG["b"]),
        ({4: 1, 2: -1}, FUFG["c"] + FUFG["e"], FUFG["d"] + FUFG["f"]),
        ({5: 1, 4: -1}, HOLD_STEPS + 2, float("inf")),
        ({5: 1, 2: -1}, FUFG["c"] + FUFG["a"], float("inf")),
        ({5: 1, 3: -1}, -float("inf"), FUFG["b"] - FUFG["a"] + 1),
    ]
    # chi: 1 nominal, CHI_UNTIL task failure (until violated, a goal time or a stay missed; LAMBDA_FAIL per step), 0 safety
    CHI_UNTIL = 0.75
    # start states (x = 0-1, v = 1; training and runners): normal's y <= 1.4 / heading <= 45 deg left the first until
    # infeasible from 10% of them (no control keeps |y - 1| <= 0.4; 1.6% for 0.5). With y <= 1.2 / heading <= 30 deg
    # steering alone keeps y <= 1.39 (with braking 1.31)
    START_Y = (0.6, 1.2)
    START_THETA = (0.0, jnp.pi / 6.0)
    # set per curriculum stage during training, these values otherwise: upper road edge of the
    # safety check (logic chi = 0, evaluator), lane centre of the cruise reward r_center and of the evaluator's final lane
    # keeping (= G3's lane), vehicle safety distance (logic, evaluator)
    ROAD_HI = 3.4
    CRUISE_Y = 1.0
    VEH_SAFE = 1.1


    
    
    



    
    
   
    LAMBDA_DIST = 0.3
    LAMBDA_PROG = 20.0
    LAMBDA_SUCC = 20.0
    LAMBDA_INV = -3.5  
    LAMBDA_FAIL = -1.0        # per step after a task failure (chi = CHI_UNTIL), as simulation_reach_avoid_until_stay
    LAMBDA_VEL = 0.5
    # lateral centring on the current goal once level with it (envs/rewards.py r_hold), added for the noise fine-tuning of the
    # overtake configs; off here (no noise experiments): with it the G0 stay was never learned (0 of ~470 per 512 rollouts after
    # 1500 episodes, W2), without it 99% (both seeds)
    LAMBDA_HOLD = 0.0
    HOLD_SIGMA_X = 2.0    # longitudinal gate width of r_hold [m]

   
    N_MCMC = 500
    N_WARMUP = 200
    
  
    RATIO_UNI = 0.50
    RATIO_MCMC = 0.40
    RATIO_ELITE = 0.10

  
    # value of the progress index p (and p_prev) as a network input: the until_stay model's values keep their meaning (G3 5, all
    # done 6), the new N2b sits between G2 and G3, so the warm start keeps the learned G3 behaviour. Index: p = 0 ... 7
    P_INPUT = (0.0, 1.0, 2.0, 3.0, 4.0, 4.5, 5.0, 6.0)
    # subgoals that do not block the ones after them, in the first training stages (none in the last
    # stages and in deployment): reached at round(tau) as usual, else p moves on at round(tau) (no task failure, envs/logic.py r = 3)
    # with no progress reward and the one-time penalty MISS_BASE + MISS_DIST_X * min(1, distance to the region's edge / MISS_DIST_M)
    # (envs/rewards.py). The STL evaluator is unchanged: a run that misses one counts as failed
    SOFT_GOALS = ()
    MISS_BASE = 250.0
    MISS_DIST_X = 500.0
    MISS_DIST_M = 2.0

    IDX_PHYS = slice(0, 4)
    IDX_TAU = 4
    IDX_P_PREV = 5
    IDX_P = 6
    IDX_R = 7
    IDX_CHI = 8
    
    AUG_STATE_DIM = 9
    PHYS_STATE_DIM = 4