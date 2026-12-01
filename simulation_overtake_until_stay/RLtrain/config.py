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
    
    # until + stay task, goals in the order of GOAL_NAMES (scenarios.py); windows in RL steps (timing W3 of the mppi.py tests,
    # deadlines 4.4 / 9 / 18 / 24 / 30 / 45 s, end 50 s; the trained planner uses it)
    CUSTOM_TIME_WINDOWS = [
        (0.0, 22.0),      # N0: approach O0 (until: right lane before it)
        (0.0, 45.0),      # G0: overtake O0, start of the stay
        (45.0, 90.0),     # G1: overtake O1
        (90.0, 120.0),    # N2: approach O2 (until: right lane from G1 on)
        (90.0, 150.0),    # G2: overtake O2, start of the stay
        (150.0, 225.0)    # G3: overtake O3
    ]
    LANE_KEEP_WINDOW = (225.0, 250.0)
    
   
    SAMPLING_WINDOWS = [  # high-level training: the last 2 / 2 / 2 / 3 / 3 / 4 s of each window
        (12.0, 22.0),
        (35.0, 45.0),
        (80.0, 90.0),
        (105.0, 120.0),
        (135.0, 150.0),
        (205.0, 225.0)
    ]
    GOAL_NAMES = ("N0", "G0", "G1", "N2", "G2", "G3")
    # until: (right lane) U N_k, the right lane as in the final lane keeping (0.5 - |y - 1| >= 0); UNTIL_GOALS[j] is the
    # approach goal, UNTIL_FROM[j] the goal whose completion starts the invariant (-1: from t = 0)
    RIGHT_LANE = (1.0, 0.5)   # centre y, half width (runners, spec.py)
    RIGHT_LANE_TRAIN = (1.0, 0.4)   # training logic / evaluator: 0.1 stricter, as their lane (0.6-1.4) and road (0.6-3.4) bounds
    UNTIL_GOALS = (0, 3)
    UNTIL_FROM = (-1, 2)
    # stay: F G_[0, HOLD_STEPS] on the overtakes of the right-lane vehicles
    HOLD_GOALS = (1, 4)
    HOLD_STEPS = 10           # 2 s in RL steps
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

  
    IDX_PHYS = slice(0, 4)
    IDX_TAU = 4
    IDX_P_PREV = 5
    IDX_P = 6
    IDX_R = 7
    IDX_CHI = 8
    
    AUG_STATE_DIM = 9
    PHYS_STATE_DIM = 4