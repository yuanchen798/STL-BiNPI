import jax.numpy as jnp

class TGPOConfig:
    # === 1. Environment and dynamics (Unicycle) ===
    DT = 0.2
    X_LIMIT = 12.0
    # Action space: omega [-1, 1], accel [-4, 4] 
    ACTION_SCALE = jnp.array([1.0, 4.0]) 
    
    # Normalization parameters
    PHYS_SCALES = jnp.array([5.0, 5.0, jnp.pi, 2.0])
    
    # === 2. Training Hyperparameters===
    #  Table 2
    BATCH_SIZE = 512
    HIDDEN_SIZES = (512, 512, 512)
    LR = 3e-5                # Learning rate
    WEIGHT_DECAY = 0.1        # Weight decay 
    GRAD_NORM_CLIP = 0.5      # Grad norm clip 
    PPO_EPOCHS = 10
    
    
    GAMMA = 0.995
    GAE_LAMBDA = 0.95
    CLIP_EPS = 0.2
    ENT_COEF = 0.015

    # === 3. Task and Time Parameters ===
    # [New] Custom Time Window Configuration (Start, End)
    # Unified Management: Sampling(Uniform) and Evaluation(STL) both read from here
    # Task 0: [0, 140] (Longest, 140 steps)
    # Task 1: [140, 220] (80 steps)
    # Task 2: [220, 300] (80 steps)
    TIME_SCALE = 250
    # until + stay task, goals G0 / G1 / G2 (scenarios.py); windows in RL steps: G0 by 30 s, the stay in G1 started by 35 s and
    # held 5 s, G2 in [40, 50] s. Chosen from the shortest paths with 0.3 m clearance (start -> G0 around G1 20.7-21.7 m, G0 -> G1
    # 4.0 m, G1 -> G2 7.3 m) at the average speed of the original maze (start -> G0 21-22 m by 30 s); mppi.py alone cannot
    # test it (it gets trapped, as in all maze configurations). Spare timing M2: G1 by 37 s, G2 [42, 52] s, horizon 52 s
    CUSTOM_TIME_WINDOWS = [
        (0.0, 150.0),     # G0
        (0.0, 175.0),     # G1: start of the stay
        (200.0, 250.0)    # G2
    ]
    # [New] Training Sampling Windows
    # Force Policy to learn within the "last 20 steps" of each window
    # This corresponds to the Forward Invariant Set property of CBF-MPPI
    """SAMPLING_WINDOWS = [
        (145.0, 150.0),
        (195.0, 200.0)
    ]"""

    SAMPLING_WINDOWS = [  # high-level training: the last 1 s of each window, as simulation_maze_* (not tuned yet)
        (145.0, 150.0),
        (170.0, 175.0),
        (245.0, 250.0)
    ]
    # until task (not G1) U G0: G1 (AVOID_GOAL, with the 0.2 m robot margin) must not be entered before G0 (UNTIL_GOAL)
    AVOID_GOAL = 1
    UNTIL_GOAL = 0
    # stay task F G_[0, HOLD_STEPS] G1: G1 (HOLD_GOAL) held for HOLD_STEPS RL steps from a start within its window
    HOLD_GOAL = 1
    HOLD_STEPS = 25           # 5 s
    # chi: 1 nominal, CHI_UNTIL task failure (until violated, a goal time or the stay missed; LAMBDA_FAIL per step), 0 safety
    CHI_UNTIL = 0.75
    
   
    LAMBDA_DIST = 0.3
    LAMBDA_PROG = 20.0
    LAMBDA_SUCC = 20.0
    LAMBDA_INV = -3.5  
    LAMBDA_FAIL = -1.0        # per step after a task failure (chi = CHI_UNTIL), as simulation_reach_avoid_until_stay
    
    # ===  MCMC 
    N_MCMC = 500
    N_WARMUP = 200
    
    
    # Ratio of Random (Uniform): 0.5
    # Ratio of MCMC: 0.4
    # Ratio of Elite: 0.1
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