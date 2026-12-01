import jax.numpy as jnp

class TGPOConfig:
  
    DT = 0.2
    X_LIMIT = 10.0
   
    ACTION_SCALE = jnp.array([1.0, 4.0]) 
    
  
    PHYS_SCALES = jnp.array([5.0, 5.0, jnp.pi, 2.0])
    
    
    BATCH_SIZE = 512
    HIDDEN_SIZES = (512, 512, 512)
    LR = 1e-5                # Learning rate
    WEIGHT_DECAY = 0.1        # Weight decay 
    GRAD_NORM_CLIP = 0.5      # Grad norm clip 
    PPO_EPOCHS = 10
    
  
    GAMMA = 0.995
    GAE_LAMBDA = 0.95
    CLIP_EPS = 0.2
    ENT_COEF = 0.005


    TIME_SCALE = 300.0 
    CUSTOM_TIME_WINDOWS = [
        (0.0, 140.0),
        (0.0, 200.0),     # stay task: G1 reached within [0, 40 s] and held for HOLD_STEPS (before G0 it is excluded by the until, see AVOID_GOAL)
        (220.0, 300.0)
    ]
    
    """
    SAMPLING_WINDOWS = [
        (135.0, 140.0), # Task 0
        (215.0, 220.0), # Task 1
        (295.0, 300.0)  # Task 2
    ]"""
  
    SAMPLING_WINDOWS = [
        (50.0, 140.0), # Task 0
        (140.0, 200.0), # Task 1 (start of the stay in G1)
        (220.0, 300.0)  # Task 2
    ]
    # until task: (not G1) U_[0, 28 s] G0. Spec level (utils/stljax_evaluator.py): max over r in G0's window of
    # min(G0(r), min_{s <= r} notG1(s)), notG1 = |p - c_G1| - r_G1 - 0.2 (robot margin as for the obstacles).
    # High level (envs/logic.py): G0 at its time variable tau_0 (as every Eventually) and Inv(not G1) on [0, tau_0];
    # the invariant is part of the G0 task, not of safety: a violation fails G0 instead of zeroing chi
    AVOID_GOAL = 1    # subgoal that must not be entered (G1)
    UNTIL_GOAL = 0    # subgoal whose time variable ends the invariant (G0)
    CHI_UNTIL = 0.75  # sticky chi after a task failure (until violated, or a goal time / the stay in G1 missed): no r_succ
                      # (chi != 1), no r_inv (chi >= 0.5), but LAMBDA_FAIL per step; obstacles / workspace still set chi = 0
    # stay task: F_[0, 40 s] G_[0, 5 s] G1. Spec level: max over t' in G1's window of min_{s in [t', t' + HOLD_STEPS]} G1(s).
    # High level: reach-and-stay certificate r (TGPO): r = 1 once in G1 at its time variable tau_1, back to 0 if it leaves,
    # r = 2 (p advances) if still in G1 at tau_1 + HOLD_STEPS
    HOLD_GOAL = 1     # subgoal that must be held (G1)
    HOLD_STEPS = 25   # stay length T = 5 s in RL steps
    
   
    
    LAMBDA_DIST = 0.3
    LAMBDA_PROG = 20.0
    LAMBDA_SUCC = 20.0
    LAMBDA_INV = -3.5
    LAMBDA_FAIL = -1.0        # per step after a task failure (chi = CHI_UNTIL): without it a failure that leaves the agent
                              # parked at its current goal costs nothing, so the policy chose to fail (crossing G1, the stay)
    
   
    N_MCMC = 500
    N_WARMUP = 200
    
   
    RATIO_UNI = 0.50
    RATIO_MCMC = 0.4
    RATIO_ELITE = 0.1

  
    IDX_PHYS = slice(0, 4)
    IDX_TAU = 4
    IDX_P_PREV = 5
    IDX_P = 6
    IDX_R = 7
    IDX_CHI = 8
    
    AUG_STATE_DIM = 9
    PHYS_STATE_DIM = 4