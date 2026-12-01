import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
from config import TGPOConfig


kernel_init = nn.initializers.orthogonal(np.sqrt(2))
action_init = nn.initializers.orthogonal(0.01)

def encode_progress(logic_state):
    # logic_state = (p_prev, p, r, chi): p_prev and p as TGPOConfig.P_INPUT
    table = jnp.array(TGPOConfig.P_INPUT)
    p = table[jnp.clip(logic_state[..., :2].astype(jnp.int32), 0, table.shape[0] - 1)]
    r = jnp.minimum(logic_state[..., 2:3], 2.0)    # r = 3 (skip, one step, envs/logic.py) reads as r = 2 (goal completed)
    return jnp.concatenate([p, r, logic_state[..., 3:]], axis=-1)


def encode_phys(phys):
    # (x, y, theta, v) -> (x / 24, y / 24, cos theta, sin theta, v / 3): the heading without the jump at +-pi (the robot drives in
    # all directions on the square map)
    s = TGPOConfig.PHYS_SCALES
    return jnp.concatenate([phys[..., 0:2] / s[0:2], jnp.cos(phys[..., 2:3]), jnp.sin(phys[..., 2:3]), phys[..., 3:4] / s[3]], axis=-1)


class Actor(nn.Module):
    action_dim: int
    
    @nn.compact
    def __call__(self, aug_state, time_vars, return_pre=False):
        """
        Actor Network: Input (s, t) -> Output (action_mean, log_std); with return_pre also z, the mean before its tanh (algo/ppo.py
        penalises |z| beyond TGPOConfig.PRE_PEN_FREE)
        """
        
        norm_phys = encode_phys(aug_state[..., TGPOConfig.IDX_PHYS])
        
       
        tau = aug_state[..., TGPOConfig.IDX_TAU:TGPOConfig.IDX_TAU+1]
        norm_tau = tau / TGPOConfig.TIME_SCALE
        
       
        logic_state = encode_progress(aug_state[..., TGPOConfig.IDX_P_PREV:])
        
       
        time_flat = time_vars.reshape(time_vars.shape[0], -1)
        norm_time = time_flat / TGPOConfig.TIME_SCALE
        
       
        x = jnp.concatenate([norm_phys, norm_tau, logic_state, norm_time], axis=-1)
        
       
        x = nn.Dense(512, kernel_init=kernel_init)(x)
        x = nn.relu(x)
        x = nn.Dense(512, kernel_init=kernel_init)(x)
        x = nn.relu(x)
        x = nn.Dense(512, kernel_init=kernel_init)(x)
        x = nn.relu(x) 
        
        
        z = nn.Dense(self.action_dim, kernel_init=action_init)(x)
        # TGPOConfig.MEAN_TANH False (this planner): the mean before the rollout's tanh is z itself (with the inner tanh it is
        # limited to [-1, 1], deterministic actions to tanh(1) = 0.76, and saturates without gradient)
        mean = nn.tanh(z) if TGPOConfig.MEAN_TANH else z
        
        
        log_std = self.param('log_std', nn.initializers.zeros, (self.action_dim,))

        

        return (mean, log_std, z) if return_pre else (mean, log_std)

class Critic(nn.Module):
    @nn.compact
    def __call__(self, aug_state, time_vars):
        """
        Critic Network: Input (s, t) -> Output (Value)
        """
        
        norm_phys = encode_phys(aug_state[..., TGPOConfig.IDX_PHYS])
        
        tau = aug_state[..., TGPOConfig.IDX_TAU:TGPOConfig.IDX_TAU+1]
        norm_tau = tau / TGPOConfig.TIME_SCALE
        
        logic_state = encode_progress(aug_state[..., TGPOConfig.IDX_P_PREV:])
        
        time_flat = time_vars.reshape(time_vars.shape[0], -1)
        norm_time = time_flat / TGPOConfig.TIME_SCALE
        
        x = jnp.concatenate([norm_phys, norm_tau, logic_state, norm_time], axis=-1)
        
       
        x = nn.Dense(512, kernel_init=kernel_init)(x)
        x = nn.relu(x)
        x = nn.Dense(512, kernel_init=kernel_init)(x)
        x = nn.relu(x)
        x = nn.Dense(512, kernel_init=kernel_init)(x)
        x = nn.relu(x) 
        
        
        value = nn.Dense(1, kernel_init=kernel_init)(x)
        
        return jnp.squeeze(value, -1)