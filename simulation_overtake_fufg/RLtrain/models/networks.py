import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
from config import TGPOConfig


kernel_init = nn.initializers.orthogonal(np.sqrt(2))
action_init = nn.initializers.orthogonal(0.01)

def encode_progress(logic_state):
    # logic_state = (p_prev, p, r, chi): p_prev and p as TGPOConfig.P_INPUT (identical at every integer of the until_stay model up to G2)
    table = jnp.array(TGPOConfig.P_INPUT)
    p = table[jnp.clip(logic_state[..., :2].astype(jnp.int32), 0, table.shape[0] - 1)]
    r = jnp.minimum(logic_state[..., 2:3], 2.0)    # r = 3 (skip, one step, envs/logic.py) reads as r = 2 (goal completed)
    return jnp.concatenate([p, r, logic_state[..., 3:]], axis=-1)


class Actor(nn.Module):
    action_dim: int
    
    @nn.compact
    def __call__(self, aug_state, time_vars):
        """
        Actor Network: Input (s, t) -> Output (action_mean, log_std)
        """
        
        phys_state = aug_state[..., TGPOConfig.IDX_PHYS]
        norm_phys = phys_state / TGPOConfig.PHYS_SCALES
        
       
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
        
        
        mean = nn.Dense(self.action_dim, kernel_init=action_init)(x)
        mean = nn.tanh(mean)
        
        
        log_std = self.param('log_std', nn.initializers.zeros, (self.action_dim,))

        

        return mean, log_std

class Critic(nn.Module):
    @nn.compact
    def __call__(self, aug_state, time_vars):
        """
        Critic Network: Input (s, t) -> Output (Value)
        """
        
        phys_state = aug_state[..., TGPOConfig.IDX_PHYS]
        norm_phys = phys_state / TGPOConfig.PHYS_SCALES
        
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