import jax
import jax.numpy as jnp
import distrax
from functools import partial
from config import TGPOConfig
from envs.dynamics import unicycle_step
from envs.logic import update_augmented_state
from envs.rewards import compute_dense_reward

# process noise of the noise fine-tuning, fixed and the same in all scenarios (as NOP_SCALE in rlmppi.py): x, y, theta, v
NOP_SCALE = jnp.array([2.0, 2.0, 1.0, 4.0])  # m/s, m/s, rad/s, m/s^2

@partial(jax.jit, static_argnames=['actor_apply_fn', 'scenario'])
def rollout_episode(
    rng_key,
    actor_apply_fn,
    actor_params,
    init_aug_states,
    time_vars,
    scenario,
    nop=0.0
):

    
    batch_size = init_aug_states.shape[0]
    
    
    obstacles = scenario.obstacles
    subgoals = scenario.subgoals


    def env_step(carry, _):

        current_aug_state, key = carry
        

        key, subkey = jax.random.split(key)

        mean, log_std = actor_apply_fn(actor_params, current_aug_state, time_vars)
        std = jnp.exp(log_std)
        noise = jax.random.normal(subkey, mean.shape)
        action = jnp.tanh(mean + noise * std) # 采样
        # mean, log_std = actor_apply_fn(actor_params, current_aug_state, time_vars)
        # pi = distrax.MultivariateNormalDiag(mean, jnp.exp(log_std))
        # action = jnp.tanh(pi.sample(seed=subkey)) 
        

        current_phys = current_aug_state[:, TGPOConfig.IDX_PHYS]
        next_phys = jax.vmap(unicycle_step)(current_phys, action)
        # process noise as in rl.py --nop: 10 independent 0.02 s draws add up to relative variance nop / 10 per 0.2 s step,
        # i.e. std sqrt(nop / 10) * 0.2 s * NOP_SCALE = sqrt(10 nop) * (0.04 m, 0.04 m, 0.02 rad, 0.08 m/s)
        next_phys = next_phys + jnp.sqrt(jnp.reshape(nop, (-1, 1)) / 10.0) * TGPOConfig.DT * NOP_SCALE * jax.random.normal(jax.random.fold_in(subkey, 1), next_phys.shape)
        

        next_aug_logic_part = jax.vmap(update_augmented_state, in_axes=(0, 0, 0, None, None))(
            current_aug_state, next_phys, time_vars, subgoals, obstacles
        )
        

        next_aug_state = jnp.concatenate([next_phys, next_aug_logic_part], axis=-1)
        

        # (Batch, 9), (Batch, 9), (Batch, 4), (N_goals, 4)
        reward = jax.vmap(compute_dense_reward, in_axes=(0, 0, 0, None))(
            current_aug_state, next_aug_state, next_phys, subgoals
        )
        

        transition = {
            'obs': current_aug_state,
            'action': action,
            'reward': reward,
            'next_obs': next_aug_state,
            'phys_state': current_phys
        }
        
        return (next_aug_state, key), transition


    # carry: (init_aug_states, rng_key)
    scan_len = int(TGPOConfig.TIME_SCALE)
    
    (final_aug_state, _), transitions = jax.lax.scan(
        env_step,
        (init_aug_states, rng_key),
        None, # xs=None 
        length=scan_len
    )
    

    def transpose_batch(x):
        return jnp.swapaxes(x, 0, 1)
    

    batch_transitions = jax.tree_util.tree_map(transpose_batch, transitions)
    

    phys_traj = batch_transitions['phys_state']
    
    return phys_traj, batch_transitions