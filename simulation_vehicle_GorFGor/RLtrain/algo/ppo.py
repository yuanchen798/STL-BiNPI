import jax
import jax.numpy as jnp
import optax
from functools import partial
from config import TGPOConfig


@partial(jax.jit, static_argnames=['gamma', 'gae_lambda'])
def calculate_gae(
    rewards, 
    values, 
    next_values, 
    dones, 
    gamma=TGPOConfig.GAMMA,          
    gae_lambda=TGPOConfig.GAE_LAMBDA 
):
   
    values = jnp.squeeze(values)
    next_values = jnp.squeeze(next_values)

    deltas = rewards + gamma * next_values * (1.0 - dones) - values
    
   
    def scan_fn(carry, inputs):
        delta, done = inputs
        advantage_next = carry
        advantage = delta + gamma * gae_lambda * (1.0 - done) * advantage_next
        return advantage, advantage 
    

    deltas_T = deltas.T
    dones_T = dones.T
    
    init_advantage = jnp.zeros(deltas.shape[0])
    
    _, advantages_T = jax.lax.scan(
        scan_fn,
        init_advantage,
        (deltas_T, dones_T),
        reverse=True 
    )
    
    advantages = advantages_T.T
    targets = advantages + values
    
    return advantages, targets


def compute_log_prob(mean, log_std, action, pre_action=None):
    # the rollout acts with tanh(mean + std * noise) (planning/rollout.py). TGPOConfig.LOGP_PRETANH: Gaussian log-prob of the action
    # before that tanh, atanh(action), as it was sampled (the tanh's Jacobian does not depend on the parameters and cancels in the PPO
    # ratio); otherwise of the action after it (the original code)
    log_std = jnp.clip(log_std, -20, 2)
    if TGPOConfig.LOGP_PRETANH:
        # the sample before the tanh as the rollout drew it (planning/rollout.py pre_action); atanh(action) only as a fallback, wrong
        # once |u| is beyond ~7 (tanh rounds to +-1)
        action = pre_action if pre_action is not None else jnp.arctanh(jnp.clip(action, -1.0 + 1e-6, 1.0 - 1e-6))
    
    std = jnp.exp(log_std)
    var = jnp.square(std)
    log_prob = -0.5 * ((action - mean) ** 2 / var + 2 * log_std + jnp.log(2 * jnp.pi))
    return jnp.sum(log_prob, axis=-1)


def actor_loss_fn(actor_params, actor_apply_fn, batch, advantage):
  
    mean, log_std, z = actor_apply_fn(actor_params, batch['aug_state'], batch['time_vars'], True)
    
  
    log_prob = compute_log_prob(mean, log_std, batch['action'], batch.get('pre_action'))
    old_log_prob = batch['log_prob']
    

    ratio = jnp.exp(log_prob - old_log_prob)
    
  
    clip_eps = TGPOConfig.CLIP_EPS
    surr1 = ratio * advantage
    surr2 = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantage
    loss_actor = -jnp.mean(jnp.minimum(surr1, surr2))
    

    log_std_clamped = jnp.clip(log_std, -20, 2)
    entropy = jnp.sum(log_std_clamped + 0.5 * jnp.log(2 * jnp.pi * jnp.e), axis=-1)
    loss_ent = -jnp.mean(entropy)
    
    ent_coef = TGPOConfig.ENT_COEF
    # z: the actor's output before its mean (models/networks.py; the mean itself without MEAN_TANH). Beyond PRE_PEN_FREE it is pulled
    # back by PRE_PEN_COEF * (|z| - PRE_PEN_FREE)^2 (0: off, the original code): with MEAN_TANH a saturated tanh gives the mean no
    # gradient, without it the mean drifts where the action tanh(mean) is saturated anyway
    pre_pen = jnp.mean(jnp.sum(jnp.square(jnp.maximum(jnp.abs(z) - TGPOConfig.PRE_PEN_FREE, 0.0)), axis=-1))
    total_loss = loss_actor + ent_coef * loss_ent + TGPOConfig.PRE_PEN_COEF * pre_pen
    
    return total_loss, (loss_actor, loss_ent, jnp.mean(entropy), pre_pen, jnp.mean(jnp.abs(z) > 4.0, axis=0))

def critic_loss_fn(critic_params, critic_apply_fn, batch, target):
    values = critic_apply_fn(critic_params, batch['aug_state'], batch['time_vars'])
    

    values = jnp.squeeze(values)
    target = jnp.squeeze(target)
    
    loss_critic = jnp.mean(jnp.square(values - target))
    return loss_critic


@partial(jax.jit, static_argnames=['actor_apply_fn', 'critic_apply_fn'])
def update_step(
    actor_state,
    critic_state,
    batch,
    advantages,
    targets,
    actor_apply_fn,
    critic_apply_fn
):
   
    advantages = (advantages - jnp.mean(advantages)) / (jnp.std(advantages) + 1e-8)
    
    # --- Update Actor ---
    grad_actor_fn = jax.value_and_grad(actor_loss_fn, has_aux=True)
    (a_loss, (loss_clip, loss_ent, mean_ent, pre_pen, sat)), a_grads = grad_actor_fn(
        actor_state.params, 
        actor_apply_fn, 
        batch, 
        advantages
    )
    a_updates, new_actor_opt_state = actor_state.tx.update(a_grads, actor_state.opt_state, actor_state.params)
    new_actor_params = optax.apply_updates(actor_state.params, a_updates)
    
    # --- Update Critic ---
    grad_critic_fn = jax.value_and_grad(critic_loss_fn)
    c_loss, c_grads = grad_critic_fn(
        critic_state.params,
        critic_apply_fn,
        batch,
        targets
    )
    c_updates, new_critic_opt_state = critic_state.tx.update(c_grads, critic_state.opt_state, critic_state.params)
    new_critic_params = optax.apply_updates(critic_state.params, c_updates)
    
    # Update States
    new_actor_state = actor_state.replace(params=new_actor_params, opt_state=new_actor_opt_state)
    new_critic_state = critic_state.replace(params=new_critic_params, opt_state=new_critic_opt_state)
    
    info = {
        "loss_actor": a_loss,
        "loss_critic": c_loss,
        "entropy": mean_ent,
        "pre_pen": pre_pen,
        "sat": sat
    }
    
    return new_actor_state, new_critic_state, info