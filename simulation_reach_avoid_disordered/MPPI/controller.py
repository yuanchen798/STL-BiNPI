# MPPI/controller.py
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random
from functools import partial

import config
from model import jax_dynamics
from cbf_functions import h_x_jax, h_parts_jax

RA_N_RISK, RA_K_RISK = 128, 50
RA_ALPHA, RA_CU, RA_B = 0.9, 0.0, 1.0
RA_H = 0  # CBF part in the RA risk: 0 full h (as in the MPPI cost), 1 h_safe


# Gaussian noise of --noa / --nop, fixed and the same in all scenarios: std = sqrt(V) * NOA_STD on the commanded (omega, a)
# (clipped to the actuator limits afterwards), std = sqrt(V) * dt * NOP_SCALE on the state (x, y, theta, v) after each
# plant step of dt = 0.02 s, i.e. sqrt(V) * (0.04 m, 0.04 m, 0.02 rad, 0.08 m/s)
NOA_STD = jnp.array([1.0, 4.0])              # rad/s, m/s^2
NOP_SCALE = jnp.array([2.0, 2.0, 1.0, 4.0])  # m/s, m/s, rad/s, m/s^2


def noisy_step(x, u, k_a, k_p, noa, nop, dt):
    lim = jnp.array([config.MAX_OMEGA, config.MAX_ACCEL])
    u = jnp.clip(u + noa ** 0.5 * NOA_STD * random.normal(k_a, (2,)), -lim, lim)
    return jax_dynamics(x, u, dt=dt) + nop ** 0.5 * dt * NOP_SCALE * random.normal(k_p, (4,))


@partial(jax.jit, static_argnames="ra")
def jax_mppi(state, U, rng_key, t_start,
             n_samples=config.n_samples,
             N=config.N,
             R=config.R,
             dt=config.dt,
             cbf_cost_weight=1e4, ra=False, noa=0.0, nop=0.0):

    # --- Cost Calculation Function ---
    def scan_fn(carry, u): 
        cost, sim_state, t_k = carry
        
        # 1. Cost of control: u is a physical quantity, and R is adjusted for a physical magnitude
        new_cost = cost + jnp.dot(u, jnp.dot(R, u))
        
        # 2. Kinetic deduction
        new_state = jax_dynamics(sim_state, u, dt=dt)

        t_next = t_k + dt

        # 3. CBF Barrier Cost
        barrier_value = h_x_jax(new_state, t_next)
        cbf_cost = cbf_cost_weight * jnp.clip(-barrier_value, 0.0, np.inf)

        new_cost += cbf_cost
        return (new_cost, new_state, t_next), None

    # --- Sampling and Evaluation ---
    def single_sample_cost(rng_subkey):
        # [Modification] Noise Generation (Physical Space)
        noise = random.normal(rng_subkey, (N, 2))
        # noise_scaled: [N, 2] * [sigma_omega, sigma_accel]
        noise_scaled = noise * jnp.array(config.NOISE_SIGMA)
        
        u_seq = U + noise_scaled
        
        # [Core Modification] Physical Clipping
        # Truncated against Omega
        u_seq = u_seq.at[:, 0].set(jnp.clip(u_seq[:, 0], -config.MAX_OMEGA, config.MAX_OMEGA))
        # Truncated against Accel
        u_seq = u_seq.at[:, 1].set(jnp.clip(u_seq[:, 1], -config.MAX_ACCEL, config.MAX_ACCEL))
        
        # Scan the track
        cost_and_state, _ = lax.scan(scan_fn, (0.0, state, t_start), u_seq)
        
        return (cost_and_state[0], cost_and_state[1]), u_seq

    # --- Parallel Computing ---
    rng_keys = random.split(rng_key, n_samples)
    all_costs_and_state, all_seqs = jax.vmap(single_sample_cost)(rng_keys)

    # --- Path Integral Weighting ---
    final_costs = all_costs_and_state[0]
    if ra:
        def risk(U_m, key):
            def one(k):
                def step(carry, inp):
                    x, t = carry
                    u, kk = inp
                    k_a, k_p = random.split(kk)
                    x, t = noisy_step(x, u, k_a, k_p, noa, nop, dt), t + dt
                    return (x, t), jnp.maximum(-h_parts_jax(x, t)[RA_H], 0.0)
                _, l = lax.scan(step, (state, t_start), (U_m[:RA_K_RISK], random.split(k, RA_K_RISK)))
                return l.sum()
            L = jax.vmap(one)(random.split(key, RA_N_RISK))
            L = RA_B * (L - L.mean()) + L.mean()
            return lax.top_k(L, int(np.ceil((1 - RA_ALPHA) * RA_N_RISK)))[0].mean()
        cvar = jax.vmap(risk)(all_seqs, random.split(random.fold_in(rng_key, 2), n_samples))
        final_costs = final_costs + cbf_cost_weight * cvar * (cvar > RA_CU)
    temperature = config.Temperature
    
    min_cost = jnp.min(final_costs)
    exp_cost = jnp.exp(-temperature * (final_costs - min_cost))
    denom = jnp.sum(exp_cost) + 1e-10
    
    best_U = jnp.sum(exp_cost[..., None, None] * all_seqs, axis=0) / denom

    # --- Warm Start ---
    new_U = jnp.roll(best_U, shift=-1, axis=0)
    new_U = new_U.at[-1].set(new_U[-2])
    
    return best_U[0], new_U, all_seqs