import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random
from scipy.optimize import brentq
from scipy.signal import savgol_filter

import config
from model import jax_dynamics

# Log-MPPI (Mohamed et al., RA-L 2022): NLN-mixture sampling, quadratic goal cost + 1e7 * crash, SG smoothing
LAMBDA, NU, Q_GOAL, W_CRASH = 0.169, 1200.0, 2.5, 1e7
SG_ORDER, SG_WINDOW = 3, 51
INFLATE = 0.05           # costmap-style inflation [m] added to the collision geometry in the cost only
SIGMA_U_RATIO = 0.7      # NLN variance = 0.7 x variance of our MPPI noise (paper: ~30% lower than MPPI)
N_VIDEO = 20


def nln_var(var_n):
    s = np.sqrt(var_n)
    return var_n * np.exp(2 * np.exp(0.5 * s) + 2 * np.exp(s) * (np.exp(s) - 1))


def make_controller(crash_fn):
    var_u = SIGMA_U_RATIO * np.asarray(config.NOISE_SIGMA, dtype=float) ** 2
    var_n = np.array([brentq(lambda v: nln_var(v) - target, 1e-12, target) for target in var_u])
    sig_n = np.sqrt(var_n)
    mu_w, s_w = np.exp(0.5 * sig_n), np.sqrt(np.exp(sig_n) * (np.exp(sig_n) - 1))
    R = LAMBDA / sig_n
    M, N, dt = config.n_samples, config.N, config.dt
    sg = jnp.asarray(savgol_filter(np.eye(N), SG_WINDOW, SG_ORDER, axis=0))
    lim = jnp.array([config.MAX_OMEGA, config.MAX_ACCEL])

    @jax.jit
    def step(state, U, key, t0, goal, goal_on):
        k_n, k_w = random.split(key)
        du = random.normal(k_n, (M, N, 2)) * sig_n * jnp.exp(mu_w + s_w * random.normal(k_w, (M, N, 2)))

        def rollout(d):
            def f(carry, inp):
                x, t = carry
                u, dk = inp
                x, t = jax_dynamics(x, jnp.clip(u + dk, -lim, lim), dt=dt), t + dt
                g = goal[:2] + jnp.array([goal[2] * t, 0.0])
                c = goal_on * Q_GOAL * jnp.sum(jnp.array([goal[3], 1.0]) * (x[:2] - g) ** 2) + W_CRASH * crash_fn(x, t, INFLATE) \
                    + 0.5 * (1 - 1 / NU) * jnp.sum(R * dk ** 2) + jnp.sum(R * u * dk) + 0.5 * jnp.sum(R * u ** 2)
                return (x, t), (c, x[:2])
            _, (c, xy) = lax.scan(f, (state, t0), (U, d))
            return c.sum(), xy

        S, xy = jax.vmap(rollout)(du)
        w = jax.nn.softmax(-(S - S.min()) / LAMBDA)
        U_new = jnp.clip(sg @ jnp.clip(U + jnp.einsum("m,mnk->nk", w, du), -lim, lim), -lim, lim)
        return U_new[0], jnp.roll(U_new, -1, axis=0).at[-1].set(U_new[-1]), xy[:N_VIDEO, ::5]

    return step, var_n, var_u, R
