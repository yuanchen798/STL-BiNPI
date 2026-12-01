import jax
import jax.numpy as jnp
from config import TGPOConfig
from planning.constraints import feasible

# draws per sample under TGPOConfig.TIME_CONSTRAINTS: the first feasible one is kept. simulation_vehicle_FandGF: with consecutive goals at
# least 4 s apart about 2.5% of the SAMPLING_WINDOWS box are feasible, so 512 draws (all fail with
# probability ~2e-6; 64 left 20% of the samples infeasible)
OVERSAMPLE = 512


def sample_uniform_times(rng_key, n_samples, n_vars):
    # independent uniform draws in SAMPLING_WINDOWS; with constraints (planning/constraints.py) OVERSAMPLE draws per sample,
    # of which the first feasible one is kept (the first draw if none is)
    sampling_windows = TGPOConfig.SAMPLING_WINDOWS
    k = OVERSAMPLE

    keys = jax.random.split(rng_key, n_vars)
    samples = []

    for i in range(n_vars):

        t_min, t_max = sampling_windows[i]

        t_i = jax.random.uniform(
            keys[i],
            shape=(n_samples * k, 1),
            minval=t_min,
            maxval=t_max
        )
        samples.append(t_i)

    times = jnp.concatenate(samples, axis=-1).reshape(n_samples, k, n_vars)
    first = jnp.argmax(feasible(times), axis=1)
    return times[jnp.arange(n_samples), first]
