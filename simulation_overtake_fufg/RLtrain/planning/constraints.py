import numpy as np
import jax.numpy as jnp
from config import TGPOConfig


def constraint_matrix(n_vars):
    # TGPOConfig.TIME_CONSTRAINTS (the FUFG until) as (A, lo, hi), lo <= A tau <= hi
    rows = TGPOConfig.TIME_CONSTRAINTS
    A, lo, hi = np.zeros((len(rows), n_vars)), np.full(len(rows), -np.inf), np.full(len(rows), np.inf)
    for r, (w, l, h) in enumerate(rows):
        for i, c in w.items():
            A[r, i] = c
        lo[r], hi[r] = l, h
    return jnp.asarray(A), jnp.asarray(lo), jnp.asarray(hi)


def feasible(times):
    """(..., n_vars) -> (...,) bool: the linear time-variable constraints (TGPOConfig.TIME_CONSTRAINTS) on the
    rounded times, as the training logic uses them (round(tau)); True without constraints"""
    A, lo, hi = constraint_matrix(times.shape[-1])
    v = jnp.round(times) @ A.T
    return jnp.all((v >= lo) & (v <= hi), axis=-1)
