# cbf_functions.py
import numpy as np
import jax
import jax.numpy as jnp
from jax import nn as jax_nn

# reach flags carried through the rollouts: [G0 reached, start of the current stay in G1 (inf: none), G1 stay done, G2 reached]
INIT_REACH_FLAGS = jnp.array([0.0, jnp.inf, 0.0, 0.0])

@jax.jit
def h_parts_jax(x, t, time_vars, reach_flags):
    

    


    
    
    flag1, start2, flag2, flag3 = reach_flags[0] > 0.5, reach_flags[1], reach_flags[2] > 0.5, reach_flags[3] > 0.5
    x1 = x[0]
    x2 = x[1]

  
    t_rl_1 = jnp.round(time_vars[0]) * 0.2
    d1 = jnp.sqrt(jnp.power(x1 - 2.5, 2) + jnp.power(x2 - 2.5, 2))  # until task: G0 at (2.5, 2.5)
    b1_hard_val = -2.0 * t + 55.99 + 1.0 - d1
    b1_rl_val = -2.0 * t + t_rl_1 * 2.0 + 0.99 - d1
    
   
    is_t1_match = (t > t_rl_1 - 1e-4) & (t <= 28.00)
    flag1_new = flag1 | (is_t1_match & (d1 <= 0.99))

    b1_rl = jnp.where(t > t_rl_1, jnp.inf, b1_rl_val)
    b1_hard = jnp.where(t > 28.00, jnp.inf,
                jnp.where(flag1_new, jnp.inf, b1_hard_val))



 
    t_rl_2 = jnp.round(time_vars[1]) * 0.2
    d2 = jnp.sqrt(jnp.power(x1 + 2.5, 2) + jnp.power(x2 + 2.5, 2))  # until task: G1 at (-2.5, -2.5)
    # stay task F_[0, 40 s] G_[0, 5 s] G1: each funnel converges at the start of its stay and is then held for 5 s (TV-CBF of Always);
    # RL: stay [t_rl_2, t_rl_2 + 5]; hard (spec): stay [40, 45], released once a 5 s stay started within [t_rl_2, 40] is done
    b12_hard_val = -2.0 * jnp.minimum(t, 40.0) + 79.99 + 1.0 - d2
    b12_rl_val = -2.0 * jnp.minimum(t, t_rl_2) + t_rl_2 * 2.0 + 0.99 - d2

    in2 = d2 <= 0.99
    start2_new = jnp.where(in2, jnp.where(jnp.isinf(start2) & (t > t_rl_2 - 1e-4) & (t <= 40.00), t, start2), jnp.inf)
    flag2_new = flag2 | (in2 & (t - start2_new >= 5.0 - 1e-4))

    b12_rl = jnp.where((t > t_rl_2 + 5.0) | flag2_new, jnp.inf, b12_rl_val)
    b12_hard = jnp.where(t > 45.00, jnp.inf,
                jnp.where(flag2_new, jnp.inf, b12_hard_val))

    # until task: stay out of G1 (radius 1.0 + robot margin, 1.94 as the obstacles here) until G0 is reached or its deadline 28 s has passed
    b_avoid = jnp.where(flag1_new | (t > 28.00), jnp.inf, - 1.94 + jnp.power(x1 + 2.5, 2) + jnp.power(x2 + 2.5, 2))
    
    
    
  
    t_rl_3 = jnp.round(time_vars[2]) * 0.2
    d3 = jnp.sqrt(jnp.power(x1 + 2.5, 2) + jnp.power(x2 - 5.0, 2))
    b13_hard_val = -2.0 * t + 119.99 + 1.0 - d3
    b13_rl_val = -2.0 * t + t_rl_3 * 2.0 + 0.99 - d3
    
    is_t3_match = (t > t_rl_3 - 1e-4) & (t <= 60.00)
    flag3_new = flag3 | (is_t3_match & (d3 <= 0.99))

    b13_rl = jnp.where(t > t_rl_3, jnp.inf, b13_rl_val)

    b13_hard = jnp.where(t > 60.00, jnp.inf,
                jnp.where(flag3_new, jnp.inf, b13_hard_val))



    b2 = - 1.94 + jnp.power(x1 + 2.5, 2) + jnp.power(x2, 2)
    # b2 = - 2.89 + jnp.power(x1 + 2.5, 2) + jnp.power(x2, 2)
    
    b3 = - 1.94 + jnp.power(x1 - 6.0, 2) + jnp.power(x2 + 2.5, 2)
    # b3 = - 1.44 + jnp.power(x1, 2) + jnp.power(x2 + 5.0, 2)
    
    
    b4 = - 1.94 + jnp.power(x1 - 2.5, 2) + jnp.power(x2, 2)
    
    b5 = - 1.94 + jnp.power(x1 - 2.5, 2) + jnp.power(x2 - 5.0, 2)
    # b5 = - 1.00 + jnp.power(x1, 2) + jnp.power(x2 - 5.0, 2)
    
    
    b6 = - 1.94 + jnp.power(x1 - 2.5, 2) + jnp.power(x2 + 2.5, 2)  # until task: obstacle at the former G0 (2.5, -2.5)
    # b6 = - 1.00 + jnp.power(x1 + 2.5, 2) + jnp.power(x2 + 3.0, 2)
    
    b7 = - 1.94 + jnp.power(x1 - 6.0, 2) + jnp.power(x2 - 2.5, 2)
    # b7 = - 1.00 + jnp.power(x1 + 1.0, 2) + jnp.power(x2 - 2.5, 2)
    
    
    b8 = - 1.94 + jnp.power(x1 - 6.0, 2) + jnp.power(x2 - 5.0, 2)
    # b8 = - 1.00 + jnp.power(x1 - 5.0, 2) + jnp.power(x2 - 5.0, 2)
    
    
    
    b9 = - 1.94 + jnp.power(x1 - 6.0, 2) + jnp.power(x2, 2)
    
    
    # b10 = - 1.00 + jnp.power(x1 + 5.0, 2) + jnp.power(x2 - 2.5, 2)
    b10 = - 1.94 + jnp.power(x1 + 2.5, 2) + jnp.power(x2 - 2.5, 2)

   
    b11 = 95.8441 - jnp.power(x1, 2) - jnp.power(x2, 2)

    all_b = jnp.concatenate([
        jnp.atleast_1d(b1_rl), jnp.atleast_1d(b1_hard),      
        jnp.atleast_1d(b2), jnp.atleast_1d(b3), jnp.atleast_1d(b4), 
        jnp.atleast_1d(b5), jnp.atleast_1d(b6), jnp.atleast_1d(b7), 
        jnp.atleast_1d(b8), jnp.atleast_1d(b9), jnp.atleast_1d(b10), 
        jnp.atleast_1d(b11),          
        jnp.atleast_1d(b12_rl), jnp.atleast_1d(b12_hard),     
        jnp.atleast_1d(b13_rl), jnp.atleast_1d(b13_hard),     
        jnp.atleast_1d(b_avoid),
    ], axis=-1)

    

    h = jnp.min(all_b, axis=-1)
    h_safe = jnp.min(jnp.stack([b2, b3, b4, b5, b6, b7, b8, b9, b10, b11]))
    h_hard = jnp.minimum(h_safe, jnp.minimum(jnp.minimum(jnp.minimum(b1_hard, b12_hard), b13_hard), b_avoid))
    

    new_reach_flags = jnp.array([flag1_new, start2_new, flag2_new, flag3_new], dtype=jnp.float32)
    
    

    
    return jnp.stack([h, h_hard, h_safe], axis=-1), new_reach_flags
    
    
    


    
    
    
    
    


@jax.jit
def h_x_jax(x, t, time_vars, reach_flags):
    hs, new_reach_flags = h_parts_jax(x, t, time_vars, reach_flags)
    return hs[..., 0], new_reach_flags
