# cbf_functions.py
import numpy as np
import jax
import jax.numpy as jnp
from jax import nn as jax_nn

@jax.jit
def h_parts_jax(x, t):
    
    


    
   
    x1 = x[0]
    x2 = x[1]

   
    # until task: funnels with slope a = 6 (ordered9: 4), radius sqrt(6 (T - t) + 0.65), 0.81 m at the deadline T;
    # with a = 4 the start (10.6-12.0 m from G0) and the hand-over G1 -> G2 at 44 s (7.5 m) were infeasible
    b1_original = -6.0 * t + 167.7 + 0.95 - jnp.power(x1 - 2.5, 2) - jnp.power(x2 - 2.5, 2) # 0到28s, G0 at (2.5, 2.5)
    b1 = jnp.where(t > 28.00, jnp.inf, b1_original)
    # stay task F_[0, 40 s] G_[0, 5 s] G1 (Always as in the thesis TV-CBF: the funnel converges at 40 s, then stays constant):
    # funnel to 40 s, then d <= 0.81 m held on [40, 45 s], released afterwards
    b12_original = -6.0 * jnp.minimum(t, 40.0) + 239.7 + 0.95 - jnp.power(x1 + 2.5, 2) - jnp.power(x2 + 2.5, 2) # G1 at (-2.5, -2.5)
    b12 = jnp.where(t > 45.00, jnp.inf, b12_original)
    b13 = -6.0 * t + 359.7 + 0.95 - jnp.power(x1 + 2.5, 2) - jnp.power(x2 - 5.0, 2) # 44到60s
    # until task (low level, by time): stay out of G1 (radius 1.0 + 0.2 robot margin, as the obstacles) until 28 s
    b_avoid = jnp.where(t > 28.00, jnp.inf, - 1.44 + jnp.power(x1 + 2.5, 2) + jnp.power(x2 + 2.5, 2))

   
    b2 = - 1.44 + jnp.power(x1 + 2.5, 2) + jnp.power(x2, 2)
    # b2 = - 2.89 + jnp.power(x1 + 2.5, 2) + jnp.power(x2, 2)
    
    b3 = - 1.44 + jnp.power(x1 - 6.0, 2) + jnp.power(x2 + 2.5, 2)
    # b3 = - 1.44 + jnp.power(x1, 2) + jnp.power(x2 + 5.0, 2)
    
    
    b4 = - 1.44 + jnp.power(x1 - 2.5, 2) + jnp.power(x2, 2)
    
    b5 = - 1.44 + jnp.power(x1 - 2.5, 2) + jnp.power(x2 - 5.0, 2)
    # b5 = - 1.00 + jnp.power(x1, 2) + jnp.power(x2 - 5.0, 2)
    
    
    b6 = - 1.44 + jnp.power(x1 - 2.5, 2) + jnp.power(x2 + 2.5, 2)  # until task: obstacle at the former G0 (2.5, -2.5)
    # b6 = - 1.00 + jnp.power(x1 + 2.5, 2) + jnp.power(x2 + 3.0, 2)
    
    b7 = - 1.44 + jnp.power(x1 - 6.0, 2) + jnp.power(x2 - 2.5, 2)
    # b7 = - 1.00 + jnp.power(x1 + 1.0, 2) + jnp.power(x2 - 2.5, 2)
    
    
    b8 = - 1.44 + jnp.power(x1 - 6.0, 2) + jnp.power(x2 - 5.0, 2)
    # b8 = - 1.00 + jnp.power(x1 - 5.0, 2) + jnp.power(x2 - 5.0, 2)
    
    
    
    b9 = - 1.44 + jnp.power(x1 - 6.0, 2) + jnp.power(x2, 2)
    
    
    # b10 = - 1.00 + jnp.power(x1 + 5.0, 2) + jnp.power(x2 - 2.5, 2)
    b10 = - 1.44 + jnp.power(x1 + 2.5, 2) + jnp.power(x2 - 2.5, 2)


    b11 = 95.8441 - jnp.power(x1, 2) - jnp.power(x2, 2)


    neg_b = jnp.array([-b1, -b2, -b3, -b4, -b5, -b6, -b7, -b8, -b9, -b10, -b11, -b12, -b13, -b_avoid])
    alpha = 100.0
    h = -jax_nn.logsumexp(neg_b * alpha) / alpha
    h_safe = jnp.min(jnp.stack([b2, b3, b4, b5, b6, b7, b8, b9, b10, b11]))
    
    

    
    
    
    
    
    
    
    

    return jnp.stack([h, h_safe])

@jax.jit
def h_x_jax(x, t):
    return h_parts_jax(x, t)[0]


def h_x_numpy(x, t):
    
    
    
   
    
    
    
   
    x1 = x[0]
    x2 = x[1]

  
    # until task: funnels with slope a = 6 (ordered9: 4), radius sqrt(6 (T - t) + 0.65), 0.81 m at the deadline T;
    # with a = 4 the start (10.6-12.0 m from G0) and the hand-over G1 -> G2 at 44 s (7.5 m) were infeasible
    b1_original = -6.0 * t + 167.7 + 0.95 - np.power(x1 - 2.5, 2) - np.power(x2 - 2.5, 2) # 0到28s, G0 at (2.5, 2.5)
    b1 = np.where(t > 28.00, np.inf, b1_original)
    # stay task F_[0, 40 s] G_[0, 5 s] G1 (Always as in the thesis TV-CBF: the funnel converges at 40 s, then stays constant):
    # funnel to 40 s, then d <= 0.81 m held on [40, 45 s], released afterwards
    b12_original = -6.0 * np.minimum(t, 40.0) + 239.7 + 0.95 - np.power(x1 + 2.5, 2) - np.power(x2 + 2.5, 2) # G1 at (-2.5, -2.5)
    b12 = np.where(t > 45.00, np.inf, b12_original)
    b13 = -6.0 * t + 359.7 + 0.95 - np.power(x1 + 2.5, 2) - np.power(x2 - 5.0, 2) # 44到60s
    # until task (low level, by time): stay out of G1 (radius 1.0 + 0.2 robot margin, as the obstacles) until 28 s
    b_avoid = np.where(t > 28.00, np.inf, - 1.44 + np.power(x1 + 2.5, 2) + np.power(x2 + 2.5, 2))

  
    b2 = - 1.44 + np.power(x1 + 2.5, 2) + np.power(x2, 2)
    b3 = - 1.44 + np.power(x1 - 6.0, 2) + np.power(x2 + 2.5, 2)
    b4 = - 1.44 + np.power(x1 - 2.5, 2) + np.power(x2, 2)
    b5 = - 1.44 + np.power(x1 - 2.5, 2) + np.power(x2 - 5.0, 2)
    b6 = - 1.44 + np.power(x1 - 2.5, 2) + np.power(x2 + 2.5, 2)  # until task: obstacle at the former G0 (2.5, -2.5)
    b7 = - 1.44 + np.power(x1 - 6.0, 2) + np.power(x2 - 2.5, 2)
    b8 = - 1.44 + np.power(x1 - 6.0, 2) + np.power(x2 - 5.0, 2)
    b9 = - 1.44 + np.power(x1 - 6.0, 2) + np.power(x2, 2)
    b10 = - 1.44 + np.power(x1 + 2.5, 2) + np.power(x2 - 2.5, 2)

  
    b11 = 95.8441 - np.power(x1, 2) - np.power(x2, 2)

  
    neg_b = np.array([-b1, -b2, -b3, -b4, -b5, -b6, -b7, -b8, -b9, -b10, -b11, -b12, -b13, -b_avoid])
    alpha = 100.0
    scaled_neg_b = neg_b * alpha

    m = np.max(scaled_neg_b)
    h = -(np.log(np.sum(np.exp(scaled_neg_b - m))) + m) / alpha
    


   
    


    
    return h
    