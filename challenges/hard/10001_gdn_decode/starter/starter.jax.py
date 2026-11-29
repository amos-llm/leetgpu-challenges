import jax
import jax.numpy as jnp


# q, k, v, state, A_log, a, dt_bias, b are tensors on device
@jax.jit
def solve(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    state: jax.Array,
    A_log: jax.Array,
    a: jax.Array,
    dt_bias: jax.Array,
    b: jax.Array,
    scale: float,
    batch_size: int,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
) -> tuple[jax.Array, jax.Array]:
    # return output tensor directly
    pass
