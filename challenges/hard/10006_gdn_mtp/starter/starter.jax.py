import jax
import jax.numpy as jnp


# q, k, v, initial_state, initial_state_indices, A_log, a, dt_bias, b are tensors on device
@jax.jit
def solve(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    initial_state: jax.Array,
    initial_state_indices: jax.Array,
    A_log: jax.Array,
    a: jax.Array,
    dt_bias: jax.Array,
    b: jax.Array,
    scale: float,
    batch_size: int,
    seq_len: int,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    pool_size: int,
) -> tuple[jax.Array, jax.Array]:
    # return output tensor directly
    pass
