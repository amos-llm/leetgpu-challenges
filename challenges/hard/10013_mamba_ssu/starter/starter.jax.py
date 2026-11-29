import jax
import jax.numpy as jnp


# state, x, dt, A, B, C, D, dt_bias, state_batch_indices are tensors on device
@jax.jit
def solve(
    state: jax.Array,
    x: jax.Array,
    dt: jax.Array,
    A: jax.Array,
    B: jax.Array,
    C: jax.Array,
    D: jax.Array,
    dt_bias: jax.Array,
    state_batch_indices: jax.Array,
    state_cache_size: int,
    nheads: int,
    batch_size: int,
    ngroups: int,
) -> tuple[jax.Array, jax.Array]:
    # return output tensor directly
    pass
