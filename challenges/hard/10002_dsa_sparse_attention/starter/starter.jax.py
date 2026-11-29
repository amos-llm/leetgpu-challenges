import jax
import jax.numpy as jnp


# q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices are tensors on device
@jax.jit
def solve(
    q_nope: jax.Array,
    q_pe: jax.Array,
    ckv_cache: jax.Array,
    kpe_cache: jax.Array,
    sparse_indices: jax.Array,
    sm_scale: float,
    num_tokens: int,
    num_pages: int,
    page_size: int,
) -> tuple[jax.Array, jax.Array]:
    # return output tensor directly
    pass
