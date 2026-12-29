import jax
import jax.numpy as jnp


# q_index_fp8, k_index_cache_fp8, weights, seq_lens, block_table are tensors on device
@jax.jit
def solve(
    q_index_fp8: jax.Array,
    k_index_cache_fp8: jax.Array,
    weights: jax.Array,
    seq_lens: jax.Array,
    block_table: jax.Array,
    batch_size: int,
    num_pages: int,
    max_num_pages: int,
) -> jax.Array:
    # return output tensor directly
    pass
