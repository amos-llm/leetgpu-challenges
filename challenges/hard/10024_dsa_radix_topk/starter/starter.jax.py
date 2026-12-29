import jax
import jax.numpy as jnp


# logits, seq_lens, block_table are tensors on device
@jax.jit
def solve(
    logits: jax.Array,
    seq_lens: jax.Array,
    block_table: jax.Array,
    batch_size: int,
    num_pages: int,
    max_num_pages: int,
) -> jax.Array:
    # return output tensor directly
    pass
