import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


# q, k, cos_sin_cache, positions are tensors on device
@jax.jit
def solve(
    q: jax.Array,
    k: jax.Array,
    cos_sin_cache: jax.Array,
    positions: jax.Array,
    num_tokens: int,
    num_qo_heads: int,
    num_kv_heads: int,
    max_seq_len: int,
) -> tuple[jax.Array, jax.Array]:
    # return output tensor directly
    pass
