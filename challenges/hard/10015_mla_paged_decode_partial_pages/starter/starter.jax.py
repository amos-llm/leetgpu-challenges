import jax
import jax.numpy as jnp


# q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, kv_last_page_len are tensors on device
@jax.jit
def solve(
    q_nope: jax.Array,
    q_pe: jax.Array,
    ckv_cache: jax.Array,
    kpe_cache: jax.Array,
    kv_indptr: jax.Array,
    kv_indices: jax.Array,
    kv_last_page_len: jax.Array,
    sm_scale: float,
    batch_size: int,
    num_pages: int,
    len_indptr: int,
    num_kv_indices: int,
) -> tuple[jax.Array, jax.Array]:
    # return output tensor directly
    pass
