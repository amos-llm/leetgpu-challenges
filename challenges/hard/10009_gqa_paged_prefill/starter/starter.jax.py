import jax
import jax.numpy as jnp


# q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, kv_last_page_len are tensors on device
@jax.jit
def solve(
    q: jax.Array,
    k_cache: jax.Array,
    v_cache: jax.Array,
    qo_indptr: jax.Array,
    kv_indptr: jax.Array,
    kv_indices: jax.Array,
    kv_last_page_len: jax.Array,
    sm_scale: float,
    total_q: int,
    num_qo_heads: int,
    head_dim: int,
    num_pages: int,
    num_kv_heads: int,
    len_indptr: int,
    num_kv_indices: int,
    last_page_lengths: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
) -> tuple[jax.Array, jax.Array]:
    # return output tensor directly
    pass
