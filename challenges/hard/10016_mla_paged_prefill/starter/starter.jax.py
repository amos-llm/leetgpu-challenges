import jax
import jax.numpy as jnp


# q_nope, q_pe, ckv_cache, kpe_cache, qo_indptr, kv_indptr, kv_indices are tensors on device
@jax.jit
def solve(
    q_nope: jax.Array,
    q_pe: jax.Array,
    ckv_cache: jax.Array,
    kpe_cache: jax.Array,
    qo_indptr: jax.Array,
    kv_indptr: jax.Array,
    kv_indices: jax.Array,
    sm_scale: float,
    total_q: int,
    num_qo_heads: int,
    num_pages: int,
    len_indptr: int,
    num_kv_indices: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
) -> tuple[jax.Array, jax.Array]:
    # return output tensor directly
    pass
