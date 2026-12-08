import jax
import jax.numpy as jnp


# q, k, v, qo_indptr, kv_indptr are tensors on device
@jax.jit
def solve(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    qo_indptr: jax.Array,
    kv_indptr: jax.Array,
    sm_scale: float,
    total_q: int,
    num_qo_heads: int,
    head_dim: int,
    total_kv: int,
    num_kv_heads: int,
    len_indptr: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
) -> tuple[jax.Array, jax.Array]:
    # return output tensor directly
    pass
