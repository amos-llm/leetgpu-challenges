import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


# q, k, v, state, A_log, a, dt_bias, b, cu_seqlens are tensors on device
@jax.jit
def solve(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    state: jax.Array,
    A_log: jax.Array,
    a: jax.Array,
    dt_bias: jax.Array,
    b: jax.Array,
    cu_seqlens: jax.Array,
    scale: float,
    total_seq_len: int,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    num_seqs: int,
    len_cu_seqlens: int,
    max_seqlen: int,
) -> tuple[jax.Array, jax.Array]:
    # return output tensor directly
    pass
