import cutlass
import cutlass.cute as cute


# q, k, cos_sin_cache, positions, q_out, k_out are tensors on the GPU
@cute.jit
def solve(
    q: cute.Tensor,
    k: cute.Tensor,
    cos_sin_cache: cute.Tensor,
    positions: cute.Tensor,
    q_out: cute.Tensor,
    k_out: cute.Tensor,
    num_tokens: cute.Int32,
    num_qo_heads: cute.Int32,
    num_kv_heads: cute.Int32,
    max_seq_len: cute.Int32,
):
    pass
