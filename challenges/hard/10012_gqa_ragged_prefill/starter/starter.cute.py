import cutlass
import cutlass.cute as cute


# q, k, v, qo_indptr, kv_indptr, output, lse are tensors on the GPU
@cute.jit
def solve(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    qo_indptr: cute.Tensor,
    kv_indptr: cute.Tensor,
    sm_scale: cute.Float32,
    output: cute.Tensor,
    lse: cute.Tensor,
    total_q: cute.Int32,
    num_qo_heads: cute.Int32,
    head_dim: cute.Int32,
    total_kv: cute.Int32,
    num_kv_heads: cute.Int32,
    len_indptr: cute.Int32,
    max_seqlen_q: cute.Int32,
    max_seqlen_k: cute.Int32,
):
    pass
