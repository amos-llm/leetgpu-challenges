import cutlass
import cutlass.cute as cute


# q, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len, output, lse are tensors on the GPU
@cute.jit
def solve(
    q: cute.Tensor,
    k_cache: cute.Tensor,
    v_cache: cute.Tensor,
    kv_indptr: cute.Tensor,
    kv_indices: cute.Tensor,
    kv_last_page_len: cute.Tensor,
    sm_scale: cute.Float32,
    output: cute.Tensor,
    lse: cute.Tensor,
    batch_size: cute.Int32,
    num_qo_heads: cute.Int32,
    head_dim: cute.Int32,
    num_pages: cute.Int32,
    num_kv_heads: cute.Int32,
    len_indptr: cute.Int32,
    num_kv_indices: cute.Int32,
):
    pass
