import cutlass
import cutlass.cute as cute


# q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, output, lse are tensors on the GPU
@cute.jit
def solve(
    q_nope: cute.Tensor,
    q_pe: cute.Tensor,
    ckv_cache: cute.Tensor,
    kpe_cache: cute.Tensor,
    sparse_indices: cute.Tensor,
    sm_scale: cute.Float32,
    output: cute.Tensor,
    lse: cute.Tensor,
    num_tokens: cute.Int32,
    num_pages: cute.Int32,
    page_size: cute.Int32,
):
    pass
