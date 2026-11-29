import cutlass
import cutlass.cute as cute


# q_index_fp8, k_index_cache_fp8, weights, seq_lens, block_table, topk_indices are tensors on the
# GPU
@cute.jit
def solve(
    q_index_fp8: cute.Tensor,
    k_index_cache_fp8: cute.Tensor,
    weights: cute.Tensor,
    seq_lens: cute.Tensor,
    block_table: cute.Tensor,
    topk_indices: cute.Tensor,
    batch_size: cute.Int32,
    num_pages: cute.Int32,
    max_num_pages: cute.Int32,
):
    pass
