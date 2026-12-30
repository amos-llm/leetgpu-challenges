import cutlass
import cutlass.cute as cute


# logits, seq_lens, block_table, topk_indices are tensors on the GPU
@cute.jit
def solve(
    logits: cute.Tensor,
    seq_lens: cute.Tensor,
    block_table: cute.Tensor,
    topk_indices: cute.Tensor,
    batch_size: cute.Int32,
    num_pages: cute.Int32,
    max_num_pages: cute.Int32,
):
    pass
