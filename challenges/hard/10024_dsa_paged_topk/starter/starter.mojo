from std.memory import UnsafePointer


# logits, seq_lens, block_table, topk_indices are device pointers
@export
def solve(
    logits: UnsafePointer[Float32, MutAnyOrigin],
    seq_lens: UnsafePointer[Int32, MutAnyOrigin],
    block_table: UnsafePointer[Int32, MutAnyOrigin],
    topk_indices: UnsafePointer[Int32, MutAnyOrigin],
    batch_size: Int32,
    num_pages: Int32,
    max_num_pages: Int32,
) raises:
    pass
