from std.memory import UnsafePointer


# q_index_fp8, k_index_cache_fp8, weights, seq_lens, block_table, topk_indices are device pointers
@export
def solve(
    q_index_fp8: UnsafePointer[Scalar[DType.float8_e4m3fn], MutAnyOrigin],
    k_index_cache_fp8: UnsafePointer[Int8, MutAnyOrigin],
    weights: UnsafePointer[Float32, MutAnyOrigin],
    seq_lens: UnsafePointer[Int32, MutAnyOrigin],
    block_table: UnsafePointer[Int32, MutAnyOrigin],
    topk_indices: UnsafePointer[Int32, MutAnyOrigin],
    batch_size: Int32,
    num_pages: Int32,
    max_num_pages: Int32,
) raises:
    pass
