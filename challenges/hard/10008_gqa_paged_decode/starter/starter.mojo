from std.memory import UnsafePointer


# q, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len, output, lse are device pointers
@export
def solve(
    q: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    k_cache: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    v_cache: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    kv_indptr: UnsafePointer[Int32, MutAnyOrigin],
    kv_indices: UnsafePointer[Int32, MutAnyOrigin],
    kv_last_page_len: UnsafePointer[Int32, MutAnyOrigin],
    sm_scale: Float32,
    output: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    lse: UnsafePointer[Float32, MutAnyOrigin],
    batch_size: Int32,
    num_qo_heads: Int32,
    head_dim: Int32,
    num_pages: Int32,
    num_kv_heads: Int32,
    len_indptr: Int32,
    num_kv_indices: Int32,
) raises:
    pass
