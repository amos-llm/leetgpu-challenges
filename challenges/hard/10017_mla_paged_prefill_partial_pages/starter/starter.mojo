from std.memory import UnsafePointer


# q_nope, q_pe, ckv_cache, kpe_cache, qo_indptr, kv_indptr, kv_indices, kv_last_page_len, output, lse are device pointers
@export
def solve(
    q_nope: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    q_pe: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    ckv_cache: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    kpe_cache: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    qo_indptr: UnsafePointer[Int32, MutAnyOrigin],
    kv_indptr: UnsafePointer[Int32, MutAnyOrigin],
    kv_indices: UnsafePointer[Int32, MutAnyOrigin],
    kv_last_page_len: UnsafePointer[Int32, MutAnyOrigin],
    sm_scale: Float32,
    output: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    lse: UnsafePointer[Float32, MutAnyOrigin],
    total_q: Int32,
    num_pages: Int32,
    len_indptr: Int32,
    num_kv_indices: Int32,
    batch_size: Int32,
    max_seqlen_q: Int32,
    max_seqlen_k: Int32,
) raises:
    pass
