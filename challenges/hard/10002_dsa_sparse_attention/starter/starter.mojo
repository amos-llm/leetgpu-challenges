from std.memory import UnsafePointer


# q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, output, lse are device pointers
@export
def solve(
    q_nope: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    q_pe: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    ckv_cache: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    kpe_cache: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    sparse_indices: UnsafePointer[Int32, MutAnyOrigin],
    sm_scale: Float32,
    output: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    lse: UnsafePointer[Float32, MutAnyOrigin],
    num_tokens: Int32,
    num_pages: Int32,
    page_size: Int32,
) raises:
    pass
