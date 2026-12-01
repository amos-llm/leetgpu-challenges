from std.memory import UnsafePointer


# q, k, v, qo_indptr, kv_indptr, output, lse are device pointers
@export
def solve(
    q: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    k: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    v: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    qo_indptr: UnsafePointer[Int32, MutAnyOrigin],
    kv_indptr: UnsafePointer[Int32, MutAnyOrigin],
    sm_scale: Float32,
    output: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    lse: UnsafePointer[Float32, MutAnyOrigin],
    total_q: Int32,
    num_qo_heads: Int32,
    head_dim: Int32,
    total_kv: Int32,
    num_kv_heads: Int32,
    len_indptr: Int32,
    max_seqlen_q: Int32,
    max_seqlen_k: Int32,
) raises:
    pass
