from std.memory import UnsafePointer


# q, k, cos_sin_cache, positions, q_out, k_out are device pointers
@export
def solve(
    q: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    k: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    cos_sin_cache: UnsafePointer[Float32, MutAnyOrigin],
    positions: UnsafePointer[Int64, MutAnyOrigin],
    q_out: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    k_out: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    num_tokens: Int32,
    num_qo_heads: Int32,
    num_kv_heads: Int32,
    max_seq_len: Int32,
) raises:
    pass
