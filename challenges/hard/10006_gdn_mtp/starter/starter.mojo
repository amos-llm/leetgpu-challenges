from std.memory import UnsafePointer


# q, k, v, initial_state, initial_state_indices, A_log, a, dt_bias, b, output, final_state are device pointers
@export
def solve(
    q: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    k: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    v: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    initial_state: UnsafePointer[Float32, MutAnyOrigin],
    initial_state_indices: UnsafePointer[Int32, MutAnyOrigin],
    A_log: UnsafePointer[Float32, MutAnyOrigin],
    a: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    dt_bias: UnsafePointer[Float32, MutAnyOrigin],
    b: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    scale: Float32,
    output: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    final_state: UnsafePointer[Float32, MutAnyOrigin],
    batch_size: Int32,
    seq_len: Int32,
    num_q_heads: Int32,
    num_k_heads: Int32,
    num_v_heads: Int32,
    pool_size: Int32,
) raises:
    pass
