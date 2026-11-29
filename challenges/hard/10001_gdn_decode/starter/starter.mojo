from std.memory import UnsafePointer


# q, k, v, state, A_log, a, dt_bias, b, output, new_state are device pointers
@export
def solve(
    q: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    k: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    v: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    state: UnsafePointer[Float32, MutAnyOrigin],
    A_log: UnsafePointer[Float32, MutAnyOrigin],
    a: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    dt_bias: UnsafePointer[Float32, MutAnyOrigin],
    b: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    scale: Float32,
    output: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    new_state: UnsafePointer[Float32, MutAnyOrigin],
    batch_size: Int32,
    num_q_heads: Int32,
    num_k_heads: Int32,
    num_v_heads: Int32,
) raises:
    pass
