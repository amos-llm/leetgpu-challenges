from std.memory import UnsafePointer


# state, x, dt, A, B, C, D, dt_bias, state_batch_indices, output, new_state are device pointers
@export
def solve(
    state: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    x: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    dt: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    A: UnsafePointer[Float32, MutAnyOrigin],
    B: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    C: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    D: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    dt_bias: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    state_batch_indices: UnsafePointer[Int32, MutAnyOrigin],
    output: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    new_state: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    state_cache_size: Int32,
    nheads: Int32,
    batch_size: Int32,
    ngroups: Int32,
) raises:
    pass
