from std.memory import UnsafePointer


# hidden_states, residual, weight, output are device pointers
@export
def solve(
    hidden_states: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    residual: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    weight: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    output: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    batch_size: Int32,
    hidden_size: Int32,
) raises:
    pass
