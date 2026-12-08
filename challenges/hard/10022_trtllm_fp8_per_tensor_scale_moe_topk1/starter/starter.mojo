from std.memory import UnsafePointer


# routing_logits, hidden_states, gemm1_weights, output1_scales_scalar, output1_scales_gate_scalar, gemm2_weights, output2_scales_scalar, routing_bias, output are device pointers
@export
def solve(
    routing_logits: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    hidden_states: UnsafePointer[Scalar[DType.float8_e4m3fn], MutAnyOrigin],
    gemm1_weights: UnsafePointer[Scalar[DType.float8_e4m3fn], MutAnyOrigin],
    output1_scales_scalar: UnsafePointer[Float32, MutAnyOrigin],
    output1_scales_gate_scalar: UnsafePointer[Float32, MutAnyOrigin],
    gemm2_weights: UnsafePointer[Scalar[DType.float8_e4m3fn], MutAnyOrigin],
    output2_scales_scalar: UnsafePointer[Float32, MutAnyOrigin],
    routing_bias: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    output: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    seq_len: Int32,
) raises:
    pass
