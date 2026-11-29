from std.memory import UnsafePointer


# routing_logits, routing_bias, hidden_states, hidden_states_scale, gemm1_weights, gemm1_weights_scale, gemm2_weights, gemm2_weights_scale, output are device pointers
@export
def solve(
    routing_logits: UnsafePointer[Float32, MutAnyOrigin],
    routing_bias: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    hidden_states: UnsafePointer[Scalar[DType.float8_e4m3fn], MutAnyOrigin],
    hidden_states_scale: UnsafePointer[Float32, MutAnyOrigin],
    gemm1_weights: UnsafePointer[Scalar[DType.float8_e4m3fn], MutAnyOrigin],
    gemm1_weights_scale: UnsafePointer[Float32, MutAnyOrigin],
    gemm2_weights: UnsafePointer[Scalar[DType.float8_e4m3fn], MutAnyOrigin],
    gemm2_weights_scale: UnsafePointer[Float32, MutAnyOrigin],
    local_expert_offset: Int32,
    routed_scaling_factor: Float32,
    output: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    seq_len: Int32,
    num_experts: Int32,
    num_local_experts: Int32,
    num_groups: Int32,
    groups_per_token: Int32,
) raises:
    pass
