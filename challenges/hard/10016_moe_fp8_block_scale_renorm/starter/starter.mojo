from std.memory import UnsafePointer


# routing_logits, hidden_states, hidden_states_scale, gemm1_weights, gemm1_weights_scale, gemm2_weights, gemm2_weights_scale, output are device pointers
@export
def solve(
    routing_logits: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    hidden_states: UnsafePointer[Scalar[DType.float8_e4m3fn], MutAnyOrigin],
    hidden_states_scale: UnsafePointer[Float32, MutAnyOrigin],
    gemm1_weights: UnsafePointer[Scalar[DType.float8_e4m3fn], MutAnyOrigin],
    gemm1_weights_scale: UnsafePointer[Float32, MutAnyOrigin],
    gemm2_weights: UnsafePointer[Scalar[DType.float8_e4m3fn], MutAnyOrigin],
    gemm2_weights_scale: UnsafePointer[Float32, MutAnyOrigin],
    output: UnsafePointer[Scalar[DType.bfloat16], MutAnyOrigin],
    seq_len: Int32,
    hidden_size: Int32,
    num_hidden_blocks: Int32,
    gemm1_out_size: Int32,
    num_gemm1_out_blocks: Int32,
    intermediate_size: Int32,
    num_intermediate_blocks: Int32,
    top_k: Int32,
) raises:
    pass
