import cutlass
import cutlass.cute as cute


# routing_logits, hidden_states, gemm1_weights, output1_scales_scalar, output1_scales_gate_scalar,
# gemm2_weights, output2_scales_scalar, routing_bias, output are tensors on the GPU
@cute.jit
def solve(
    routing_logits: cute.Tensor,
    hidden_states: cute.Tensor,
    gemm1_weights: cute.Tensor,
    output1_scales_scalar: cute.Tensor,
    output1_scales_gate_scalar: cute.Tensor,
    gemm2_weights: cute.Tensor,
    output2_scales_scalar: cute.Tensor,
    routing_bias: cute.Tensor,
    output: cute.Tensor,
    seq_len: cute.Int32,
):
    pass
