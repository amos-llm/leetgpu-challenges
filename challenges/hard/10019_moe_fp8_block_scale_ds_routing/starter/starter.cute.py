import cutlass
import cutlass.cute as cute


# routing_logits, routing_bias, hidden_states, hidden_states_scale, gemm1_weights,
# gemm1_weights_scale, gemm2_weights, gemm2_weights_scale, output are tensors on the GPU
@cute.jit
def solve(
    routing_logits: cute.Tensor,
    routing_bias: cute.Tensor,
    hidden_states: cute.Tensor,
    hidden_states_scale: cute.Tensor,
    gemm1_weights: cute.Tensor,
    gemm1_weights_scale: cute.Tensor,
    gemm2_weights: cute.Tensor,
    gemm2_weights_scale: cute.Tensor,
    local_expert_offset: cute.Int32,
    routed_scaling_factor: cute.Float32,
    output: cute.Tensor,
    seq_len: cute.Int32,
    num_experts: cute.Int32,
    num_local_experts: cute.Int32,
    num_groups: cute.Int32,
    groups_per_token: cute.Int32,
):
    pass
