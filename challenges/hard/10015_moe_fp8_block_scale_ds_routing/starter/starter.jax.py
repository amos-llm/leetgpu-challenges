import jax
import jax.numpy as jnp


# routing_logits, routing_bias, hidden_states, hidden_states_scale, gemm1_weights,
# gemm1_weights_scale, gemm2_weights, gemm2_weights_scale are tensors on device
@jax.jit
def solve(
    routing_logits: jax.Array,
    routing_bias: jax.Array,
    hidden_states: jax.Array,
    hidden_states_scale: jax.Array,
    gemm1_weights: jax.Array,
    gemm1_weights_scale: jax.Array,
    gemm2_weights: jax.Array,
    gemm2_weights_scale: jax.Array,
    local_expert_offset: int,
    routed_scaling_factor: float,
    seq_len: int,
    num_experts: int,
    num_local_experts: int,
    num_groups: int,
    groups_per_token: int,
) -> jax.Array:
    # return output tensor directly
    pass
