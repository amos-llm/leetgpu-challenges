import jax
import jax.numpy as jnp


# routing_logits, hidden_states, gemm1_weights, output1_scales_scalar, output1_scales_gate_scalar,
# gemm2_weights, output2_scales_scalar, routing_bias are tensors on device
@jax.jit
def solve(
    routing_logits: jax.Array,
    hidden_states: jax.Array,
    gemm1_weights: jax.Array,
    output1_scales_scalar: jax.Array,
    output1_scales_gate_scalar: jax.Array,
    gemm2_weights: jax.Array,
    output2_scales_scalar: jax.Array,
    routing_bias: jax.Array,
    seq_len: int,
) -> jax.Array:
    # return output tensor directly
    pass
