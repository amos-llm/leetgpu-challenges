import jax
import jax.numpy as jnp


# routing_logits, hidden_states, hidden_states_scale, gemm1_weights, gemm1_weights_scale,
# gemm2_weights, gemm2_weights_scale are tensors on device
@jax.jit
def solve(
    routing_logits: jax.Array,
    hidden_states: jax.Array,
    hidden_states_scale: jax.Array,
    gemm1_weights: jax.Array,
    gemm1_weights_scale: jax.Array,
    gemm2_weights: jax.Array,
    gemm2_weights_scale: jax.Array,
    seq_len: int,
    hidden_size: int,
    num_hidden_blocks: int,
    gemm1_out_size: int,
    num_gemm1_out_blocks: int,
    intermediate_size: int,
    num_intermediate_blocks: int,
    top_k: int,
) -> jax.Array:
    # return output tensor directly
    pass
