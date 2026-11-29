import jax
import jax.numpy as jnp


# hidden_states, weight are tensors on device
@jax.jit
def solve(
    hidden_states: jax.Array,
    weight: jax.Array,
    batch_size: int,
    hidden_size: int,
) -> jax.Array:
    # return output tensor directly
    pass
