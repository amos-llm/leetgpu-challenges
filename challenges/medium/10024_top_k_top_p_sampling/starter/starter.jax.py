import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


# probs, top_k, top_p, uniform_samples are tensors on device
@jax.jit
def solve(
    probs: jax.Array,
    top_k: jax.Array,
    top_p: jax.Array,
    uniform_samples: jax.Array,
    batch_size: int,
    vocab_size: int,
) -> jax.Array:
    # return output tensor directly
    pass
