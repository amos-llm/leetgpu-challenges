import cutlass
import cutlass.cute as cute


# probs, top_k, top_p, uniform_samples, samples are tensors on the GPU
@cute.jit
def solve(
    probs: cute.Tensor,
    top_k: cute.Tensor,
    top_p: cute.Tensor,
    uniform_samples: cute.Tensor,
    samples: cute.Tensor,
    batch_size: cute.Int32,
    vocab_size: cute.Int32,
):
    pass
