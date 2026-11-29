import cutlass
import cutlass.cute as cute


# hidden_states, residual, weight, output are tensors on the GPU
@cute.jit
def solve(
    hidden_states: cute.Tensor,
    residual: cute.Tensor,
    weight: cute.Tensor,
    output: cute.Tensor,
    batch_size: cute.Int32,
    hidden_size: cute.Int32,
):
    pass
