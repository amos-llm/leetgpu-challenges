import cutlass
import cutlass.cute as cute


# state, x, dt, A, B, C, D, dt_bias, state_batch_indices, output, new_state are tensors on the GPU
@cute.jit
def solve(
    state: cute.Tensor,
    x: cute.Tensor,
    dt: cute.Tensor,
    A: cute.Tensor,
    B: cute.Tensor,
    C: cute.Tensor,
    D: cute.Tensor,
    dt_bias: cute.Tensor,
    state_batch_indices: cute.Tensor,
    output: cute.Tensor,
    new_state: cute.Tensor,
    state_cache_size: cute.Int32,
    nheads: cute.Int32,
    batch_size: cute.Int32,
    ngroups: cute.Int32,
):
    pass
