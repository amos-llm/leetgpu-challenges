import torch
import triton
import triton.language as tl


# state, x, dt, A, B, C, D, dt_bias, state_batch_indices, output, new_state are tensors on the GPU
def solve(
    state: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    dt_bias: torch.Tensor,
    state_batch_indices: torch.Tensor,
    output: torch.Tensor,
    new_state: torch.Tensor,
    state_cache_size: int,
    nheads: int,
    batch_size: int,
    ngroups: int,
):
    pass
