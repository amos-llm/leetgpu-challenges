import torch
import triton
import triton.language as tl


# hidden_states, residual, weight, output are tensors on the GPU
def solve(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    batch_size: int,
    hidden_size: int,
):
    pass
