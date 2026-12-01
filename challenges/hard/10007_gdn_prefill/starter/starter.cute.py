import cutlass
import cutlass.cute as cute


# q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, output, new_state are tensors on the GPU
@cute.jit
def solve(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    state: cute.Tensor,
    A_log: cute.Tensor,
    a: cute.Tensor,
    dt_bias: cute.Tensor,
    b: cute.Tensor,
    cu_seqlens: cute.Tensor,
    scale: cute.Float32,
    output: cute.Tensor,
    new_state: cute.Tensor,
    total_seq_len: cute.Int32,
    num_q_heads: cute.Int32,
    num_k_heads: cute.Int32,
    num_v_heads: cute.Int32,
    num_seqs: cute.Int32,
    len_cu_seqlens: cute.Int32,
    max_seqlen: cute.Int32,
):
    pass
