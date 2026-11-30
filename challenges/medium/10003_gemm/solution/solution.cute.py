import cutlass
import cutlass.cute as cute

BM = 64
BN = 128
BK = 32
THREADS = 128
STAGES = 3
BLOCK_SWIZZLE_N = 8


@cute.jit
def make_copy_predicate(coords: cute.Tensor, bound: cute.Int32):
    pred = cute.make_rmem_tensor(
        (
            cute.size(coords, mode=[0, 1]),
            cute.size(coords, mode=[1]),
            cute.size(coords, mode=[2]),
        ),
        cute.Boolean,
    )
    for v in cutlass.range_constexpr(pred.shape[0]):
        for m in cutlass.range_constexpr(pred.shape[1]):
            for k in cutlass.range_constexpr(pred.shape[2]):
                pred[v, m, k] = coords[(0, v), m, k, 0][0] < bound
    return pred


@cute.kernel
def gemm_kernel(
    mA: cute.Tensor,
    mB: cute.Tensor,
    mC: cute.Tensor,
):
    tidx, _, _ = cute.arch.thread_idx()
    block_id, _, _ = cute.arch.block_idx()

    M, N = mA.shape[0], mB.shape[0]
    num_m_tiles = cute.ceil_div(M, BM)
    num_n_tiles = cute.ceil_div(N, BN)
    blocks_per_group = num_m_tiles * BLOCK_SWIZZLE_N
    group = block_id // blocks_per_group
    first_n = group * BLOCK_SWIZZLE_N
    group_n = min(num_n_tiles - first_n, BLOCK_SWIZZLE_N)
    block_in_group = block_id % blocks_per_group
    bidx = block_in_group // group_n
    bidy = first_n + block_in_group % group_n

    smem = cutlass.utils.SmemAllocator()
    smem_swizzle = cute.make_swizzle(2, 4, 3)
    sA = smem.allocate_tensor(
        cute.Float16,
        cute.make_layout((BM, BK, STAGES), stride=(BK, 1, BM * BK)),
        byte_alignment=16,
        swizzle=smem_swizzle,
    )
    sB = smem.allocate_tensor(
        cute.Float16,
        cute.make_layout((BN, BK, STAGES), stride=(BK, 1, BN * BK)),
        byte_alignment=16,
        swizzle=smem_swizzle,
    )

    tiled_mma = cute.make_tiled_mma(
        cute.make_mma_atom(
            cute.nvgpu.warp.MmaF16BF16Op(
                cute.Float16,
                cute.Float32,
                (16, 8, 16),
            )
        ),
        cute.make_layout((1, 4, 1)),
    )
    gmem_tiled_copy = cute.make_tiled_copy_tv(
        cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(),
            cute.Float16,
            num_bits_per_copy=128,
        ),
        cute.make_layout((32, 4), stride=(4, 1)),
        cute.make_layout((1, 8)),
    )
    smem_tiled_copy_A = cute.make_tiled_copy_A(
        cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cute.Float16),
        tiled_mma,
    )
    smem_tiled_copy_B = cute.make_tiled_copy_B(
        cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cute.Float16),
        tiled_mma,
    )

    mcA = cute.make_identity_tensor(mA.shape)
    mcB = cute.make_identity_tensor(mB.shape)
    mcC = cute.make_identity_tensor(mC.shape)
    gA = cute.local_tile(mA, (BM, BK), (bidx, None))
    cA = cute.local_tile(mcA, (BM, BK), (bidx, None))
    gB = cute.local_tile(mB, (BN, BK), (bidy, None))
    cB = cute.local_tile(mcB, (BN, BK), (bidy, None))
    gC = cute.local_tile(mC, (BM, BN), (bidx, bidy))
    cC = cute.local_tile(mcC, (BM, BN), (bidx, bidy))

    thr_mma = tiled_mma.get_slice(tidx)
    gmem_thr_copy = gmem_tiled_copy.get_slice(tidx)
    smem_thr_copy_A = smem_tiled_copy_A.get_slice(tidx)
    smem_thr_copy_B = smem_tiled_copy_B.get_slice(tidx)

    tAgA = gmem_thr_copy.partition_S(gA)
    tAcA = gmem_thr_copy.partition_S(cA)
    tAsA = gmem_thr_copy.partition_D(sA)
    tBgB = gmem_thr_copy.partition_S(gB)
    tBcB = gmem_thr_copy.partition_S(cB)
    tBsB = gmem_thr_copy.partition_D(sB)

    tCsA = thr_mma.partition_A(sA)
    tCrA = thr_mma.make_fragment_A(tCsA[None, None, None, 0])
    tCsB = thr_mma.partition_B(sB)
    tCrB = thr_mma.make_fragment_B(tCsB[None, None, None, 0])
    tCgC = thr_mma.partition_C(gC)
    tCcC = thr_mma.partition_C(cC)
    tCrC = thr_mma.make_fragment_C(tCgC)
    tCrC.fill(0)

    tCsA_copy_view = smem_thr_copy_A.partition_S(sA)
    tCrA_copy_view = smem_thr_copy_A.retile(tCrA)
    tCsB_copy_view = smem_thr_copy_B.partition_S(sB)
    tCrB_copy_view = smem_thr_copy_B.retile(tCrB)

    tApA = make_copy_predicate(tAcA, M)
    tBpB = make_copy_predicate(tBcB, N)

    num_k_tiles = cute.size(tAgA, mode=[3])
    for stage in cutlass.range_constexpr(STAGES - 1):
        if stage < num_k_tiles:
            cute.copy(
                gmem_tiled_copy,
                tAgA[None, None, None, stage],
                tAsA[None, None, None, stage],
                pred=tApA,
            )
            cute.copy(
                gmem_tiled_copy,
                tBgB[None, None, None, stage],
                tBsB[None, None, None, stage],
                pred=tBpB,
            )
        cute.arch.cp_async_commit_group()

    smem_pipe_read = 0
    smem_pipe_write = STAGES - 1

    for k_tile in range(num_k_tiles):
        next_k_tile = k_tile + STAGES - 1
        if next_k_tile < num_k_tiles:
            cute.copy(
                gmem_tiled_copy,
                tAgA[None, None, None, next_k_tile],
                tAsA[None, None, None, smem_pipe_write],
                pred=tApA,
            )
            cute.copy(
                gmem_tiled_copy,
                tBgB[None, None, None, next_k_tile],
                tBsB[None, None, None, smem_pipe_write],
                pred=tBpB,
            )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(STAGES - 1)

        cute.arch.sync_threads()

        num_k_blocks = cute.size(tCrA.shape[2])
        for k_block in cutlass.range_constexpr(num_k_blocks):
            cute.copy(
                smem_tiled_copy_A,
                tCsA_copy_view[None, None, k_block, smem_pipe_read],
                tCrA_copy_view[None, None, k_block],
            )
            cute.copy(
                smem_tiled_copy_B,
                tCsB_copy_view[None, None, k_block, smem_pipe_read],
                tCrB_copy_view[None, None, k_block],
            )
            cute.gemm(
                tiled_mma,
                tCrC,
                tCrA[None, None, k_block],
                tCrB[None, None, k_block],
                tCrC,
            )

        cute.arch.sync_threads()

        smem_pipe_read = (smem_pipe_read + 1) % STAGES
        smem_pipe_write = (smem_pipe_write + 1) % STAGES

    cute.arch.cp_async_wait_group(0)

    for i in cutlass.range_constexpr(cute.size(tCcC)):
        m, n = tCcC[i]
        if m < M and n < N:
            tCgC[i] = mC.element_type(tCrC[i])


# A, B, C are tensors on the GPU
@cute.jit
def solve(
    A: cute.Tensor,
    B: cute.Tensor,
    C: cute.Tensor,
    M: cute.Int32,
    K: cute.Int32,
    N: cute.Int32,
):
    gemm_kernel(A, B, C).launch(
        grid=[cute.ceil_div(M, BM) * cute.ceil_div(N, BN), 1, 1],
        block=[THREADS, 1, 1],
    )
