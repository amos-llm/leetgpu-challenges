import cutlass
import cutlass.cute as cute


class FP8PagedMQALogits:
    def __init__(
        self,
        m_block_size: int = 64,
        n_block_size: int = 64,
    ):
        self.m_block_size = m_block_size
        self.n_block_size = n_block_size

    @cute.jit
    def __call__(
        self,
        mQIndex: cute.Tensor,  # [num_index_heads, index_head_dim, batch_size], fp8_e4m3fn
        mKIndexCache: cute.Tensor,  # [page_size, index_head_dim, num_pages], fp8_e4m3fn
        mKIndexScales: cute.Tensor,  # [page_size, num_pages], fp32
        mWeights: cute.Tensor,  # [batch_size, num_index_heads], fp32
        mSeqLens: cute.Tensor,  # [batch_size], int32
        mBlockTable: cute.Tensor,  # [batch_size, max_num_pages], int32
        mLogits: cute.Tensor,  # [batch_size, max_seq_len], fp32
    ):
        dtype = mQIndex.element_type
        index_head_dim = mQIndex.shape[1]
        batch_size = mBlockTable.shape[0]
        max_num_pages = mBlockTable.shape[1]

        smem_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            cute.nvgpu.warpgroup.SmemLayoutAtomKind.K_SW128, dtype
        )
        sQ_layout = cute.tile_to_shape(
            smem_atom,
            (self.n_block_size, index_head_dim),
            order=(0, 1),
        )
        sK_layout = cute.tile_to_shape(
            smem_atom,
            (self.m_block_size, index_head_dim),
            order=(0, 1),
        )

        tma_atom_Q, tma_tensor_Q = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
            mQIndex,
            sQ_layout,
            (self.n_block_size, index_head_dim),
        )
        tma_atom_K, tma_tensor_K = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
            mKIndexCache,
            sK_layout,
            (self.m_block_size, index_head_dim),
        )

        tiled_mma = cute.make_tiled_mma(
            cute.nvgpu.warpgroup.MmaF8Op(
                dtype,
                dtype,
                cute.Float32,
                (64, self.n_block_size, 32),
                cute.nvgpu.warpgroup.OperandSource.SMEM,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.K,
            ),
            (1, 1, 1),
        )

        self.kernel(
            tma_atom_Q,
            tma_tensor_Q,
            tma_atom_K,
            tma_tensor_K,
            mKIndexScales,
            mWeights,
            mSeqLens,
            mBlockTable,
            mLogits,
            sQ_layout,
            sK_layout,
            tiled_mma,
        ).launch(
            grid=[max_num_pages, batch_size, 1],
            block=[cute.arch.THREADS_PER_WARPGROUP, 1, 1],
        )

    @staticmethod
    @cute.jit
    def make_acc_tensor_mn_view(acc: cute.Tensor) -> cute.Tensor:
        # ((2, 2, V), MMA_M, MMA_N) -> ((2, MMA_M), ((2, V), MMA_N))
        acc_layout = acc.layout
        return cute.make_tensor(
            acc.iterator,
            cute.make_layout(
                (
                    cute.make_layout((acc_layout[0][1], acc_layout[1])),
                    cute.make_layout(
                        (cute.make_layout((acc_layout[0][0], acc_layout[0][2])), acc_layout[2])
                    ),
                )
            ),
        )

    @staticmethod
    @cute.jit
    def threadquad_reduce_sum(val: cute.Float32) -> cute.Float32:
        val += cute.arch.shuffle_sync_bfly(val, offset=2)
        val += cute.arch.shuffle_sync_bfly(val, offset=1)
        return val

    @cute.kernel
    def kernel(
        self,
        tma_atom_Q: cute.CopyAtom,
        tma_tensor_Q: cute.Tensor,
        tma_atom_K: cute.CopyAtom,
        tma_tensor_K: cute.Tensor,
        mKIndexScales: cute.Tensor,  # [page_size, num_pages], fp32
        mWeights: cute.Tensor,  # [batch_size, num_index_heads], fp32
        mSeqLens: cute.Tensor,  # [batch_size], int32
        mBlockTable: cute.Tensor,  # [batch_size, max_num_pages], int32
        mLogits: cute.Tensor,  # [batch_size, max_seq_len], fp32
        sQ_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        lane_idx = cute.arch.lane_idx()
        m_block, batch_idx, _ = cute.arch.block_idx()
        warp_idx = cute.arch.warp_idx()

        seq_len = mSeqLens[batch_idx]
        m_block_start = m_block * self.m_block_size

        if m_block_start >= seq_len:
            if tidx < self.m_block_size:
                mLogits[batch_idx, m_block_start + tidx] = -cute.Float32.inf
        else:
            dtype = tma_atom_Q.value_type
            page_id = mBlockTable[batch_idx, m_block]

            smem = cutlass.utils.SmemAllocator()
            mbar = smem.allocate_array(cute.Int64, 1)
            sQ = smem.allocate_tensor(
                dtype,
                sQ_layout.outer,
                byte_alignment=1024,
                swizzle=sQ_layout.inner,
            )
            sK = smem.allocate_tensor(
                dtype,
                sK_layout.outer,
                byte_alignment=1024,
                swizzle=sK_layout.inner,
            )

            if warp_idx == 0:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(mbar, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()

            if warp_idx == 0:
                tQsQ, tQgQ = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_Q,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sQ, 0, 2),
                    cute.group_modes(tma_tensor_Q, 0, 2),
                )
                tKsK, tKgK = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_K,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sK, 0, 2),
                    cute.group_modes(tma_tensor_K, 0, 2),
                )
                tma_copy_bytes = cute.size_in_bytes(dtype, sQ_layout) + cute.size_in_bytes(
                    dtype, sK_layout
                )
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar, tma_copy_bytes)
                cute.copy(
                    tma_atom_Q,
                    tQgQ[None, batch_idx],
                    tQsQ,
                    tma_bar_ptr=mbar,
                )
                cute.copy(
                    tma_atom_K,
                    tKgK[None, page_id],
                    tKsK,
                    tma_bar_ptr=mbar,
                )

            cute.arch.mbarrier_wait(mbar, 0)

            thr_mma = tiled_mma.get_slice(tidx)

            tSsK = thr_mma.partition_A(sK)
            tSrK = thr_mma.make_fragment_A(tSsK)
            tSsQ = thr_mma.partition_B(sQ)
            tSrQ = thr_mma.make_fragment_B(tSsQ)
            shape_S = (self.m_block_size, self.n_block_size)
            acc_S = cute.make_rmem_tensor(
                thr_mma.partition_shape_C(shape_S),
                cute.Float32,
            )
            acc_S_mn = self.make_acc_tensor_mn_view(acc_S)
            cS = cute.make_identity_tensor(shape_S)
            tScS = thr_mma.partition_C(cS)
            tScS_mn = self.make_acc_tensor_mn_view(tScS)

            tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
            cute.nvgpu.warpgroup.fence()
            for k_block in cutlass.range_constexpr(cute.size(tSrK, mode=[2])):
                cute.gemm(
                    tiled_mma,
                    acc_S,
                    tSrK[None, None, k_block],
                    tSrQ[None, None, k_block],
                    acc_S,
                )
                tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
            cute.nvgpu.warpgroup.commit_group()
            cute.nvgpu.warpgroup.wait_group(0)

            for r in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[0])):
                for c in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[1])):
                    acc_S_mn[r, c] = cute.arch.fmax(acc_S_mn[r, c], 0.0)
                    acc_S_mn[r, c] *= mWeights[batch_idx, tScS_mn[0, c][1]]
                s = acc_S_mn[r, None].load()
                row_sum = s.reduce(cute.ReductionOp.ADD, 0.0, 0)
                row_sum = self.threadquad_reduce_sum(row_sum)

                if lane_idx % 4 == 0:
                    row_idx = tScS_mn[r, 0][0]
                    token_idx = m_block_start + row_idx
                    if token_idx < seq_len:
                        row_sum *= mKIndexScales[row_idx, page_id]
                        mLogits[batch_idx, token_idx] = row_sum
                    else:
                        mLogits[batch_idx, token_idx] = -cute.Float32.inf


# q_index_fp8, k_index_cache_fp8, weights, seq_lens, block_table, logits are tensors on the GPU
@cute.jit
def solve(
    q_index_fp8: cute.Tensor,  # [batch_size, num_index_heads, index_head_dim], fp8_e4m3fn
    k_index_cache_fp8: cute.Tensor,  # [num_pages, page_size, kv_cache_num_heads, head_dim_with_scale], int8
    weights: cute.Tensor,  # [batch_size, num_index_heads], fp32
    seq_lens: cute.Tensor,  # [batch_size], int32
    block_table: cute.Tensor,  # [batch_size, max_num_pages], int32
    logits: cute.Tensor,  # [batch_size, max_seq_len], fp32
    batch_size: cute.Int32,
    num_pages: cute.Int32,
    max_num_pages: cute.Int32,
):
    num_index_heads = q_index_fp8.shape[1]
    index_head_dim = q_index_fp8.shape[2]
    page_size = k_index_cache_fp8.shape[1]
    head_dim_with_scale = k_index_cache_fp8.shape[3]
    q_index_fp8 = cute.make_tensor(
        q_index_fp8.iterator,
        cute.make_layout(
            (num_index_heads, index_head_dim, batch_size),
            stride=(index_head_dim, 1, num_index_heads * index_head_dim),
        ),
    )
    k_index_fp8 = cute.make_tensor(
        cute.recast_ptr(k_index_cache_fp8.iterator, dtype=cute.Float8E4M3FN),
        cute.make_layout(
            (page_size, index_head_dim, num_pages),
            stride=(index_head_dim, 1, page_size * head_dim_with_scale),
        ),
    )
    k_index_scales = cute.make_tensor(
        cute.recast_ptr(
            k_index_cache_fp8.iterator + page_size * index_head_dim,
            dtype=cute.Float32,
        ),
        cute.make_layout(
            (page_size, num_pages),
            stride=(1, page_size * head_dim_with_scale // 4),
        ),
    )

    op = FP8PagedMQALogits()
    op(
        q_index_fp8,
        k_index_fp8,
        k_index_scales,
        weights,
        seq_lens,
        block_table,
        logits,
    )
