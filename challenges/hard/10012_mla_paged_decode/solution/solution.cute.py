import cutlass
import cutlass.cute as cute
from cutlass.base_dsl import BaseDSL
from cutlass.cute.arch import Arch

LOG2_E = 1.4426950408889634


class MLAPagedDecodeSm80:
    def __init__(
        self,
        m_block_size: int = 16,
        n_block_size: int = 32,
        num_threads: int = 128,
        num_stages: int = 2,
    ):
        self.m_block_size = m_block_size
        self.n_block_size = n_block_size
        self.num_threads = num_threads
        self.num_warps = num_threads // 32
        self.num_stages = num_stages

    @staticmethod
    @cute.jit
    def make_acc_tensor_mn_view(acc: cute.Tensor) -> cute.Tensor:
        # ((2, 2), MMA_M, MMA_N) -> ((2, MMA_M), (2, MMA_N))
        acc_layout = acc.layout
        return cute.make_tensor(
            acc.iterator,
            cute.make_layout(
                (
                    cute.make_layout((acc_layout[0][1], acc_layout[1])),
                    cute.make_layout((acc_layout[0][0], acc_layout[2])),
                )
            ),
        )

    @staticmethod
    @cute.jit
    def threadquad_reduce_max(val: cute.Float32) -> cute.Float32:
        val = cute.arch.fmax(val, cute.arch.shuffle_sync_bfly(val, offset=2))
        val = cute.arch.fmax(val, cute.arch.shuffle_sync_bfly(val, offset=1))
        return val

    @staticmethod
    @cute.jit
    def threadquad_reduce_sum(val: cute.Float32) -> cute.Float32:
        val += cute.arch.shuffle_sync_bfly(val, offset=2)
        val += cute.arch.shuffle_sync_bfly(val, offset=1)
        return val

    @cute.jit
    def __call__(
        self,
        mQNope: cute.Tensor,  # [batch_size, num_qo_heads, head_dim_ckv], bf16
        mQPE: cute.Tensor,  # [batch_size, num_qo_heads, head_dim_kpe], bf16
        mCKVCache: cute.Tensor,  # [num_pages, page_size, head_dim_ckv], bf16
        mKPECache: cute.Tensor,  # [num_pages, page_size, head_dim_kpe], bf16
        mKVIndptr: cute.Tensor,  # [len_indptr], int32
        mKVIndices: cute.Tensor,  # [num_kv_indices], int32
        mKVLastPageLen: cute.Tensor,  # [batch_size], int32
        sm_scale: cute.Float32,
        mOutput: cute.Tensor,  # [batch_size, num_qo_heads, head_dim_ckv], bf16
        mLSE: cute.Tensor,  # [batch_size, num_qo_heads], fp32
    ):
        dtype = mQNope.element_type
        batch_size = mQNope.shape[0]
        head_dim_ckv = mQNope.shape[2]
        head_dim_kpe = mQPE.shape[2]
        sm_scale_log2 = sm_scale * LOG2_E

        smem_atom = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3),
            0,
            cute.make_layout((8, 64), stride=(64, 1)),
        )
        smem_atom_p = cute.make_composed_layout(
            cute.make_swizzle(2, 4, 3),
            0,
            cute.make_layout((8, 32), stride=(32, 1)),
        )
        sQ_nope_layout = cute.tile_to_shape(
            smem_atom, (self.m_block_size, head_dim_ckv), order=(0, 1)
        )
        sQ_pe_layout = cute.tile_to_shape(
            smem_atom, (self.m_block_size, head_dim_kpe), order=(0, 1)
        )
        sCKV_layout = cute.tile_to_shape(
            smem_atom,
            (self.n_block_size, head_dim_ckv, self.num_stages),
            order=(0, 1, 2),
        )
        sKPE_layout = cute.tile_to_shape(
            smem_atom,
            (self.n_block_size, head_dim_kpe, self.num_stages),
            order=(0, 1, 2),
        )
        sP_layout = cute.tile_to_shape(
            smem_atom_p, (self.m_block_size, self.n_block_size), order=(0, 1)
        )
        sRed_layout = cute.make_layout(
            (self.m_block_size, self.num_warps), stride=(self.num_warps, 1)
        )

        tiled_g2s_QCKV = cute.make_tiled_copy_tv(
            cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(),
                dtype,
                num_bits_per_copy=128,
            ),
            cute.make_layout((2, 64), stride=(64, 1)),
            cute.make_layout((1, 8)),
        )
        tiled_g2s_QKPE = cute.make_tiled_copy_tv(
            cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(),
                dtype,
                num_bits_per_copy=128,
            ),
            cute.make_layout((16, 8), stride=(8, 1)),
            cute.make_layout((1, 8)),
        )

        tiled_mma = cute.make_tiled_mma(
            cute.make_mma_atom(
                cute.nvgpu.warp.MmaF16BF16Op(
                    dtype,
                    cute.Float32,
                    (16, 8, 16),
                )
            ),
            (1, self.num_warps, 1),
            permutation_mnk=(16, 32, 16),
        )

        tiled_s2r_QP = cute.make_tiled_copy_A(
            cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4),
                dtype,
            ),
            tiled_mma,
        )
        tiled_s2r_K = cute.make_tiled_copy_B(
            cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 2),
                dtype,
            ),
            tiled_mma,
        )
        tiled_s2r_CKVt = cute.make_tiled_copy_B(
            cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 2),
                dtype,
            ),
            tiled_mma,
        )
        tiled_r2s_PO = cute.make_tiled_copy_C(
            cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                dtype,
            ),
            tiled_mma,
        )
        tiled_s2g_O = cute.make_tiled_copy_tv(
            cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                dtype,
                num_bits_per_copy=128,
            ),
            cute.make_layout((2, 64), stride=(64, 1)),
            cute.make_layout((1, 8)),
        )

        self.kernel(
            mQNope,
            mQPE,
            mCKVCache,
            mKPECache,
            mKVIndptr,
            mKVIndices,
            mKVLastPageLen,
            sm_scale_log2,
            mOutput,
            mLSE,
            sQ_nope_layout,
            sQ_pe_layout,
            sCKV_layout,
            sKPE_layout,
            sP_layout,
            sRed_layout,
            tiled_g2s_QCKV,
            tiled_g2s_QKPE,
            tiled_mma,
            tiled_s2r_QP,
            tiled_s2r_K,
            tiled_s2r_CKVt,
            tiled_r2s_PO,
            tiled_s2g_O,
        ).launch(
            grid=[
                batch_size,
                1,
                1,
            ],
            block=[self.num_threads, 1, 1],
        )

    @cute.kernel
    def kernel(
        self,
        mQNope: cute.Tensor,  # [batch_size, num_qo_heads, head_dim_ckv], bf16
        mQPE: cute.Tensor,  # [batch_size, num_qo_heads, head_dim_kpe], bf16
        mCKVCache: cute.Tensor,  # [num_pages, page_size, head_dim_ckv], bf16
        mKPECache: cute.Tensor,  # [num_pages, page_size, head_dim_kpe], bf16
        mKVIndptr: cute.Tensor,  # [len_indptr], int32
        mKVIndices: cute.Tensor,  # [num_kv_indices], int32
        mKVLastPageLen: cute.Tensor,  # [batch_size], int32
        sm_scale_log2: cute.Float32,
        mOutput: cute.Tensor,  # [batch_size, num_qo_heads, head_dim_ckv], bf16
        mLSE: cute.Tensor,  # [batch_size, num_qo_heads], fp32
        sQ_nope_layout: cute.ComposedLayout,
        sQ_pe_layout: cute.ComposedLayout,
        sCKV_layout: cute.ComposedLayout,
        sKPE_layout: cute.ComposedLayout,
        sP_layout: cute.ComposedLayout,
        sRed_layout: cute.Layout,
        tiled_g2s_QCKV: cute.TiledCopy,
        tiled_g2s_QKPE: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
        tiled_s2r_QP: cute.TiledCopy,
        tiled_s2r_K: cute.TiledCopy,
        tiled_s2r_CKVt: cute.TiledCopy,
        tiled_r2s_PO: cute.TiledCopy,
        tiled_s2g_O: cute.TiledCopy,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.warp_idx()
        lane_idx = cute.arch.lane_idx()
        batch_idx, _, _ = cute.arch.block_idx()

        kv_start = mKVIndptr[batch_idx]
        kv_end = mKVIndptr[batch_idx + 1]
        num_kv_pages = kv_end - kv_start
        page_size = mCKVCache.shape[1]
        seqlen_kv = (num_kv_pages - 1) * page_size + mKVLastPageLen[batch_idx]
        tiles_per_page = page_size // self.n_block_size
        num_n_blocks = cute.ceil_div(seqlen_kv, self.n_block_size)

        dtype = mQNope.element_type
        num_qo_heads = mQNope.shape[1]
        head_dim_ckv = mQNope.shape[2]
        head_dim_kpe = mQPE.shape[2]

        smem = cutlass.utils.SmemAllocator()
        sQ_nope = smem.allocate_tensor(
            dtype,
            sQ_nope_layout.outer,
            byte_alignment=1024,
            swizzle=sQ_nope_layout.inner,
        )
        sQ_pe = smem.allocate_tensor(
            dtype,
            sQ_pe_layout.outer,
            byte_alignment=1024,
            swizzle=sQ_pe_layout.inner,
        )
        sCKV = smem.allocate_tensor(
            dtype,
            sCKV_layout.outer,
            byte_alignment=1024,
            swizzle=sCKV_layout.inner,
        )
        sKPE = smem.allocate_tensor(
            dtype,
            sKPE_layout.outer,
            byte_alignment=1024,
            swizzle=sKPE_layout.inner,
        )
        sP = smem.allocate_tensor(
            dtype,
            sP_layout.outer,
            byte_alignment=1024,
            swizzle=sP_layout.inner,
        )
        sRed = smem.allocate_tensor(cute.Float32, sRed_layout, byte_alignment=16)
        sO = sQ_nope
        sCKVt = cute.make_tensor(
            sCKV.iterator,
            cute.select(sCKV.layout, mode=[1, 0, 2]),
        )

        mQNope = cute.domain_offset((batch_idx, 0, 0), mQNope)
        mQPE = cute.domain_offset((batch_idx, 0, 0), mQPE)
        mOutput = cute.domain_offset((batch_idx, 0, 0), mOutput)

        gQ_nope = cute.make_tensor(
            mQNope.iterator.align(16),
            cute.make_layout(
                (num_qo_heads, head_dim_ckv),
                stride=(
                    mQNope.stride[1],
                    mQNope.stride[2],
                ),
            ),
        )
        gQ_pe = cute.make_tensor(
            mQPE.iterator.align(16),
            cute.make_layout(
                (num_qo_heads, head_dim_kpe),
                stride=(mQPE.stride[1], mQPE.stride[2]),
            ),
        )
        gO = cute.make_tensor(
            mOutput.iterator.align(16),
            cute.make_layout(
                (num_qo_heads, head_dim_ckv),
                stride=(mOutput.stride[1], mOutput.stride[2]),
            ),
        )
        shape_S = (self.m_block_size, self.n_block_size)
        cS = cute.make_identity_tensor(shape_S)

        thr_g2s_QCKV = tiled_g2s_QCKV.get_slice(tidx)
        thr_g2s_QKPE = tiled_g2s_QKPE.get_slice(tidx)
        thr_mma = tiled_mma.get_slice(tidx)
        thr_s2r_QP = tiled_s2r_QP.get_slice(tidx)
        thr_s2r_K = tiled_s2r_K.get_slice(tidx)
        thr_s2r_CKVt = tiled_s2r_CKVt.get_slice(tidx)
        thr_r2s_PO = tiled_r2s_PO.get_slice(tidx)
        thr_s2g_O = tiled_s2g_O.get_slice(tidx)

        tQgQ_nope = thr_g2s_QCKV.partition_S(gQ_nope)
        tQsQ_nope = thr_g2s_QCKV.partition_D(sQ_nope)
        tCKVsCKV = thr_g2s_QCKV.partition_D(sCKV)
        tQgQ_pe = thr_g2s_QKPE.partition_S(gQ_pe)
        tQsQ_pe = thr_g2s_QKPE.partition_D(sQ_pe)
        tKPEsKPE = thr_g2s_QKPE.partition_D(sKPE)

        tSsQ_nope = thr_mma.partition_A(sQ_nope)
        tSrQ_nope = thr_mma.make_fragment_A(tSsQ_nope)
        tSsCKV = thr_mma.partition_B(sCKV)
        tSrCKV = thr_mma.make_fragment_B(tSsCKV[None, None, None, 0])
        tSsQ_pe = thr_mma.partition_A(sQ_pe)
        tSrQ_pe = thr_mma.make_fragment_A(tSsQ_pe)
        tSsKPE = thr_mma.partition_B(sKPE)
        tSrKPE = thr_mma.make_fragment_B(tSsKPE[None, None, None, 0])
        acc_S = cute.make_rmem_tensor(thr_mma.partition_shape_C(shape_S), cute.Float32)
        acc_S_mn = self.make_acc_tensor_mn_view(acc_S)
        tScS = thr_mma.partition_C(cS)
        tScS_mn = self.make_acc_tensor_mn_view(tScS)

        tOsP = thr_mma.partition_A(sP)
        tOrP = thr_mma.make_fragment_A(tOsP)
        tOsCKVt = thr_mma.partition_B(sCKVt)
        tOrCKVt = thr_mma.make_fragment_B(tOsCKVt[None, None, None, 0])
        acc_O = thr_mma.make_fragment_C(thr_mma.partition_C(gO))
        acc_O.fill(0.0)
        acc_O_mn = self.make_acc_tensor_mn_view(acc_O)

        tSsQ_nope_copy_view = thr_s2r_QP.partition_S(sQ_nope)
        tSrQ_nope_copy_view = thr_s2r_QP.retile(tSrQ_nope)
        tSsCKV_copy_view = thr_s2r_K.partition_S(sCKV)
        tSrCKV_copy_view = thr_s2r_K.retile(tSrCKV)
        tSsQ_pe_copy_view = thr_s2r_QP.partition_S(sQ_pe)
        tSrQ_pe_copy_view = thr_s2r_QP.retile(tSrQ_pe)
        tSsKPE_copy_view = thr_s2r_K.partition_S(sKPE)
        tSrKPE_copy_view = thr_s2r_K.retile(tSrKPE)
        rP = cute.make_fragment_like(acc_S, dtype)
        tSrP_copy_view = thr_r2s_PO.retile(rP)
        tSsP_copy_view = thr_r2s_PO.partition_D(sP)

        tOsP_copy_view = thr_s2r_QP.partition_S(sP)
        tOrP_copy_view = thr_s2r_QP.retile(tOrP)
        tOsCKVt_copy_view = thr_s2r_CKVt.partition_S(sCKVt)
        tOrCKVt_copy_view = thr_s2r_CKVt.retile(tOrCKVt)
        rO = cute.make_fragment_like(acc_O, dtype)
        tOrO_copy_view = thr_r2s_PO.retile(rO)
        tOsO_copy_view = thr_r2s_PO.partition_D(sO)

        tOsO = thr_s2g_O.partition_S(sO)
        tOgO = thr_s2g_O.partition_D(gO)

        row_max = cute.make_rmem_tensor((cute.size(acc_S_mn, mode=[0]),), cute.Float32)
        row_max.fill(-cute.Float32.inf)
        row_sum = cute.make_rmem_tensor_like(row_max)
        row_sum.fill(0.0)

        cute.copy(tiled_g2s_QCKV, tQgQ_nope, tQsQ_nope)
        cute.copy(tiled_g2s_QKPE, tQgQ_pe, tQsQ_pe)
        first_page_id = mKVIndices[kv_start]
        gCKV_0 = cute.local_tile(
            mCKVCache[first_page_id, None, None],
            (self.n_block_size, head_dim_ckv),
            (0, 0),
        )
        gKPE_0 = cute.local_tile(
            mKPECache[first_page_id, None, None],
            (self.n_block_size, head_dim_kpe),
            (0, 0),
        )
        cute.copy(
            tiled_g2s_QCKV,
            thr_g2s_QCKV.partition_S(gCKV_0),
            tCKVsCKV[None, None, None, 0],
        )
        cute.copy(
            tiled_g2s_QKPE,
            thr_g2s_QKPE.partition_S(gKPE_0),
            tKPEsKPE[None, None, None, 0],
        )
        cute.arch.cp_async_commit_group()

        smem_pipe_read = 0
        smem_pipe_write = 1

        for n_block in range(num_n_blocks):
            acc_S.fill(0.0)
            next_n_block = n_block + 1
            if next_n_block < num_n_blocks:
                next_page_id = mKVIndices[kv_start + next_n_block // tiles_per_page]
                next_sub_tile = next_n_block % tiles_per_page
                gCKV_next = cute.local_tile(
                    mCKVCache[next_page_id, None, None],
                    (self.n_block_size, head_dim_ckv),
                    (next_sub_tile, 0),
                )
                gKPE_next = cute.local_tile(
                    mKPECache[next_page_id, None, None],
                    (self.n_block_size, head_dim_kpe),
                    (next_sub_tile, 0),
                )
                cute.copy(
                    tiled_g2s_QCKV,
                    thr_g2s_QCKV.partition_S(gCKV_next),
                    tCKVsCKV[None, None, None, smem_pipe_write],
                )
                cute.copy(
                    tiled_g2s_QKPE,
                    thr_g2s_QKPE.partition_S(gKPE_next),
                    tKPEsKPE[None, None, None, smem_pipe_write],
                )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
            cute.arch.sync_threads()

            cute.copy(
                tiled_s2r_QP,
                tSsQ_nope_copy_view[None, None, 0],
                tSrQ_nope_copy_view[None, None, 0],
            )
            cute.copy(
                tiled_s2r_K,
                tSsCKV_copy_view[None, None, 0, smem_pipe_read],
                tSrCKV_copy_view[None, None, 0],
            )
            for k_block in cutlass.range_constexpr(cute.size(tSsQ_nope_copy_view, mode=[2])):
                next_k_block = k_block + 1
                if next_k_block < cute.size(tSsQ_nope_copy_view, mode=[2]):
                    cute.copy(
                        tiled_s2r_QP,
                        tSsQ_nope_copy_view[None, None, next_k_block],
                        tSrQ_nope_copy_view[None, None, next_k_block],
                    )
                    cute.copy(
                        tiled_s2r_K,
                        tSsCKV_copy_view[None, None, next_k_block, smem_pipe_read],
                        tSrCKV_copy_view[None, None, next_k_block],
                    )
                cute.gemm(
                    tiled_mma,
                    acc_S,
                    tSrQ_nope[None, None, k_block],
                    tSrCKV[None, None, k_block],
                    acc_S,
                )

            cute.copy(
                tiled_s2r_QP,
                tSsQ_pe_copy_view[None, None, 0],
                tSrQ_pe_copy_view[None, None, 0],
            )
            cute.copy(
                tiled_s2r_K,
                tSsKPE_copy_view[None, None, 0, smem_pipe_read],
                tSrKPE_copy_view[None, None, 0],
            )
            for k_block in cutlass.range_constexpr(cute.size(tSsQ_pe_copy_view, mode=[2])):
                next_k_block = k_block + 1
                if next_k_block < cute.size(tSsQ_pe_copy_view, mode=[2]):
                    cute.copy(
                        tiled_s2r_QP,
                        tSsQ_pe_copy_view[None, None, next_k_block],
                        tSrQ_pe_copy_view[None, None, next_k_block],
                    )
                    cute.copy(
                        tiled_s2r_K,
                        tSsKPE_copy_view[None, None, next_k_block, smem_pipe_read],
                        tSrKPE_copy_view[None, None, next_k_block],
                    )
                cute.gemm(
                    tiled_mma,
                    acc_S,
                    tSrQ_pe[None, None, k_block],
                    tSrKPE[None, None, k_block],
                    acc_S,
                )

            if n_block == num_n_blocks - 1:
                for r in cutlass.range_constexpr(cute.size(tScS_mn, mode=[0])):
                    for c in cutlass.range_constexpr(cute.size(tScS_mn, mode=[1])):
                        if n_block * self.n_block_size + tScS_mn[r, c][1] >= seqlen_kv:
                            acc_S_mn[r, c] = -cute.Float32.inf

            for r in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[0])):
                s = acc_S_mn[r, None].load()
                row_max_cur = s.reduce(cute.ReductionOp.MAX, row_max[r], 0)
                row_max_cur = self.threadquad_reduce_max(row_max_cur)
                if lane_idx % 4 == 0:
                    row = tScS_mn[r, 0][0]
                    sRed[row, warp_idx] = row_max_cur

            cute.arch.sync_threads()

            for r in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[0])):
                row = tScS_mn[r, 0][0]
                row_max_cur = -cute.Float32.inf
                for w in cutlass.range_constexpr(self.num_warps):
                    row_max_cur = cute.arch.fmax(row_max_cur, sRed[row, w])

                s = acc_S_mn[r, None].load()
                p = cute.math.exp2(
                    (s - row_max_cur) * sm_scale_log2,
                    fastmath=True,
                )
                acc_S_mn[r, None] = p

                row_scale = cute.math.exp2(
                    (row_max[r] - row_max_cur) * sm_scale_log2,
                    fastmath=True,
                )
                row_sum[r] = p.reduce(cute.ReductionOp.ADD, row_sum[r] * row_scale, 0)
                acc_O_mn[r, None] = acc_O_mn[r, None].load() * row_scale

                row_max[r] = row_max_cur

            rP.store(acc_S.load().to(dtype))
            cute.copy(tiled_r2s_PO, tSrP_copy_view, tSsP_copy_view)
            cute.arch.sync_threads()

            cute.copy(
                tiled_s2r_QP,
                tOsP_copy_view[None, None, 0],
                tOrP_copy_view[None, None, 0],
            )
            cute.copy(
                tiled_s2r_CKVt,
                tOsCKVt_copy_view[None, None, 0, smem_pipe_read],
                tOrCKVt_copy_view[None, None, 0],
            )
            for k_block in cutlass.range_constexpr(cute.size(tOsP_copy_view, mode=[2])):
                next_k_block = k_block + 1
                if next_k_block < cute.size(tOsP_copy_view, mode=[2]):
                    cute.copy(
                        tiled_s2r_QP,
                        tOsP_copy_view[None, None, next_k_block],
                        tOrP_copy_view[None, None, next_k_block],
                    )
                    cute.copy(
                        tiled_s2r_CKVt,
                        tOsCKVt_copy_view[None, None, next_k_block, smem_pipe_read],
                        tOrCKVt_copy_view[None, None, next_k_block],
                    )
                cute.gemm(
                    tiled_mma,
                    acc_O,
                    tOrP[None, None, k_block],
                    tOrCKVt[None, None, k_block],
                    acc_O,
                )
            cute.arch.sync_threads()
            smem_pipe_read ^= 1
            smem_pipe_write ^= 1

        cute.arch.cp_async_wait_group(0)

        for r in cutlass.range_constexpr(cute.size(row_sum)):
            row_sum_cur = self.threadquad_reduce_sum(row_sum[r])
            if lane_idx % 4 == 0:
                row = tScS_mn[r, 0][0]
                sRed[row, warp_idx] = row_sum_cur
        cute.arch.sync_threads()

        for r in cutlass.range_constexpr(cute.size(row_sum)):
            row = tScS_mn[r, 0][0]
            row_sum_cur = cute.Float32(0.0)
            for w in cutlass.range_constexpr(self.num_warps):
                row_sum_cur += sRed[row, w]
            inv_sum = cute.arch.rcp_approx(row_sum_cur)
            acc_O_mn[r, None] = acc_O_mn[r, None].load() * inv_sum
            if lane_idx % 4 == 0:
                mLSE[batch_idx, row] = (
                    cute.math.log2(row_sum_cur, fastmath=True) + row_max[r] * sm_scale_log2
                )

        rO.store(acc_O.load().to(dtype))
        cute.copy(tiled_r2s_PO, tOrO_copy_view, tOsO_copy_view)
        cute.arch.sync_threads()
        for m in cutlass.range_constexpr(tOsO.shape[1]):
            cute.copy(tiled_s2g_O, tOsO[None, m, None], tOgO[None, m, None])


class MLAPagedDecodeSm90:
    def __init__(
        self,
        m_block_size: int = 64,
        n_block_size: int = 64,
        num_mma_warpgroups: int = 2,
        num_stages: int = 2,
    ):
        self.m_block_size = m_block_size
        self.n_block_size = n_block_size
        self.num_mma_warpgroups = num_mma_warpgroups
        self.num_dma_warpgroups = 1
        self.num_stages = num_stages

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
    def threadquad_reduce_max(val: cute.Float32) -> cute.Float32:
        val = cute.arch.fmax(val, cute.arch.shuffle_sync_bfly(val, offset=2))
        val = cute.arch.fmax(val, cute.arch.shuffle_sync_bfly(val, offset=1))
        return val

    @staticmethod
    @cute.jit
    def threadquad_reduce_sum(val: cute.Float32) -> cute.Float32:
        val += cute.arch.shuffle_sync_bfly(val, offset=2)
        val += cute.arch.shuffle_sync_bfly(val, offset=1)
        return val

    @cute.jit
    def __call__(
        self,
        mQNope: cute.Tensor,  # [(num_qo_heads, batch_size), head_dim_ckv], bf16
        mQPE: cute.Tensor,  # [(num_qo_heads, batch_size), head_dim_kpe], bf16
        mCKVCache: cute.Tensor,  # [page_size, head_dim_ckv, num_pages], bf16
        mKPECache: cute.Tensor,  # [page_size, head_dim_kpe, num_pages], bf16
        mKVIndptr: cute.Tensor,  # [len_indptr], int32
        mKVIndices: cute.Tensor,  # [num_kv_indices], int32
        mKVLastPageLen: cute.Tensor,  # [batch_size], int32
        sm_scale: cute.Float32,
        mOutput: cute.Tensor,  # [batch_size, num_qo_heads, head_dim_ckv], bf16
        mLSE: cute.Tensor,  # [batch_size, num_qo_heads], fp32
    ):
        dtype = mQNope.element_type
        batch_size = mLSE.shape[0]
        head_dim_ckv = mQNope.shape[1]
        head_dim_kpe = mQPE.shape[1]
        sm_scale_log2 = sm_scale * LOG2_E

        smem_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            cute.nvgpu.warpgroup.SmemLayoutAtomKind.K_SW128, dtype
        )
        sQ_nope_layout = cute.tile_to_shape(
            smem_atom,
            (self.m_block_size, head_dim_ckv),
            order=(0, 1),
        )
        sQ_pe_layout = cute.tile_to_shape(
            smem_atom,
            (self.m_block_size, head_dim_kpe),
            order=(0, 1),
        )
        sCKV_layout = cute.tile_to_shape(
            smem_atom,
            (self.n_block_size, head_dim_ckv, self.num_stages),
            order=(0, 1, 2),
        )
        sKPE_layout = cute.tile_to_shape(
            smem_atom,
            (self.n_block_size, head_dim_kpe, self.num_stages),
            order=(0, 1, 2),
        )

        tma_atom_Q_nope, tma_tensor_Q_nope = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
            mQNope,
            sQ_nope_layout,
            (self.m_block_size, head_dim_ckv),
        )
        tma_atom_Q_pe, tma_tensor_Q_pe = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
            mQPE,
            sQ_pe_layout,
            (self.m_block_size, head_dim_kpe),
        )
        tma_atom_CKV, tma_tensor_CKV = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
            mCKVCache,
            cute.slice_(sCKV_layout, (None, None, 0)),
            (self.n_block_size, head_dim_ckv),
        )
        tma_atom_KPE, tma_tensor_KPE = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
            mKPECache,
            cute.slice_(sKPE_layout, (None, None, 0)),
            (self.n_block_size, head_dim_kpe),
        )

        tiled_mma_QK = cute.make_tiled_mma(
            cute.nvgpu.warpgroup.MmaF16BF16Op(
                dtype,
                cute.Float32,
                (64, self.n_block_size, 16),
                cute.nvgpu.warpgroup.OperandSource.SMEM,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.K,
            ),
            (1, 1, 1),
        )
        tiled_mma_PV = cute.make_tiled_mma(
            cute.nvgpu.warpgroup.MmaF16BF16Op(
                dtype,
                cute.Float32,
                (64, head_dim_ckv // self.num_mma_warpgroups, 16),
                cute.nvgpu.warpgroup.OperandSource.RMEM,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.MN,
            ),
            (1, self.num_mma_warpgroups, 1),
        )
        tiled_r2s_O = cute.make_tiled_copy_C(
            cute.make_copy_atom(
                cute.nvgpu.warp.StMatrix8x8x16bOp(
                    transpose=False,
                    num_matrices=4,
                ),
                dtype,
            ),
            tiled_mma_PV,
        )
        tiled_s2g_O = cute.make_tiled_copy_tv(
            cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                dtype,
                num_bits_per_copy=128,
            ),
            cute.make_layout((4, 64), stride=(64, 1)),
            cute.make_layout((1, 8)),
        )

        self.kernel(
            tma_atom_Q_nope,
            tma_tensor_Q_nope,
            tma_atom_Q_pe,
            tma_tensor_Q_pe,
            tma_atom_CKV,
            tma_tensor_CKV,
            tma_atom_KPE,
            tma_tensor_KPE,
            mKVIndptr,
            mKVIndices,
            mKVLastPageLen,
            sm_scale_log2,
            mOutput,
            mLSE,
            sQ_nope_layout,
            sQ_pe_layout,
            sCKV_layout,
            sKPE_layout,
            tiled_mma_QK,
            tiled_mma_PV,
            tiled_r2s_O,
            tiled_s2g_O,
        ).launch(
            grid=[batch_size, 1, 1],
            block=[
                (self.num_mma_warpgroups + self.num_dma_warpgroups)
                * cute.arch.THREADS_PER_WARPGROUP,
                1,
                1,
            ],
        )

    @cute.kernel
    def kernel(
        self,
        tma_atom_Q_nope: cute.CopyAtom,
        tma_tensor_Q_nope: cute.Tensor,
        tma_atom_Q_pe: cute.CopyAtom,
        tma_tensor_Q_pe: cute.Tensor,
        tma_atom_CKV: cute.CopyAtom,
        tma_tensor_CKV: cute.Tensor,
        tma_atom_KPE: cute.CopyAtom,
        tma_tensor_KPE: cute.Tensor,
        mKVIndptr: cute.Tensor,  # [len_indptr], int32
        mKVIndices: cute.Tensor,  # [num_kv_indices], int32
        mKVLastPageLen: cute.Tensor,  # [batch_size], int32
        sm_scale_log2: cute.Float32,
        mOutput: cute.Tensor,  # [batch_size, num_qo_heads, head_dim_ckv], bf16
        mLSE: cute.Tensor,  # [batch_size, num_qo_heads], fp32
        sQ_nope_layout: cute.ComposedLayout,
        sQ_pe_layout: cute.ComposedLayout,
        sCKV_layout: cute.ComposedLayout,
        sKPE_layout: cute.ComposedLayout,
        tiled_mma_QK: cute.TiledMma,
        tiled_mma_PV: cute.TiledMma,
        tiled_r2s_O: cute.TiledCopy,
        tiled_s2g_O: cute.TiledCopy,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        lane_idx = cute.arch.lane_idx()
        batch_idx, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.warp_idx()
        wg_idx = cute.arch.make_warp_uniform(warp_idx // cute.arch.WARPS_PER_WARPGROUP)
        warp_idx_in_wg = cute.arch.make_warp_uniform(warp_idx % cute.arch.WARPS_PER_WARPGROUP)

        dtype = tma_atom_Q_nope.value_type
        head_dim_ckv = tma_tensor_Q_nope.shape[1]
        head_dim_kpe = tma_tensor_Q_pe.shape[1]
        num_qo_heads = mLSE.shape[1]

        kv_start = mKVIndptr[batch_idx]
        kv_end = mKVIndptr[batch_idx + 1]
        num_kv_pages = kv_end - kv_start
        last_page_len = mKVLastPageLen[batch_idx]

        smem = cutlass.utils.SmemAllocator()
        sQ_nope = smem.allocate_tensor(
            dtype,
            sQ_nope_layout.outer,
            byte_alignment=1024,
            swizzle=sQ_nope_layout.inner,
        )
        sQ_pe = smem.allocate_tensor(
            dtype,
            sQ_pe_layout.outer,
            byte_alignment=1024,
            swizzle=sQ_pe_layout.inner,
        )
        sCKV = smem.allocate_tensor(
            dtype,
            sCKV_layout.outer,
            byte_alignment=1024,
            swizzle=sCKV_layout.inner,
        )
        sKPE = smem.allocate_tensor(
            dtype,
            sKPE_layout.outer,
            byte_alignment=1024,
            swizzle=sKPE_layout.inner,
        )
        sCKVt = cute.make_tensor(
            sCKV.iterator,
            cute.select(sCKV.layout, mode=[1, 0, 2]),
        )
        sO = sQ_nope

        q_mbar = smem.allocate_array(cute.Int64, 1)
        kv_full_mbars = smem.allocate_array(cute.Int64, self.num_stages)
        kv_empty_mbars = smem.allocate_array(cute.Int64, self.num_stages)

        if warp_idx == 0:
            with cute.arch.elect_one():
                cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_Q_nope)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_Q_pe)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_CKV)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_KPE)
                cute.arch.mbarrier_init(q_mbar, 1)
                num_mma_warps = self.num_mma_warpgroups * cute.arch.WARPS_PER_WARPGROUP
                for s in cutlass.range_constexpr(self.num_stages):
                    cute.arch.mbarrier_init(kv_full_mbars + s, 1)
                    cute.arch.mbarrier_init(kv_empty_mbars + s, num_mma_warps)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        if wg_idx == self.num_mma_warpgroups:
            cute.arch.setmaxregister_decrease(40)

            if warp_idx_in_wg == 0:
                gQ_nope = cute.local_tile(
                    cute.domain_offset(((0, batch_idx), 0), tma_tensor_Q_nope),
                    (self.m_block_size, head_dim_ckv),
                    (0, 0),
                )
                gQ_pe = cute.local_tile(
                    cute.domain_offset(((0, batch_idx), 0), tma_tensor_Q_pe),
                    (self.m_block_size, head_dim_kpe),
                    (0, 0),
                )
                tQsQ_nope, tQgQ_nope = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_Q_nope,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sQ_nope, 0, 2),
                    cute.group_modes(gQ_nope, 0, 2),
                )
                tQsQ_pe, tQgQ_pe = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_Q_pe,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sQ_pe, 0, 2),
                    cute.group_modes(gQ_pe, 0, 2),
                )
                tKsCKV, tKgCKV = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_CKV,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sCKV, 0, 2),
                    cute.group_modes(tma_tensor_CKV, 0, 2),
                )
                tKsKPE, tKgKPE = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_KPE,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sKPE, 0, 2),
                    cute.group_modes(tma_tensor_KPE, 0, 2),
                )

                q_copy_bytes = cute.size_in_bytes(dtype, sQ_nope_layout) + cute.size_in_bytes(
                    dtype, sQ_pe_layout
                )
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(q_mbar, q_copy_bytes)
                cute.copy(
                    tma_atom_Q_nope,
                    tQgQ_nope,
                    tQsQ_nope,
                    tma_bar_ptr=q_mbar,
                )
                cute.copy(
                    tma_atom_Q_pe,
                    tQgQ_pe,
                    tQsQ_pe,
                    tma_bar_ptr=q_mbar,
                )

                stage = 0
                phase = 1
                kv_copy_bytes = cute.size_in_bytes(
                    dtype,
                    cute.slice_(sCKV_layout, (None, None, 0)),
                ) + cute.size_in_bytes(
                    dtype,
                    cute.slice_(sKPE_layout, (None, None, 0)),
                )
                for n_block in range(num_kv_pages):
                    cute.arch.mbarrier_wait(kv_empty_mbars + stage, phase)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            kv_full_mbars + stage,
                            kv_copy_bytes,
                        )
                    page_id = mKVIndices[kv_start + n_block]
                    cute.copy(
                        tma_atom_CKV,
                        tKgCKV[None, page_id],
                        tKsCKV[None, stage],
                        tma_bar_ptr=kv_full_mbars + stage,
                    )
                    cute.copy(
                        tma_atom_KPE,
                        tKgKPE[None, page_id],
                        tKsKPE[None, stage],
                        tma_bar_ptr=kv_full_mbars + stage,
                    )

                    stage += 1
                    if stage == self.num_stages:
                        stage = 0
                        phase ^= 1
        else:
            cute.arch.setmaxregister_increase(232)

            tidx_in_wg = tidx % cute.arch.THREADS_PER_WARPGROUP
            thr_mma_QK = tiled_mma_QK.get_slice(tidx_in_wg)
            thr_mma_PV = tiled_mma_PV.get_slice(tidx)
            thr_r2s_O = tiled_r2s_O.get_slice(tidx)

            tSsQ_nope = thr_mma_QK.partition_A(sQ_nope)
            tSrQ_nope = thr_mma_QK.make_fragment_A(tSsQ_nope)
            tSsQ_pe = thr_mma_QK.partition_A(sQ_pe)
            tSrQ_pe = thr_mma_QK.make_fragment_A(tSsQ_pe)
            tSsCKV = thr_mma_QK.partition_B(sCKV)
            tSrCKV = thr_mma_QK.make_fragment_B(tSsCKV)
            tSsKPE = thr_mma_QK.partition_B(sKPE)
            tSrKPE = thr_mma_QK.make_fragment_B(tSsKPE)

            shape_S = (self.m_block_size, self.n_block_size)
            acc_S = cute.make_rmem_tensor(
                thr_mma_QK.partition_shape_C(shape_S),
                cute.Float32,
            )
            acc_S_mn = self.make_acc_tensor_mn_view(acc_S)
            cS = cute.make_identity_tensor(shape_S)
            tScS = thr_mma_QK.partition_C(cS)
            tScS_mn = self.make_acc_tensor_mn_view(tScS)

            rP = cute.make_fragment_like(acc_S, dtype)
            tOrP = cute.make_tensor(
                rP.iterator,
                thr_mma_PV.make_fragment_A(
                    thr_mma_PV.partition_shape_A((self.m_block_size, self.n_block_size))
                ).layout,
            )
            tOsCKVt = thr_mma_PV.partition_B(sCKVt)
            tOrCKVt = thr_mma_PV.make_fragment_B(tOsCKVt)
            acc_O = cute.make_rmem_tensor(
                thr_mma_PV.partition_shape_C((self.m_block_size, head_dim_ckv)),
                cute.Float32,
            )
            acc_O_mn = self.make_acc_tensor_mn_view(acc_O)

            row_max = cute.make_rmem_tensor(
                (cute.size(acc_S_mn, mode=[0]),),
                cute.Float32,
            )
            row_max.fill(-cute.Float32.inf)
            row_sum = cute.make_rmem_tensor_like(row_max)
            row_sum.fill(0.0)

            num_mma_threads = self.num_mma_warpgroups * cute.arch.THREADS_PER_WARPGROUP
            cute.arch.mbarrier_wait(q_mbar, 0)

            stage = 0
            phase = 0
            for n_block in range(num_kv_pages):
                cute.arch.mbarrier_wait(kv_full_mbars + stage, phase)

                tiled_mma_QK.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
                cute.nvgpu.warpgroup.fence()
                for k_block in cutlass.range_constexpr(cute.size(tSrQ_nope, mode=[2])):
                    cute.gemm(
                        tiled_mma_QK,
                        acc_S,
                        tSrQ_nope[None, None, k_block],
                        tSrCKV[None, None, k_block, stage],
                        acc_S,
                    )
                    tiled_mma_QK.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                for k_block in cutlass.range_constexpr(cute.size(tSrQ_pe, mode=[2])):
                    cute.gemm(
                        tiled_mma_QK,
                        acc_S,
                        tSrQ_pe[None, None, k_block],
                        tSrKPE[None, None, k_block, stage],
                        acc_S,
                    )
                cute.nvgpu.warpgroup.commit_group()
                cute.nvgpu.warpgroup.wait_group(0)

                if n_block == num_kv_pages - 1:
                    for r in cutlass.range_constexpr(cute.size(tScS_mn, mode=[0])):
                        for c in cutlass.range_constexpr(cute.size(tScS_mn, mode=[1])):
                            if tScS_mn[r, c][1] >= last_page_len:
                                acc_S_mn[r, c] = -cute.Float32.inf

                for r in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[0])):
                    s = acc_S_mn[r, None].load()
                    row_max_cur = s.reduce(cute.ReductionOp.MAX, row_max[r], 0)
                    row_max_cur = self.threadquad_reduce_max(row_max_cur)
                    row_scale = cute.math.exp2(
                        (row_max[r] - row_max_cur) * sm_scale_log2,
                        fastmath=True,
                    )
                    row_max[r] = row_max_cur

                    p = cute.math.exp2(
                        (s - row_max_cur) * sm_scale_log2,
                        fastmath=True,
                    )
                    acc_S_mn[r, None] = p
                    row_sum[r] = p.reduce(cute.ReductionOp.ADD, row_sum[r] * row_scale, 0)
                    acc_O_mn[r, None] = acc_O_mn[r, None].load() * row_scale

                rP.store(acc_S.load().to(dtype))

                tiled_mma_PV.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, n_block > 0)
                cute.nvgpu.warpgroup.fence()
                for k_block in cutlass.range_constexpr(cute.size(tOrP, mode=[2])):
                    cute.gemm(
                        tiled_mma_PV,
                        acc_O,
                        tOrP[None, None, k_block],
                        tOrCKVt[None, None, k_block, stage],
                        acc_O,
                    )
                    tiled_mma_PV.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                cute.nvgpu.warpgroup.commit_group()
                cute.nvgpu.warpgroup.wait_group(0)

                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(kv_empty_mbars + stage)
                stage += 1
                if stage == self.num_stages:
                    stage = 0
                    phase ^= 1

            for r in cutlass.range_constexpr(cute.size(row_sum)):
                row_sum_new = self.threadquad_reduce_sum(row_sum[r])
                inv_sum = cute.arch.rcp_approx(row_sum_new)
                acc_O_mn[r, None] = acc_O_mn[r, None].load() * inv_sum
                if wg_idx == 0 and lane_idx % 4 == 0:
                    row_in_block = tScS_mn[r, 0][0]
                    if row_in_block < num_qo_heads:
                        mLSE[batch_idx, row_in_block] = row_max[r] * sm_scale_log2 + cute.math.log2(
                            row_sum_new, fastmath=True
                        )

            cute.arch.barrier(barrier_id=1, number_of_threads=num_mma_threads)
            rO = cute.make_fragment_like(acc_O, dtype)
            rO.store(acc_O.load().to(dtype))
            tOrO_copy_view = thr_r2s_O.retile(rO)
            tOsO_copy_view = thr_r2s_O.partition_D(sO)
            cute.copy(tiled_r2s_O, tOrO_copy_view, tOsO_copy_view)
            cute.arch.barrier(barrier_id=1, number_of_threads=num_mma_threads)

            mO = cute.domain_offset((batch_idx, 0, 0), mOutput)
            mO = cute.make_tensor(
                mO.iterator.align(16),
                cute.make_layout(
                    (num_qo_heads, head_dim_ckv),
                    stride=(mO.stride[1], mO.stride[2]),
                ),
            )
            thr_s2g_O = tiled_s2g_O.get_slice(tidx)
            tOsO = thr_s2g_O.partition_S(sO)
            tOgO = thr_s2g_O.partition_D(mO)
            for m in cutlass.range_constexpr(cute.size(tOgO, mode=[1])):
                cute.copy(tiled_s2g_O, tOsO[None, m, None], tOgO[None, m, None])


# mQNope, mQPE, mCKVCache, mKPECache, mKVIndptr, mKVIndices, mKVLastPageLen,
# mOutput, mLSE are tensors on the GPU
@cute.jit
def solve(
    q_nope: cute.Tensor,  # [batch_size, num_qo_heads, head_dim_ckv], bf16
    q_pe: cute.Tensor,  # [batch_size, num_qo_heads, head_dim_kpe], bf16
    ckv_cache: cute.Tensor,  # [num_pages, page_size, head_dim_ckv], bf16
    kpe_cache: cute.Tensor,  # [num_pages, page_size, head_dim_kpe], bf16
    kv_indptr: cute.Tensor,  # [len_indptr], int32
    kv_indices: cute.Tensor,  # [num_kv_indices], int32
    kv_last_page_len: cute.Tensor,  # [batch_size], int32
    sm_scale: cute.Float32,
    output: cute.Tensor,  # [batch_size, num_qo_heads, head_dim_ckv], bf16
    lse: cute.Tensor,  # [batch_size, num_qo_heads], fp32
    batch_size: cute.Int32,
    num_pages: cute.Int32,
    len_indptr: cute.Int32,
    num_kv_indices: cute.Int32,
):
    arch = BaseDSL._get_dsl().get_arch_enum()
    if cutlass.const_expr(arch == Arch.sm_90a):
        num_qo_heads = q_nope.shape[1]
        head_dim_ckv = q_nope.shape[2]
        head_dim_kpe = q_pe.shape[2]
        page_size = ckv_cache.shape[1]

        q_nope = cute.make_tensor(
            q_nope.iterator,
            cute.make_layout(
                ((num_qo_heads, batch_size), head_dim_ckv),
                stride=((head_dim_ckv, num_qo_heads * head_dim_ckv), 1),
            ),
        )
        q_pe = cute.make_tensor(
            q_pe.iterator,
            cute.make_layout(
                ((num_qo_heads, batch_size), head_dim_kpe),
                stride=((head_dim_kpe, num_qo_heads * head_dim_kpe), 1),
            ),
        )
        ckv_cache = cute.make_tensor(
            ckv_cache.iterator,
            cute.make_layout(
                (page_size, head_dim_ckv, num_pages),
                stride=(head_dim_ckv, 1, page_size * head_dim_ckv),
            ),
        )
        kpe_cache = cute.make_tensor(
            kpe_cache.iterator,
            cute.make_layout(
                (page_size, head_dim_kpe, num_pages),
                stride=(head_dim_kpe, 1, page_size * head_dim_kpe),
            ),
        )
        op = MLAPagedDecodeSm90()
    else:
        op = MLAPagedDecodeSm80()
    op(
        q_nope,
        q_pe,
        ckv_cache,
        kpe_cache,
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        sm_scale,
        output,
        lse,
    )
