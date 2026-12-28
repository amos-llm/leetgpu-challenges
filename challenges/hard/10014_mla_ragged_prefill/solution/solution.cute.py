import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import nvvm
from cutlass.base_dsl import BaseDSL
from cutlass.cute.arch import Arch

LOG2_E = 1.4426950408889634


class MLARaggedPrefillSm80:
    def __init__(
        self,
        m_block_size: int = 64,
        n_block_size: int = 32,
        num_threads: int = 128,
    ):
        self.m_block_size = m_block_size
        self.n_block_size = n_block_size
        self.num_threads = num_threads
        self.num_warps = num_threads // 32

    @staticmethod
    @cute.jit
    def convert_layout_acc_frgA(acc_layout: cute.Layout) -> cute.Layout:
        # ((2,2), MMA_M, MMA_N) -> ((2,2,2), MMA_M, MMA_N/2)
        layout = cute.logical_divide(acc_layout, (None, None, 2))
        return cute.make_layout(
            (
                (layout.shape[0][0], layout.shape[0][1], layout.shape[2][0]),
                layout.shape[1],
                layout.shape[2][1],
            ),
            stride=(
                (layout.stride[0][0], layout.stride[0][1], layout.stride[2][0]),
                layout.stride[1],
                layout.stride[2][1],
            ),
        )

    @staticmethod
    @cute.jit
    def make_acc_tensor_mn_view(acc: cute.Tensor) -> cute.Tensor:
        # ((2, 2), MMA_M, MMA_N) -> ((2, MMA_M), (2, MMA_N))
        acc_layout = acc.layout
        acc_layout_mn = cute.make_layout(
            (
                (acc_layout.shape[0][1], acc_layout.shape[1]),
                (acc_layout.shape[0][0], acc_layout.shape[2]),
            ),
            stride=(
                (acc_layout.stride[0][1], acc_layout.stride[1]),
                (acc_layout.stride[0][0], acc_layout.stride[2]),
            ),
        )
        return cute.make_tensor(acc.iterator, acc_layout_mn)

    @staticmethod
    @cute.jit
    def make_kv_pred(
        tKcK: cute.Tensor,
        tVcV: cute.Tensor,
        seqlen_kv: cute.Int32,
        n_block: cute.Int32,
    ):
        tKpK = cute.make_rmem_tensor(
            cute.make_layout(
                (
                    cute.size(tKcK, mode=[0, 1]),
                    cute.size(tKcK, mode=[1]),
                    cute.size(tKcK, mode=[2]),
                ),
                stride=(0, 1, 0),
            ),
            cute.Boolean,
        )
        tVpV = cute.make_rmem_tensor(
            cute.make_layout(
                (
                    cute.size(tVcV, mode=[0, 1]),
                    cute.size(tVcV, mode=[1]),
                    cute.size(tVcV, mode=[2]),
                ),
                stride=(0, 1, 0),
            ),
            cute.Boolean,
        )
        for n in cutlass.range_constexpr(cute.size(tKcK, mode=[1])):
            tKpK[0, n, 0] = tKcK[0, n, 0, n_block][0] < seqlen_kv
            tVpV[0, n, 0] = tVcV[0, n, 0, n_block][0] < seqlen_kv
        return tKpK, tVpV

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
        mQ: cute.Tensor,  # [total_q, num_qo_heads, qk_dim], bf16
        mK: cute.Tensor,  # [total_kv, num_kv_heads, qk_dim], bf16
        mV: cute.Tensor,  # [total_kv, num_kv_heads, vo_dim], bf16
        mQOIndptr: cute.Tensor,  # [len_indptr], int32
        mKVIndptr: cute.Tensor,  # [len_indptr], int32
        sm_scale: cute.Float32,
        mOutput: cute.Tensor,  # [total_q, num_qo_heads, vo_dim], bf16
        mLSE: cute.Tensor,  # [total_q, num_qo_heads], fp32
        max_seqlen_q: cute.Int32,
    ):
        dtype = mQ.element_type
        num_qo_heads, head_dim_qk = mQ.shape[1], mQ.shape[2]
        head_dim_vo = mV.shape[2]
        len_indptr = mQOIndptr.shape[0]
        sm_scale_log2 = sm_scale * LOG2_E

        smem_atom = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3),
            0,
            cute.make_layout((8, 64), stride=(64, 1)),
        )
        sQ_layout = cute.tile_to_shape(
            smem_atom,
            (self.m_block_size, head_dim_qk),
            order=(0, 1),
        )
        sK_layout = cute.tile_to_shape(
            smem_atom,
            (self.n_block_size, head_dim_qk),
            order=(0, 1),
        )
        sV_layout = cute.tile_to_shape(
            smem_atom,
            (self.n_block_size, head_dim_vo),
            order=(0, 1),
        )
        sO_layout = cute.tile_to_shape(
            smem_atom,
            (self.m_block_size, head_dim_vo),
            order=(0, 1),
        )

        tiled_g2s_QKV = cute.make_tiled_copy_tv(
            cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(),
                dtype,
                num_bits_per_copy=128,
            ),
            cute.make_layout((32, 4), stride=(4, 1)),
            cute.make_layout((1, 8)),
        )
        tiled_mma = cute.make_tiled_mma(
            cute.make_mma_atom(
                cute.nvgpu.warp.MmaF16BF16Op(
                    dtype,
                    cute.Float32,
                    (16, 8, 16),
                ),
            ),
            (self.num_warps, 1, 1),
            permutation_mnk=(self.num_warps * 16, 16, 16),
        )
        tiled_s2r_Q = cute.make_tiled_copy_A(
            cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4),
                dtype,
            ),
            tiled_mma,
        )
        tiled_s2r_K = cute.make_tiled_copy_B(
            cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4),
                dtype,
            ),
            tiled_mma,
        )
        tiled_s2r_Vt = cute.make_tiled_copy_B(
            cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 4),
                dtype,
            ),
            tiled_mma,
        )
        tiled_r2s_O = cute.make_tiled_copy_C(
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
            cute.make_layout((32, 4), stride=(4, 1)),
            cute.make_layout((1, 8)),
        )

        self.kernel(
            mQ,
            mK,
            mV,
            mQOIndptr,
            mKVIndptr,
            sm_scale_log2,
            mOutput,
            mLSE,
            sQ_layout,
            sK_layout,
            sV_layout,
            sO_layout,
            tiled_g2s_QKV,
            tiled_mma,
            tiled_s2r_Q,
            tiled_s2r_K,
            tiled_s2r_Vt,
            tiled_r2s_O,
            tiled_s2g_O,
        ).launch(
            grid=[
                cute.ceil_div(max_seqlen_q, self.m_block_size),
                len_indptr - 1,
                num_qo_heads,
            ],
            block=[self.num_threads, 1, 1],
        )

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,  # [total_q, num_qo_heads, qk_dim], bf16
        mK: cute.Tensor,  # [total_kv, num_kv_heads, qk_dim], bf16
        mV: cute.Tensor,  # [total_kv, num_kv_heads, vo_dim], bf16
        mQOIndptr: cute.Tensor,  # [len_indptr], int32
        mKVIndptr: cute.Tensor,  # [len_indptr], int32
        sm_scale_log2: cute.Float32,
        mOutput: cute.Tensor,  # [total_q, num_qo_heads, vo_dim], bf16
        mLSE: cute.Tensor,  # [total_q, num_qo_heads], fp32
        sQ_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        sO_layout: cute.ComposedLayout,
        tiled_g2s_QKV: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
        tiled_s2r_Q: cute.TiledCopy,
        tiled_s2r_K: cute.TiledCopy,
        tiled_s2r_Vt: cute.TiledCopy,
        tiled_r2s_O: cute.TiledCopy,
        tiled_s2g_O: cute.TiledCopy,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        lane_idx = cute.arch.lane_idx()
        m_block, batch_idx, qo_head_idx = cute.arch.block_idx()

        dtype = mQ.element_type
        head_dim_qk = mQ.shape[2]
        head_dim_vo = mV.shape[2]
        num_qo_heads = mQ.shape[1]
        num_kv_heads = mK.shape[1]
        group_size = num_qo_heads // num_kv_heads
        kv_head_idx = qo_head_idx // group_size

        qo_start = mQOIndptr[batch_idx]
        qo_end = mQOIndptr[batch_idx + 1]
        seqlen_q = qo_end - qo_start
        kv_start = mKVIndptr[batch_idx]
        kv_end = mKVIndptr[batch_idx + 1]
        seqlen_kv = kv_end - kv_start

        q_block_start = m_block * self.m_block_size
        if q_block_start >= seqlen_q:
            nvvm.exit()

        smem = cutlass.utils.SmemAllocator()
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
        sV = smem.allocate_tensor(
            dtype,
            sV_layout.outer,
            byte_alignment=1024,
            swizzle=sV_layout.inner,
        )
        sVt = cute.make_tensor(sV.iterator, cute.select(sV.layout, mode=[1, 0]))
        sO = cute.make_tensor(
            sQ.iterator,
            sO_layout.outer,
        )

        mQ = cute.domain_offset((qo_start, qo_head_idx, 0), mQ)
        mQ = cute.make_tensor(
            mQ.iterator.align(16),
            cute.make_layout(
                (seqlen_q, head_dim_qk),
                stride=(mQ.stride[0], mQ.stride[2]),
            ),
        )
        mK = cute.domain_offset((kv_start, kv_head_idx, 0), mK)
        mK = cute.make_tensor(
            mK.iterator.align(16),
            cute.make_layout(
                (seqlen_kv, head_dim_qk),
                stride=(mK.stride[0], mK.stride[2]),
            ),
        )
        mV = cute.domain_offset((kv_start, kv_head_idx, 0), mV)
        mV = cute.make_tensor(
            mV.iterator.align(16),
            cute.make_layout(
                (seqlen_kv, head_dim_vo),
                stride=(mV.stride[0], mV.stride[2]),
            ),
        )
        mOutput = cute.domain_offset((qo_start, qo_head_idx, 0), mOutput)
        mOutput = cute.make_tensor(
            mOutput.iterator.align(16),
            cute.make_layout(
                (seqlen_q, head_dim_vo),
                stride=(mOutput.stride[0], mOutput.stride[2]),
            ),
        )

        gQ = cute.local_tile(mQ, (self.m_block_size, head_dim_qk), (m_block, 0))
        cQ = cute.local_tile(
            cute.make_identity_tensor(mQ.shape),
            (self.m_block_size, head_dim_qk),
            (m_block, 0),
        )
        gK = cute.local_tile(mK, (self.n_block_size, head_dim_qk), (None, 0))
        cK = cute.local_tile(
            cute.make_identity_tensor(mK.shape),
            (self.n_block_size, head_dim_qk),
            (None, 0),
        )
        gV = cute.local_tile(mV, (self.n_block_size, head_dim_vo), (None, 0))
        cV = cute.local_tile(
            cute.make_identity_tensor(mV.shape),
            (self.n_block_size, head_dim_vo),
            (None, 0),
        )
        gO = cute.local_tile(mOutput, (self.m_block_size, head_dim_vo), (m_block, 0))
        cO = cute.local_tile(
            cute.make_identity_tensor(mOutput.shape),
            (self.m_block_size, head_dim_vo),
            (m_block, 0),
        )
        shape_S = (self.m_block_size, self.n_block_size)
        cS = cute.make_identity_tensor(shape_S)

        thr_g2s_QKV = tiled_g2s_QKV.get_slice(tidx)
        thr_mma = tiled_mma.get_slice(tidx)
        thr_s2r_Q = tiled_s2r_Q.get_slice(tidx)
        thr_s2r_K = tiled_s2r_K.get_slice(tidx)
        thr_s2r_Vt = tiled_s2r_Vt.get_slice(tidx)
        thr_r2s_O = tiled_r2s_O.get_slice(tidx)
        thr_s2g_O = tiled_s2g_O.get_slice(tidx)

        tQgQ = thr_g2s_QKV.partition_S(gQ)
        tQcQ = thr_g2s_QKV.partition_S(cQ)
        tQsQ = thr_g2s_QKV.partition_D(sQ)
        tKgK = thr_g2s_QKV.partition_S(gK)
        tKcK = thr_g2s_QKV.partition_S(cK)
        tKsK = thr_g2s_QKV.partition_D(sK)
        tVgV = thr_g2s_QKV.partition_S(gV)
        tVcV = thr_g2s_QKV.partition_S(cV)
        tVsV = thr_g2s_QKV.partition_D(sV)

        tSsQ = thr_mma.partition_A(sQ)
        tSrQ = thr_mma.make_fragment_A(tSsQ)
        tSsK = thr_mma.partition_B(sK)
        tSrK = thr_mma.make_fragment_B(tSsK)
        acc_S = cute.make_rmem_tensor(thr_mma.partition_shape_C(shape_S), cute.Float32)
        acc_S_mn = self.make_acc_tensor_mn_view(acc_S)
        tScS = thr_mma.partition_C(cS)
        tScS_mn = self.make_acc_tensor_mn_view(tScS)

        rP = cute.make_fragment_like(acc_S, dtype)
        tOrP = cute.make_tensor(rP.iterator, self.convert_layout_acc_frgA(rP.layout))
        tOsVt = thr_mma.partition_B(sVt)
        tOrVt = thr_mma.make_fragment_B(tOsVt)
        acc_O = thr_mma.make_fragment_C(thr_mma.partition_C(gO))
        acc_O.fill(0.0)
        acc_O_mn = self.make_acc_tensor_mn_view(acc_O)

        tSsQ_copy_view = thr_s2r_Q.partition_S(sQ)
        tSrQ_copy_view = thr_s2r_Q.retile(tSrQ)
        tSsK_copy_view = thr_s2r_K.partition_S(sK)
        tSrK_copy_view = thr_s2r_K.retile(tSrK)
        tOsVt_copy_view = thr_s2r_Vt.partition_S(sVt)
        tOrVt_copy_view = thr_s2r_Vt.retile(tOrVt)

        rO = cute.make_fragment_like(acc_O, dtype)
        tOrO_copy_view = thr_r2s_O.retile(rO)
        tOsO_copy_view = thr_r2s_O.partition_D(sO)

        tOsO = thr_s2g_O.partition_S(sO)
        tOgO = thr_s2g_O.partition_D(gO)
        tOcO = thr_s2g_O.partition_D(cO)

        row_max = cute.make_rmem_tensor((cute.size(acc_S_mn, mode=[0]),), cute.Float32)
        row_max.fill(-cute.Float32.inf)
        row_sum = cute.make_rmem_tensor_like(row_max)
        row_sum.fill(0.0)

        for m in cutlass.range_constexpr(cute.size(tQsQ, mode=[1])):
            if tQcQ[0, m, 0][0] < seqlen_q:
                cute.copy(
                    tiled_g2s_QKV,
                    tQgQ[None, m, None],
                    tQsQ[None, m, None],
                )

        prefix = seqlen_kv - seqlen_q
        num_n_blocks = cute.ceil_div(
            cutlass.min(q_block_start + self.m_block_size, seqlen_q) + prefix,
            self.n_block_size,
        )

        last_n_block = num_n_blocks - 1
        tKpK, tVpV = self.make_kv_pred(tKcK, tVcV, seqlen_kv, last_n_block)
        cute.copy(
            tiled_g2s_QKV,
            tKgK[None, None, None, last_n_block],
            tKsK,
            pred=tKpK,
        )
        cute.arch.cp_async_commit_group()

        for n_block in range(last_n_block, -1, -1):
            acc_S.fill(0.0)
            if n_block == last_n_block:
                cute.copy(
                    tiled_g2s_QKV,
                    tVgV[None, None, None, n_block],
                    tVsV,
                    pred=tVpV,
                )
            else:
                cute.copy(tiled_g2s_QKV, tVgV[None, None, None, n_block], tVsV)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
            cute.arch.sync_threads()

            cute.copy(
                tiled_s2r_Q,
                tSsQ_copy_view[None, None, 0],
                tSrQ_copy_view[None, None, 0],
            )
            cute.copy(
                tiled_s2r_K,
                tSsK_copy_view[None, None, 0],
                tSrK_copy_view[None, None, 0],
            )
            for k_block in cutlass.range_constexpr(cute.size(tSsQ_copy_view, mode=[2])):
                next_k_block = k_block + 1
                if next_k_block < cute.size(tSsQ_copy_view, mode=[2]):
                    cute.copy(
                        tiled_s2r_Q,
                        tSsQ_copy_view[None, None, next_k_block],
                        tSrQ_copy_view[None, None, next_k_block],
                    )
                    cute.copy(
                        tiled_s2r_K,
                        tSsK_copy_view[None, None, next_k_block],
                        tSrK_copy_view[None, None, next_k_block],
                    )
                cute.gemm(
                    tiled_mma,
                    acc_S,
                    tSrQ[None, None, k_block],
                    tSrK[None, None, k_block],
                    acc_S,
                )

            cute.arch.sync_threads()
            if n_block > 0:
                cute.copy(
                    tiled_g2s_QKV,
                    tKgK[None, None, None, n_block - 1],
                    tKsK,
                )
            cute.arch.cp_async_commit_group()

            if q_block_start + prefix < (n_block + 1) * self.n_block_size - 1:
                for r in cutlass.range_constexpr(cute.size(tScS_mn, mode=[0])):
                    for c in cutlass.range_constexpr(cute.size(tScS_mn, mode=[1])):
                        if (
                            n_block * self.n_block_size + tScS_mn[r, c][1]
                            > q_block_start + prefix + tScS_mn[r, c][0]
                        ):
                            acc_S_mn[r, c] = -cute.Float32.inf

            for r in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[0])):
                s = acc_S_mn[r, None].load()
                row_max_cur = s.reduce(cute.ReductionOp.MAX, row_max[r], 0)
                row_max_cur = self.threadquad_reduce_max(row_max_cur)
                if row_max_cur == -cute.Float32.inf:
                    row_max_cur = cute.Float32(0.0)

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

            cute.arch.cp_async_wait_group(1)
            cute.arch.sync_threads()

            cute.copy(
                tiled_s2r_Vt,
                tOsVt_copy_view[None, None, 0],
                tOrVt_copy_view[None, None, 0],
            )
            for k_block in cutlass.range_constexpr(cute.size(tOsVt_copy_view, mode=[2])):
                next_k_block = k_block + 1
                if next_k_block < cute.size(tOsVt_copy_view, mode=[2]):
                    cute.copy(
                        tiled_s2r_Vt,
                        tOsVt_copy_view[None, None, next_k_block],
                        tOrVt_copy_view[None, None, next_k_block],
                    )
                cute.gemm(
                    tiled_mma,
                    acc_O,
                    tOrP[None, None, k_block],
                    tOrVt[None, None, k_block],
                    acc_O,
                )
            cute.arch.sync_threads()

        cute.arch.cp_async_wait_group(0)

        for r in cutlass.range_constexpr(cute.size(row_sum)):
            row_sum_new = self.threadquad_reduce_sum(row_sum[r])
            acc_O_mn[r, None] = acc_O_mn[r, None].load() * cute.arch.rcp_approx(row_sum_new)
            if lane_idx % 4 == 0:
                q_offset = q_block_start + tScS_mn[r, 0][0]
                if q_offset < seqlen_q:
                    mLSE[qo_start + q_offset, qo_head_idx] = (
                        cute.math.log2(row_sum_new, fastmath=True) + row_max[r] * sm_scale_log2
                    )

        rO.store(acc_O.load().to(dtype))
        cute.copy(tiled_r2s_O, tOrO_copy_view, tOsO_copy_view)
        cute.arch.sync_threads()

        for m in cutlass.range_constexpr(cute.size(tOsO, mode=[1])):
            if tOcO[0, m, 0][0] < seqlen_q:
                cute.copy(
                    tiled_s2g_O,
                    tOsO[None, m, None],
                    tOgO[None, m, None],
                )


class MLARaggedPrefillSm90:
    def __init__(
        self,
        m_block_size: int = 128,
        n_block_size: int = 128,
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
    def convert_layout_acc_frgA(acc_layout: cute.Layout) -> cute.Layout:
        # ((2, 2, N/8), MMA_M, 1) -> ((2, 2, 2), MMA_M, N/16)
        return cute.make_layout(
            (
                (acc_layout.shape[0][0], acc_layout.shape[0][1], 2),
                acc_layout.shape[1],
                acc_layout.shape[0][2] // 2,
            ),
            stride=(
                (
                    acc_layout.stride[0][0],
                    acc_layout.stride[0][1],
                    acc_layout.stride[0][2],
                ),
                acc_layout.stride[1],
                acc_layout.stride[0][2] * 2,
            ),
        )

    @staticmethod
    @cute.jit
    def make_acc_tensor_mn_view(acc: cute.Tensor) -> cute.Tensor:
        # ((2, 2, N/8), MMA_M, MMA_N) -> ((2, MMA_M), ((2, N/8), MMA_N))
        acc_layout = acc.layout
        acc_layout_mn = cute.make_layout(
            (
                (acc_layout.shape[0][1], acc_layout.shape[1]),
                (
                    (acc_layout.shape[0][0], acc_layout.shape[0][2]),
                    acc_layout.shape[2],
                ),
            ),
            stride=(
                (acc_layout.stride[0][1], acc_layout.stride[1]),
                (
                    (acc_layout.stride[0][0], acc_layout.stride[0][2]),
                    acc_layout.stride[2],
                ),
            ),
        )
        return cute.make_tensor(acc.iterator, acc_layout_mn)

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
        mQ: cute.Tensor,  # [total_q, qk_dim, num_qo_heads], bf16
        mK: cute.Tensor,  # [total_kv, qk_dim, num_kv_heads], bf16
        mV: cute.Tensor,  # [total_kv, vo_dim, num_kv_heads], bf16
        mQOIndptr: cute.Tensor,  # [len_indptr], int32
        mKVIndptr: cute.Tensor,  # [len_indptr], int32
        sm_scale: cute.Float32,
        mOutput: cute.Tensor,  # [total_q, vo_dim, num_qo_heads], bf16
        mLSE: cute.Tensor,  # [total_q, num_qo_heads], fp32
        max_seqlen_q: cute.Int32,
    ):
        dtype = mQ.element_type
        head_dim_qk = mQ.shape[1]
        num_qo_heads = mQ.shape[2]
        head_dim_vo = mV.shape[1]
        len_indptr = mQOIndptr.shape[0]
        sm_scale_log2 = sm_scale * LOG2_E

        smem_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            cute.nvgpu.warpgroup.SmemLayoutAtomKind.K_SW128, dtype
        )
        sQ_layout = cute.tile_to_shape(
            smem_atom,
            (self.m_block_size, head_dim_qk),
            order=(0, 1),
        )
        sK_layout = cute.tile_to_shape(
            smem_atom,
            (self.n_block_size, head_dim_qk, self.num_stages),
            order=(0, 1, 2),
        )
        sV_layout = cute.tile_to_shape(
            smem_atom,
            (self.n_block_size, head_dim_vo, self.num_stages),
            order=(0, 1, 2),
        )
        sO_layout = cute.tile_to_shape(
            smem_atom,
            (self.m_block_size, head_dim_vo),
            order=(0, 1),
        )

        tma_atom_Q, tma_tensor_Q = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
            mQ,
            sQ_layout,
            (self.m_block_size, head_dim_qk),
        )
        tma_atom_K, tma_tensor_K = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
            mK,
            cute.slice_(sK_layout, (None, None, 0)),
            (self.n_block_size, head_dim_qk),
        )
        tma_atom_V, tma_tensor_V = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
            mV,
            cute.slice_(sV_layout, (None, None, 0)),
            (self.n_block_size, head_dim_vo),
        )
        tma_atom_O, tma_tensor_O = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp(),
            mOutput,
            sO_layout,
            (self.m_block_size, head_dim_vo),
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
            (self.num_mma_warpgroups, 1, 1),
        )
        tiled_mma_PV = cute.make_tiled_mma(
            cute.nvgpu.warpgroup.MmaF16BF16Op(
                dtype,
                cute.Float32,
                (64, head_dim_vo, 16),
                cute.nvgpu.warpgroup.OperandSource.RMEM,
                cute.nvgpu.OperandMajorMode.K,
                cute.nvgpu.OperandMajorMode.MN,
            ),
            (self.num_mma_warpgroups, 1, 1),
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
            cute.make_layout((self.num_mma_warpgroups * 16, 8), stride=(8, 1)),
            cute.make_layout((1, 8)),
        )

        self.kernel(
            tma_atom_Q,
            tma_tensor_Q,
            tma_atom_K,
            tma_tensor_K,
            tma_atom_V,
            tma_tensor_V,
            tma_atom_O,
            tma_tensor_O,
            mOutput,
            mQOIndptr,
            mKVIndptr,
            sm_scale_log2,
            mLSE,
            sQ_layout,
            sK_layout,
            sV_layout,
            sO_layout,
            tiled_mma_QK,
            tiled_mma_PV,
            tiled_r2s_O,
            tiled_s2g_O,
        ).launch(
            grid=[
                cute.ceil_div(max_seqlen_q, self.m_block_size),
                len_indptr - 1,
                num_qo_heads,
            ],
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
        tma_atom_Q: cute.CopyAtom,
        tma_tensor_Q: cute.Tensor,
        tma_atom_K: cute.CopyAtom,
        tma_tensor_K: cute.Tensor,
        tma_atom_V: cute.CopyAtom,
        tma_tensor_V: cute.Tensor,
        tma_atom_O: cute.CopyAtom,
        tma_tensor_O: cute.Tensor,
        mOutput: cute.Tensor,  # [total_q, vo_dim, num_qo_heads], bf16
        mQOIndptr: cute.Tensor,  # [len_indptr], int32
        mKVIndptr: cute.Tensor,  # [len_indptr], int32
        sm_scale_log2: cute.Float32,
        mLSE: cute.Tensor,  # [total_q, num_qo_heads], fp32
        sQ_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        sO_layout: cute.ComposedLayout,
        tiled_mma_QK: cute.TiledMma,
        tiled_mma_PV: cute.TiledMma,
        tiled_r2s_O: cute.TiledCopy,
        tiled_s2g_O: cute.TiledCopy,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        lane_idx = cute.arch.lane_idx()
        m_block, batch_idx, qo_head_idx = cute.arch.block_idx()
        warp_idx = cute.arch.warp_idx()
        wg_idx = cute.arch.make_warp_uniform(warp_idx // cute.arch.WARPS_PER_WARPGROUP)
        warp_idx_in_wg = cute.arch.make_warp_uniform(warp_idx % cute.arch.WARPS_PER_WARPGROUP)

        qo_start = mQOIndptr[batch_idx]
        seqlen_q = mQOIndptr[batch_idx + 1] - qo_start
        kv_start = mKVIndptr[batch_idx]
        seqlen_kv = mKVIndptr[batch_idx + 1] - kv_start
        q_block_start = m_block * self.m_block_size
        if q_block_start >= seqlen_q:
            nvvm.exit()

        dtype = tma_atom_Q.value_type
        head_dim_qk = tma_tensor_Q.shape[1]
        head_dim_vo = tma_tensor_V.shape[1]
        num_qo_heads = tma_tensor_Q.shape[2]
        num_kv_heads = tma_tensor_K.shape[2]
        kv_head_idx = qo_head_idx // (num_qo_heads // num_kv_heads)

        smem = cutlass.utils.SmemAllocator()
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
        sV = smem.allocate_tensor(
            dtype,
            sV_layout.outer,
            byte_alignment=1024,
            swizzle=sV_layout.inner,
        )
        sVt = cute.make_tensor(
            sV.iterator,
            cute.select(sV.layout, mode=[1, 0, 2]),
        )
        sO = cute.make_tensor(sQ.iterator, sO_layout.outer)

        q_mbar = smem.allocate_array(cute.Int64, 1)
        k_full_mbars = smem.allocate_array(cute.Int64, self.num_stages)
        v_full_mbars = smem.allocate_array(cute.Int64, self.num_stages)
        k_empty_mbars = smem.allocate_array(cute.Int64, self.num_stages)
        v_empty_mbars = smem.allocate_array(cute.Int64, self.num_stages)

        if warp_idx == 0:
            with cute.arch.elect_one():
                cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_Q)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_K)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_V)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_O)
                cute.arch.mbarrier_init(q_mbar, 1)
                num_mma_warps = self.num_mma_warpgroups * cute.arch.WARPS_PER_WARPGROUP
                for s in cutlass.range_constexpr(self.num_stages):
                    cute.arch.mbarrier_init(k_full_mbars + s, 1)
                    cute.arch.mbarrier_init(v_full_mbars + s, 1)
                    cute.arch.mbarrier_init(k_empty_mbars + s, num_mma_warps)
                    cute.arch.mbarrier_init(v_empty_mbars + s, num_mma_warps)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        prefix = seqlen_kv - seqlen_q
        num_n_blocks = cute.ceil_div(
            cutlass.min(q_block_start + self.m_block_size, seqlen_q) + prefix,
            self.n_block_size,
        )

        if wg_idx == self.num_mma_warpgroups:
            cute.arch.setmaxregister_decrease(40)

            if warp_idx_in_wg == 0:
                gQ = cute.local_tile(
                    cute.domain_offset(
                        (qo_start, 0),
                        tma_tensor_Q[None, None, qo_head_idx],
                    ),
                    (self.m_block_size, head_dim_qk),
                    (m_block, 0),
                )
                gK = cute.local_tile(
                    cute.domain_offset(
                        (kv_start, 0),
                        tma_tensor_K[None, None, kv_head_idx],
                    ),
                    (self.n_block_size, head_dim_qk),
                    (None, 0),
                )
                gV = cute.local_tile(
                    cute.domain_offset(
                        (kv_start, 0),
                        tma_tensor_V[None, None, kv_head_idx],
                    ),
                    (self.n_block_size, head_dim_vo),
                    (None, 0),
                )
                tQsQ, tQgQ = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_Q,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sQ, 0, 2),
                    cute.group_modes(gQ, 0, 2),
                )
                tKsK, tKgK = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_K,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sK, 0, 2),
                    cute.group_modes(gK, 0, 2),
                )
                tVsV, tVgV = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_V,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sV, 0, 2),
                    cute.group_modes(gV, 0, 2),
                )

                q_copy_bytes = cute.size_in_bytes(dtype, sQ_layout)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(q_mbar, q_copy_bytes)
                cute.copy(
                    tma_atom_Q,
                    tQgQ,
                    tQsQ,
                    tma_bar_ptr=q_mbar,
                )

                stage = 0
                phase = 1
                k_copy_bytes = cute.size_in_bytes(
                    dtype,
                    cute.slice_(sK_layout, (None, None, 0)),
                )
                v_copy_bytes = cute.size_in_bytes(
                    dtype,
                    cute.slice_(sV_layout, (None, None, 0)),
                )
                for n_block in range(num_n_blocks):
                    cute.arch.mbarrier_wait(k_empty_mbars + stage, phase)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            k_full_mbars + stage,
                            k_copy_bytes,
                        )
                    cute.copy(
                        tma_atom_K,
                        tKgK[None, n_block],
                        tKsK[None, stage],
                        tma_bar_ptr=k_full_mbars + stage,
                    )

                    cute.arch.mbarrier_wait(v_empty_mbars + stage, phase)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            v_full_mbars + stage,
                            v_copy_bytes,
                        )
                    cute.copy(
                        tma_atom_V,
                        tVgV[None, n_block],
                        tVsV[None, stage],
                        tma_bar_ptr=v_full_mbars + stage,
                    )

                    stage += 1
                    if stage == self.num_stages:
                        stage = 0
                        phase ^= 1
        else:
            cute.arch.setmaxregister_increase(232)

            thr_mma_QK = tiled_mma_QK.get_slice(tidx)
            thr_mma_PV = tiled_mma_PV.get_slice(tidx)
            thr_r2s_O = tiled_r2s_O.get_slice(tidx)

            tSsQ = thr_mma_QK.partition_A(sQ)
            tSrQ = thr_mma_QK.make_fragment_A(tSsQ)
            tSsK = thr_mma_QK.partition_B(sK)
            tSrK = thr_mma_QK.make_fragment_B(tSsK)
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
                self.convert_layout_acc_frgA(rP.layout),
            )
            tOsVt = thr_mma_PV.partition_B(sVt)
            tOrVt = thr_mma_PV.make_fragment_B(tOsVt)
            acc_O = cute.make_rmem_tensor(
                thr_mma_PV.partition_shape_C((self.m_block_size, head_dim_vo)),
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
            if wg_idx == 1:
                cute.arch.barrier(barrier_id=3, number_of_threads=num_mma_threads)

            stage = 0
            phase = 0
            for n_block in range(num_n_blocks):
                cute.arch.mbarrier_wait(k_full_mbars + stage, phase)

                tiled_mma_QK.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
                cute.nvgpu.warpgroup.fence()
                for k_block in cutlass.range_constexpr(cute.size(tSrQ, mode=[2])):
                    cute.gemm(
                        tiled_mma_QK,
                        acc_S,
                        tSrQ[None, None, k_block],
                        tSrK[None, None, k_block, stage],
                        acc_S,
                    )
                    tiled_mma_QK.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                cute.nvgpu.warpgroup.commit_group()
                cute.nvgpu.warpgroup.wait_group(0)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(k_empty_mbars + stage)

                if wg_idx == 0:
                    cute.arch.barrier_arrive(barrier_id=3, number_of_threads=num_mma_threads)
                else:
                    cute.arch.barrier_arrive(barrier_id=2, number_of_threads=num_mma_threads)

                if q_block_start + prefix < (n_block + 1) * self.n_block_size - 1:
                    for r in cutlass.range_constexpr(cute.size(tScS_mn, mode=[0])):
                        for c in cutlass.range_constexpr(cute.size(tScS_mn, mode=[1])):
                            if (
                                n_block * self.n_block_size + tScS_mn[r, c][1]
                                > q_block_start + prefix + tScS_mn[r, c][0]
                            ):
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
                    if n_block > 0:
                        acc_O_mn[r, None] = acc_O_mn[r, None].load() * row_scale

                rP.store(acc_S.load().to(dtype))

                if wg_idx == 0:
                    cute.arch.barrier(barrier_id=2, number_of_threads=num_mma_threads)
                else:
                    cute.arch.barrier(barrier_id=3, number_of_threads=num_mma_threads)

                cute.arch.mbarrier_wait(v_full_mbars + stage, phase)
                tiled_mma_PV.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, n_block > 0)
                cute.nvgpu.warpgroup.fence()
                for k_block in cutlass.range_constexpr(cute.size(tOrP, mode=[2])):
                    cute.gemm(
                        tiled_mma_PV,
                        acc_O,
                        tOrP[None, None, k_block],
                        tOrVt[None, None, k_block, stage],
                        acc_O,
                    )
                    tiled_mma_PV.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                cute.nvgpu.warpgroup.commit_group()
                cute.nvgpu.warpgroup.wait_group(0)

                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(v_empty_mbars + stage)
                stage += 1
                if stage == self.num_stages:
                    stage = 0
                    phase ^= 1

            if wg_idx == 0:
                cute.arch.barrier_arrive(barrier_id=3, number_of_threads=num_mma_threads)

            for r in cutlass.range_constexpr(cute.size(row_sum)):
                row_sum_new = self.threadquad_reduce_sum(row_sum[r])
                inv_sum = cute.arch.rcp_approx(row_sum_new)
                acc_O_mn[r, None] = acc_O_mn[r, None].load() * inv_sum
                if lane_idx % 4 == 0:
                    query_pos = q_block_start + tScS_mn[r, 0][0]
                    if query_pos < seqlen_q:
                        mLSE[qo_start + query_pos, qo_head_idx] = row_max[
                            r
                        ] * sm_scale_log2 + cute.math.log2(row_sum_new, fastmath=True)

            cute.arch.barrier(barrier_id=1, number_of_threads=num_mma_threads)
            rO = cute.make_fragment_like(acc_O, dtype)
            rO.store(acc_O.load().to(dtype))
            tOrO_copy_view = thr_r2s_O.retile(rO)
            tOsO_copy_view = thr_r2s_O.partition_D(sO)
            cute.copy(tiled_r2s_O, tOrO_copy_view, tOsO_copy_view)
            cute.arch.fence_view_async_shared()
            cute.arch.barrier(barrier_id=1, number_of_threads=num_mma_threads)

            if q_block_start + self.m_block_size <= seqlen_q:
                if warp_idx == 0:
                    gO = cute.local_tile(
                        cute.domain_offset(
                            (qo_start, 0),
                            tma_tensor_O[None, None, qo_head_idx],
                        ),
                        (self.m_block_size, head_dim_vo),
                        (m_block, 0),
                    )
                    tOsO, tOgO = cute.nvgpu.cpasync.tma_partition(
                        tma_atom_O,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sO, 0, 2),
                        cute.group_modes(gO, 0, 2),
                    )
                    cute.copy(tma_atom_O, tOsO, tOgO)
                    cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(0)
            else:
                mO = cute.domain_offset(
                    (qo_start, 0),
                    mOutput[None, None, qo_head_idx],
                )
                mO = cute.make_tensor(
                    mO.iterator.align(16),
                    cute.make_layout(
                        (seqlen_q, head_dim_vo),
                        stride=(mO.stride[0], mO.stride[1]),
                    ),
                )
                gO = cute.local_tile(mO, (self.m_block_size, head_dim_vo), (m_block, 0))
                cO = cute.local_tile(
                    cute.make_identity_tensor(mO.shape),
                    (self.m_block_size, head_dim_vo),
                    (m_block, 0),
                )
                thr_s2g_O = tiled_s2g_O.get_slice(tidx)
                tOsO = thr_s2g_O.partition_S(sO)
                tOgO = thr_s2g_O.partition_D(gO)
                tOcO = thr_s2g_O.partition_S(cO)
                for m in cutlass.range_constexpr(cute.size(tOsO, mode=[1])):
                    if tOcO[0, m, 0][0] < seqlen_q:
                        cute.copy(
                            tiled_s2g_O,
                            tOsO[None, m, None],
                            tOgO[None, m, None],
                        )


# q, k, v, mQOIndptr, mKVIndptr, mOutput, mLSE are tensors on the GPU
@cute.jit
def solve(
    q: cute.Tensor,  # [total_q, num_qo_heads, qk_dim], bf16
    k: cute.Tensor,  # [total_kv, num_kv_heads, qk_dim], bf16
    v: cute.Tensor,  # [total_kv, num_kv_heads, vo_dim], bf16
    qo_indptr: cute.Tensor,  # [len_indptr], int32
    kv_indptr: cute.Tensor,  # [len_indptr], int32
    sm_scale: cute.Float32,
    output: cute.Tensor,  # [total_q, num_qo_heads, vo_dim], bf16
    lse: cute.Tensor,  # [total_q, num_qo_heads], fp32
    total_q: cute.Int32,
    num_qo_heads: cute.Int32,
    total_kv: cute.Int32,
    num_kv_heads: cute.Int32,
    len_indptr: cute.Int32,
    max_seqlen_q: cute.Int32,
    max_seqlen_k: cute.Int32,
):
    arch = BaseDSL._get_dsl().get_arch_enum()
    if cutlass.const_expr(arch == Arch.sm_90a):
        num_qo_heads = q.shape[1]
        head_dim_qk = q.shape[2]
        num_kv_heads = k.shape[1]
        head_dim_vo = v.shape[2]

        q = cute.make_tensor(
            q.iterator,
            cute.make_layout(
                (total_q, head_dim_qk, num_qo_heads),
                stride=(num_qo_heads * head_dim_qk, 1, head_dim_qk),
            ),
        )
        k = cute.make_tensor(
            k.iterator,
            cute.make_layout(
                (total_kv, head_dim_qk, num_kv_heads),
                stride=(num_kv_heads * head_dim_qk, 1, head_dim_qk),
            ),
        )
        v = cute.make_tensor(
            v.iterator,
            cute.make_layout(
                (total_kv, head_dim_vo, num_kv_heads),
                stride=(num_kv_heads * head_dim_vo, 1, head_dim_vo),
            ),
        )
        output = cute.make_tensor(
            output.iterator,
            cute.make_layout(
                (total_q, head_dim_vo, num_qo_heads),
                stride=(num_qo_heads * head_dim_vo, 1, head_dim_vo),
            ),
        )
        op = MLARaggedPrefillSm90()
    else:
        op = MLARaggedPrefillSm80()
    op(
        q,
        k,
        v,
        qo_indptr,
        kv_indptr,
        sm_scale,
        output,
        lse,
        max_seqlen_q,
    )
