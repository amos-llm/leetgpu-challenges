import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import nvvm

LOG2_E = 1.4426950408889634


class GQARaggedPrefillSm80:
    def __init__(
        self,
        m_block_size: int = 64,
        n_block_size: int = 64,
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
        tKVcKV: cute.Tensor,
        seqlen_kv: cute.Int32,
        n_block: cute.Int32,
    ) -> cute.Tensor:
        tKVpKV = cute.make_rmem_tensor(
            cute.make_layout(
                (
                    cute.size(tKVcKV, mode=[0, 1]),
                    cute.size(tKVcKV, mode=[1]),
                    cute.size(tKVcKV, mode=[2]),
                ),
                stride=(0, 1, 0),
            ),
            cute.Boolean,
        )
        for n in cutlass.range_constexpr(cute.size(tKVcKV, mode=[1])):
            tKVpKV[0, n, 0] = tKVcKV[0, n, 0, n_block][0] < seqlen_kv
        return tKVpKV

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
        mQ: cute.Tensor,  # [total_q, num_qo_heads, head_dim], bf16
        mK: cute.Tensor,  # [total_kv, num_kv_heads, head_dim], bf16
        mV: cute.Tensor,  # [total_kv, num_kv_heads, head_dim], bf16
        mQOIndptr: cute.Tensor,  # [len_indptr], int32
        mKVIndptr: cute.Tensor,  # [len_indptr], int32
        sm_scale: cute.Float32,
        mOutput: cute.Tensor,  # [total_q, num_qo_heads, head_dim], bf16
        mLSE: cute.Tensor,  # [total_q, num_qo_heads], fp32
        max_seqlen_q: cute.Int32,
    ):
        dtype = mQ.element_type
        num_qo_heads, head_dim = mOutput.shape[1], mOutput.shape[2]
        len_indptr = mQOIndptr.shape[0]
        sm_scale_log2 = sm_scale * LOG2_E

        smem_atom = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3),
            0,
            cute.make_layout((8, 64), stride=(64, 1)),
        )
        sQ_layout = cute.tile_to_shape(
            smem_atom,
            (self.m_block_size, head_dim),
            order=(0, 1),
        )
        sKV_layout = cute.tile_to_shape(
            smem_atom,
            (self.n_block_size, head_dim),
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
                )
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
            sKV_layout,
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
        mQ: cute.Tensor,  # [total_q, num_qo_heads, head_dim], bf16
        mK: cute.Tensor,  # [total_kv, num_kv_heads, head_dim], bf16
        mV: cute.Tensor,  # [total_kv, num_kv_heads, head_dim], bf16
        mQOIndptr: cute.Tensor,  # [len_indptr], int32
        mKVIndptr: cute.Tensor,  # [len_indptr], int32
        sm_scale_log2: cute.Float32,
        mOutput: cute.Tensor,  # [total_q, num_qo_heads, head_dim], bf16
        mLSE: cute.Tensor,  # [total_q, num_qo_heads], fp32
        sQ_layout: cute.ComposedLayout,
        sKV_layout: cute.ComposedLayout,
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
        kv_head_idx = qo_head_idx // (mQ.shape[1] // mK.shape[1])

        qo_start = mQOIndptr[batch_idx]
        seqlen_q = mQOIndptr[batch_idx + 1] - qo_start
        kv_start = mKVIndptr[batch_idx]
        seqlen_kv = mKVIndptr[batch_idx + 1] - kv_start
        q_block_start = m_block * self.m_block_size
        if q_block_start >= seqlen_q:
            nvvm.exit()

        dtype = mQ.element_type
        head_dim = mOutput.shape[2]

        smem = cutlass.utils.SmemAllocator()
        sQ = smem.allocate_tensor(
            dtype, sQ_layout.outer, byte_alignment=1024, swizzle=sQ_layout.inner
        )
        sK = smem.allocate_tensor(
            dtype, sKV_layout.outer, byte_alignment=1024, swizzle=sKV_layout.inner
        )
        sV = smem.allocate_tensor(
            dtype, sKV_layout.outer, byte_alignment=1024, swizzle=sKV_layout.inner
        )
        sVt = cute.make_tensor(sV.iterator, cute.select(sV.layout, mode=[1, 0]))
        sO = sQ

        mQ = cute.domain_offset((qo_start, qo_head_idx, 0), mQ)
        mQ = cute.make_tensor(
            mQ.iterator.align(16),
            cute.make_layout(
                (seqlen_q, head_dim),
                stride=(mQ.stride[0], mQ.stride[2]),
            ),
        )
        mK = cute.domain_offset((kv_start, kv_head_idx, 0), mK)
        mK = cute.make_tensor(
            mK.iterator.align(16),
            cute.make_layout(
                (seqlen_kv, head_dim),
                stride=(mK.stride[0], mK.stride[2]),
            ),
        )
        mV = cute.domain_offset((kv_start, kv_head_idx, 0), mV)
        mV = cute.make_tensor(
            mV.iterator.align(16),
            cute.make_layout(
                (seqlen_kv, head_dim),
                stride=(mV.stride[0], mV.stride[2]),
            ),
        )
        mOutput = cute.domain_offset((qo_start, qo_head_idx, 0), mOutput)
        mOutput = cute.make_tensor(
            mOutput.iterator.align(16),
            cute.make_layout(
                (seqlen_q, head_dim),
                stride=(mOutput.stride[0], mOutput.stride[2]),
            ),
        )

        gQ = cute.local_tile(mQ, (self.m_block_size, head_dim), (m_block, 0))
        gK = cute.local_tile(mK, (self.n_block_size, head_dim), (None, 0))
        gV = cute.local_tile(mV, (self.n_block_size, head_dim), (None, 0))
        gO = cute.local_tile(mOutput, (self.m_block_size, head_dim), (m_block, 0))
        cQO = cute.local_tile(
            cute.make_identity_tensor(mQ.shape),
            (self.m_block_size, head_dim),
            (m_block, 0),
        )
        cKV = cute.local_tile(
            cute.make_identity_tensor(mK.shape),
            (self.n_block_size, head_dim),
            (None, 0),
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
        tKgK = thr_g2s_QKV.partition_S(gK)
        tVgV = thr_g2s_QKV.partition_S(gV)
        tQsQ = thr_g2s_QKV.partition_D(sQ)
        tKsK = thr_g2s_QKV.partition_D(sK)
        tVsV = thr_g2s_QKV.partition_D(sV)
        tQOcQO = thr_g2s_QKV.partition_S(cQO)
        tKVcKV = thr_g2s_QKV.partition_S(cKV)

        tSsQ = thr_mma.partition_A(sQ)
        tSrQ = thr_mma.make_fragment_A(tSsQ)
        tSsK = thr_mma.partition_B(sK)
        tSrK = thr_mma.make_fragment_B(tSsK)
        acc_S = cute.make_rmem_tensor(
            thr_mma.partition_shape_C(shape_S),
            cute.Float32,
        )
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

        row_max = cute.make_rmem_tensor(
            (cute.size(acc_S_mn, mode=[0]),),
            cute.Float32,
        )
        row_max.fill(-cute.Float32.inf)
        row_sum = cute.make_rmem_tensor_like(row_max)
        row_sum.fill(0.0)

        for m in cutlass.range_constexpr(cute.size(tQsQ, mode=[1])):
            if tQOcQO[0, m, 0][0] < seqlen_q:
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
        tKVpKV = self.make_kv_pred(tKVcKV, seqlen_kv, last_n_block)
        cute.copy(
            tiled_g2s_QKV,
            tKgK[None, None, None, last_n_block],
            tKsK,
            pred=tKVpKV,
        )
        cute.arch.cp_async_commit_group()

        for n_block in range(last_n_block, -1, -1):
            acc_S.fill(0.0)
            if n_block == last_n_block:
                cute.copy(
                    tiled_g2s_QKV,
                    tVgV[None, None, None, n_block],
                    tVsV,
                    pred=tKVpKV,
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
                row_max_prev = row_max[r]
                row_max[r] = row_max_cur

                p = cute.math.exp2(
                    (s - row_max_cur) * sm_scale_log2,
                    fastmath=True,
                )
                acc_S_mn[r, None] = p

                row_scale = cute.math.exp2(
                    (row_max_prev - row_max_cur) * sm_scale_log2,
                    fastmath=True,
                )
                row_sum[r] = p.reduce(cute.ReductionOp.ADD, row_sum[r] * row_scale, 0)
                acc_O_mn[r, None] = acc_O_mn[r, None].load() * row_scale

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
            inv_sum = cute.arch.rcp_approx(row_sum_new)
            acc_O_mn[r, None] = acc_O_mn[r, None].load() * inv_sum
            if lane_idx % 4 == 0:
                query_pos = q_block_start + tScS_mn[r, 0][0]
                if query_pos < seqlen_q:
                    mLSE[qo_start + query_pos, qo_head_idx] = row_max[r] * sm_scale_log2 + (
                        cute.math.log2(row_sum_new, fastmath=True)
                    )

        rO.store(acc_O.load().to(dtype))
        cute.copy(tiled_r2s_O, tOrO_copy_view, tOsO_copy_view)
        cute.arch.sync_threads()

        for m in cutlass.range_constexpr(cute.size(tOsO, mode=[1])):
            if tQOcQO[0, m, 0][0] < seqlen_q:
                cute.copy(
                    tiled_s2g_O,
                    tOsO[None, m, None],
                    tOgO[None, m, None],
                )


# q, k, v, mQOIndptr, mKVIndptr, mOutput, mLSE are tensors on the GPU
@cute.jit
def solve(
    q: cute.Tensor,  # [total_q, num_qo_heads, head_dim], bf16
    k: cute.Tensor,  # [total_kv, num_kv_heads, head_dim], bf16
    v: cute.Tensor,  # [total_kv, num_kv_heads, head_dim], bf16
    qo_indptr: cute.Tensor,  # [len_indptr], int32
    kv_indptr: cute.Tensor,  # [len_indptr], int32
    sm_scale: cute.Float32,
    output: cute.Tensor,  # [total_q, num_qo_heads, head_dim], bf16
    lse: cute.Tensor,  # [total_q, num_qo_heads], fp32
    total_q: cute.Int32,
    num_qo_heads: cute.Int32,
    head_dim: cute.Int32,
    total_kv: cute.Int32,
    num_kv_heads: cute.Int32,
    len_indptr: cute.Int32,
    max_seqlen_q: cute.Int32,
    max_seqlen_k: cute.Int32,
):
    op = GQARaggedPrefillSm80()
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
