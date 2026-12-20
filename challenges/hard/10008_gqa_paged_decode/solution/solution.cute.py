import cutlass
import cutlass.cute as cute

LOG2_E = 1.4426950408889634


class GQAPagedDecodeSm80:
    def __init__(
        self,
        m_block_size: int = 16,
        n_block_size: int = 64,
        num_threads: int = 128,
    ):
        self.m_block_size = m_block_size
        self.n_block_size = n_block_size
        self.num_threads = num_threads
        self.num_warps = num_threads // 32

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
        q: cute.Tensor,  # [batch_size, num_qo_heads, head_dim], bf16
        k_cache: cute.Tensor,  # [num_pages, page_size, num_kv_heads, head_dim], bf16
        v_cache: cute.Tensor,  # [num_pages, page_size, num_kv_heads, head_dim], bf16
        kv_indptr: cute.Tensor,  # [len_indptr], int32
        kv_indices: cute.Tensor,  # [num_kv_indices], int32
        kv_last_page_len: cute.Tensor,  # [batch_size], int32
        sm_scale: cute.Float32,
        output: cute.Tensor,  # [batch_size, num_qo_heads, head_dim], bf16
        lse: cute.Tensor,  # [batch_size, num_qo_heads], fp32
        batch_size: cute.Int32,
        num_qo_heads: cute.Int32,
        head_dim: cute.Int32,
        num_pages: cute.Int32,
        num_kv_heads: cute.Int32,
        len_indptr: cute.Int32,
        num_kv_indices: cute.Int32,
    ):
        dtype = q.element_type
        head_dim = output.shape[2]
        sm_scale_log2 = sm_scale * LOG2_E
        group_size = num_qo_heads // num_kv_heads

        sQ_layout = cute.make_layout((self.m_block_size, head_dim), stride=(head_dim, 1))
        sKV_layout = cute.make_layout((self.n_block_size, head_dim), stride=(head_dim, 1))
        sP_layout = cute.make_layout(
            (self.m_block_size, self.n_block_size), stride=(self.n_block_size, 1)
        )
        sRed_layout = cute.make_layout(
            (self.m_block_size, self.num_warps), stride=(self.num_warps, 1)
        )

        tiled_g2s_QKV = cute.make_tiled_copy_tv(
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
            permutation_mnk=(16, 64, 16),
        )
        tiled_s2r_QP = cute.make_tiled_copy_A(
            cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), dtype),
            tiled_mma,
        )
        tiled_s2r_K = cute.make_tiled_copy_B(
            cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), dtype),
            tiled_mma,
        )
        tiled_s2r_Vt = cute.make_tiled_copy_B(
            cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 4), dtype),
            tiled_mma,
        )
        tiled_r2s_PO = cute.make_tiled_copy_C(
            cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), dtype),
            tiled_mma,
        )
        tiled_s2g_O = cute.make_tiled_copy_tv(
            cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                dtype,
                num_bits_per_copy=128,
            ),
            cute.make_layout((16, 8), stride=(8, 1)),
            cute.make_layout((1, 8)),
        )

        self.kernel(
            q,
            k_cache,
            v_cache,
            kv_indptr,
            kv_indices,
            kv_last_page_len,
            sm_scale_log2,
            output,
            lse,
            sQ_layout,
            sKV_layout,
            sP_layout,
            sRed_layout,
            tiled_g2s_QKV,
            tiled_mma,
            tiled_s2r_QP,
            tiled_s2r_K,
            tiled_s2r_Vt,
            tiled_r2s_PO,
            tiled_s2g_O,
        ).launch(
            grid=[
                cute.ceil_div(group_size, self.m_block_size),
                batch_size,
                num_kv_heads,
            ],
            block=[self.num_threads, 1, 1],
        )

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,  # [batch_size, num_qo_heads, head_dim], bf16
        mK_cache: cute.Tensor,  # [num_pages, page_size, num_kv_heads, head_dim], bf16
        mV_cache: cute.Tensor,  # [num_pages, page_size, num_kv_heads, head_dim], bf16
        mKV_indptr: cute.Tensor,  # [len_indptr], int32
        mKV_indices: cute.Tensor,  # [num_kv_indices], int32
        mKV_last_page_len: cute.Tensor,  # [batch_size], int32
        sm_scale_log2: cute.Float32,
        mO: cute.Tensor,  # [batch_size, num_qo_heads, head_dim], bf16
        mLse: cute.Tensor,  # [batch_size, num_qo_heads], fp32
        sQ_layout: cute.Layout,
        sKV_layout: cute.Layout,
        sP_layout: cute.Layout,
        sRed_layout: cute.Layout,
        tiled_g2s_QKV: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
        tiled_s2r_QP: cute.TiledCopy,
        tiled_s2r_K: cute.TiledCopy,
        tiled_s2r_Vt: cute.TiledCopy,
        tiled_r2s_PO: cute.TiledCopy,
        tiled_s2g_O: cute.TiledCopy,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.warp_idx()
        lane_idx = cute.arch.lane_idx()
        m_block, batch_idx, kv_head_idx = cute.arch.block_idx()

        dtype = mQ.element_type
        num_total_pages = mK_cache.shape[0]
        page_size = mK_cache.shape[1]
        head_dim = mK_cache.shape[3]
        num_qo_heads = mQ.shape[1]
        num_kv_heads = mK_cache.shape[2]
        group_size = num_qo_heads // num_kv_heads

        smem = cutlass.utils.SmemAllocator()
        sQ = smem.allocate_tensor(dtype, sQ_layout, byte_alignment=16)
        sK = smem.allocate_tensor(dtype, sKV_layout, byte_alignment=16)
        sP = smem.allocate_tensor(dtype, sP_layout, byte_alignment=16)
        sV = smem.allocate_tensor(dtype, sKV_layout, byte_alignment=16)
        sVt = cute.make_tensor(sV.iterator, cute.select(sV.layout, mode=[1, 0]))
        sO = sQ
        sRed = smem.allocate_tensor(cute.Float32, sRed_layout, byte_alignment=16)

        mQ = cute.domain_offset((batch_idx, kv_head_idx * group_size, 0), mQ)
        mQ = cute.make_tensor(
            mQ.iterator.align(16),
            cute.make_layout(
                (group_size, head_dim),
                stride=(mQ.stride[1], mQ.stride[2]),
            ),
        )
        mK_paged = cute.domain_offset((0, 0, kv_head_idx, 0), mK_cache)
        mK_paged = cute.make_tensor(
            mK_paged.iterator.align(16),
            cute.make_layout(
                (page_size, head_dim, num_total_pages),
                stride=(mK_paged.stride[1], mK_paged.stride[3], mK_paged.stride[0]),
            ),
        )
        mV_paged = cute.domain_offset((0, 0, kv_head_idx, 0), mV_cache)
        mV_paged = cute.make_tensor(
            mV_paged.iterator.align(16),
            cute.make_layout(
                (page_size, head_dim, num_total_pages),
                stride=(mV_paged.stride[1], mV_paged.stride[3], mV_paged.stride[0]),
            ),
        )
        mO = cute.domain_offset((batch_idx, kv_head_idx * group_size, 0), mO)
        mO = cute.make_tensor(
            mO.iterator.align(16),
            cute.make_layout(
                (group_size, head_dim),
                stride=(mO.stride[1], mO.stride[2]),
            ),
        )

        gQ = cute.local_tile(mQ, (self.m_block_size, head_dim), (m_block, 0))
        gK = cute.local_tile(mK_paged, (self.n_block_size, head_dim), (0, 0, None))
        gV = cute.local_tile(mV_paged, (self.n_block_size, head_dim), (0, 0, None))
        gO = cute.local_tile(mO, (self.m_block_size, head_dim), (m_block, 0))
        cQO = cute.local_tile(
            cute.make_identity_tensor(mQ.shape),
            (self.m_block_size, head_dim),
            (m_block, 0),
        )
        shape_S = (self.m_block_size, self.n_block_size)
        cS = cute.make_identity_tensor(shape_S)

        thr_g2s_QKV = tiled_g2s_QKV.get_slice(tidx)
        thr_mma = tiled_mma.get_slice(tidx)
        thr_s2r_QP = tiled_s2r_QP.get_slice(tidx)
        thr_s2r_K = tiled_s2r_K.get_slice(tidx)
        thr_s2r_Vt = tiled_s2r_Vt.get_slice(tidx)
        thr_r2s_PO = tiled_r2s_PO.get_slice(tidx)
        thr_s2g_O = tiled_s2g_O.get_slice(tidx)

        tQgQ = thr_g2s_QKV.partition_S(gQ)
        tQsQ = thr_g2s_QKV.partition_D(sQ)
        tKsK = thr_g2s_QKV.partition_D(sK)
        tVsV = thr_g2s_QKV.partition_D(sV)
        tQOcQO = thr_g2s_QKV.partition_S(cQO)

        tSsQ = thr_mma.partition_A(sQ)
        tSrQ = thr_mma.make_fragment_A(tSsQ)
        tSsK = thr_mma.partition_B(sK)
        tSrK = thr_mma.make_fragment_B(tSsK)
        acc_S = cute.make_rmem_tensor(
            thr_mma.partition_shape_C(shape_S),
            cute.Float32,
        )
        acc_S_mn = self.make_acc_tensor_mn_view(acc_S)
        tScS_mn = self.make_acc_tensor_mn_view(thr_mma.partition_C(cS))

        tPsP = thr_mma.partition_A(sP)
        tPrP = thr_mma.make_fragment_A(tPsP)
        tOsVt = thr_mma.partition_B(sVt)
        tOrVt = thr_mma.make_fragment_B(tOsVt)
        acc_O = thr_mma.make_fragment_C(thr_mma.partition_C(gO))
        acc_O.fill(0.0)
        acc_O_mn = self.make_acc_tensor_mn_view(acc_O)

        tSsQ_copy_view = thr_s2r_QP.partition_S(sQ)
        tSrQ_copy_view = thr_s2r_QP.retile(tSrQ)
        tSsK_copy_view = thr_s2r_K.partition_S(sK)
        tSrK_copy_view = thr_s2r_K.retile(tSrK)
        tPsP_copy_view = thr_s2r_QP.partition_S(sP)
        tPrP_copy_view = thr_s2r_QP.retile(tPrP)
        tOsVt_copy_view = thr_s2r_Vt.partition_S(sVt)
        tOrVt_copy_view = thr_s2r_Vt.retile(tOrVt)

        rO = cute.make_fragment_like(acc_O, dtype)
        tOrO_copy_view = thr_r2s_PO.retile(rO)
        tOsO_copy_view = thr_r2s_PO.partition_D(sO)

        tOsO = thr_s2g_O.partition_S(sO)
        tOgO = thr_s2g_O.partition_D(gO)

        row_max = cute.make_rmem_tensor(
            (cute.size(acc_S_mn.shape[0]),),
            cute.Float32,
        )
        row_max.fill(-cute.Float32.inf)
        row_sum = cute.make_rmem_tensor_like(row_max)
        row_sum.fill(0.0)

        for m in cutlass.range_constexpr(cute.size(tQsQ.shape[1])):
            if tQOcQO[0, m, 0][0] < group_size:
                cute.copy(
                    tiled_g2s_QKV,
                    tQgQ[None, m, None],
                    tQsQ[None, m, None],
                )

        kv_start = mKV_indptr[batch_idx]
        kv_end = mKV_indptr[batch_idx + 1]
        first_page_id = mKV_indices[kv_start]
        tKgK = thr_g2s_QKV.partition_S(gK[None, None, first_page_id])
        cute.copy(tiled_g2s_QKV, tKgK, tKsK)
        cute.arch.cp_async_commit_group()

        num_kv_pages = kv_end - kv_start
        for n_block in range(num_kv_pages):
            acc_S.fill(0.0)
            page_id = mKV_indices[kv_start + n_block]
            tVgV = thr_g2s_QKV.partition_S(gV[None, None, page_id])
            cute.copy(
                tiled_g2s_QKV,
                tVgV,
                tVsV,
            )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
            cute.arch.sync_threads()

            cute.copy(
                tiled_s2r_QP,
                tSsQ_copy_view[None, None, 0],
                tSrQ_copy_view[None, None, 0],
            )
            cute.copy(
                tiled_s2r_K,
                tSsK_copy_view[None, None, 0],
                tSrK_copy_view[None, None, 0],
            )
            for k_tile in cutlass.range_constexpr(cute.size(tSsQ_copy_view.shape[2])):
                next_k_tile = k_tile + 1
                if next_k_tile < cute.size(tSsQ_copy_view.shape[2]):
                    cute.copy(
                        tiled_s2r_QP,
                        tSsQ_copy_view[None, None, next_k_tile],
                        tSrQ_copy_view[None, None, next_k_tile],
                    )
                    cute.copy(
                        tiled_s2r_K,
                        tSsK_copy_view[None, None, next_k_tile],
                        tSrK_copy_view[None, None, next_k_tile],
                    )
                cute.gemm(
                    tiled_mma,
                    acc_S,
                    tSrQ[None, None, k_tile],
                    tSrK[None, None, k_tile],
                    acc_S,
                )

            cute.arch.sync_threads()
            if n_block == num_kv_pages - 1:
                for r in cutlass.range_constexpr(cute.size(tScS_mn.shape[0])):
                    for c in cutlass.range_constexpr(cute.size(tScS_mn.shape[1])):
                        if tScS_mn[r, c][1] > mKV_last_page_len[batch_idx] - 1:
                            acc_S_mn[r, c] = -cutlass.Float32.inf

            for r in cutlass.range_constexpr(cute.size(row_max)):
                row = tScS_mn[r, 0][0]
                row_max_warp = self.threadquad_reduce_max(
                    acc_S_mn[r, None].load().reduce(cute.ReductionOp.MAX, row_max[r], 0)
                )
                if lane_idx % 4 == 0:
                    sRed[row, warp_idx] = row_max_warp

            cute.arch.sync_threads()
            if n_block + 1 < num_kv_pages:
                next_page_id = mKV_indices[kv_start + n_block + 1]
                cute.copy(
                    thr_g2s_QKV,
                    thr_g2s_QKV.partition_S(gK[None, None, next_page_id]),
                    tKsK,
                )
            cute.arch.cp_async_commit_group()

            for r in cutlass.range_constexpr(cute.size(row_max)):
                row = tScS_mn[r, 0][0]
                s = acc_S_mn[r, None].load()
                row_max_cta = -cute.Float32.inf
                for w in cutlass.range_constexpr(self.num_warps):
                    row_max_cta = cute.arch.fmax(row_max_cta, sRed[row, w])
                row_max_prev = row_max[r]
                row_max[r] = row_max_cta

                p = cute.math.exp2(
                    (s - row_max_cta) * sm_scale_log2,
                    fastmath=True,
                )
                acc_S_mn[r, None] = p

                row_scale = cute.math.exp2(
                    (row_max_prev - row_max_cta) * sm_scale_log2,
                    fastmath=True,
                )
                row_sum[r] = p.reduce(cute.ReductionOp.ADD, row_sum[r] * row_scale, 0)
                acc_O_mn[r, None] = acc_O_mn[r, None].load() * row_scale

            rP = cute.make_fragment_like(acc_S, dtype)
            rP.store(acc_S.load().to(dtype))
            cute.copy(
                tiled_r2s_PO,
                thr_r2s_PO.retile(rP),
                thr_r2s_PO.partition_D(sP),
            )

            cute.arch.cp_async_wait_group(1)
            cute.arch.sync_threads()

            cute.copy(
                tiled_s2r_QP,
                tPsP_copy_view[None, None, 0],
                tPrP_copy_view[None, None, 0],
            )
            cute.copy(
                tiled_s2r_Vt,
                tOsVt_copy_view[None, None, 0],
                tOrVt_copy_view[None, None, 0],
            )
            for k_tile in cutlass.range_constexpr(cute.size(tOsVt_copy_view.shape[2])):
                next_k_tile = k_tile + 1
                if next_k_tile < cute.size(tOsVt_copy_view.shape[2]):
                    cute.copy(
                        tiled_s2r_QP,
                        tPsP_copy_view[None, None, next_k_tile],
                        tPrP_copy_view[None, None, next_k_tile],
                    )
                    cute.copy(
                        tiled_s2r_Vt,
                        tOsVt_copy_view[None, None, next_k_tile],
                        tOrVt_copy_view[None, None, next_k_tile],
                    )
                cute.gemm(
                    tiled_mma,
                    acc_O,
                    tPrP[None, None, k_tile],
                    tOrVt[None, None, k_tile],
                    acc_O,
                )
            cute.arch.sync_threads()

        cute.arch.cp_async_wait_group(0)

        for r in cutlass.range_constexpr(cute.size(row_sum)):
            row = tScS_mn[r, 0][0]
            row_sum_warp = self.threadquad_reduce_sum(row_sum[r])
            if lane_idx % 4 == 0:
                sRed[row, warp_idx] = row_sum_warp
        cute.arch.sync_threads()

        for r in cutlass.range_constexpr(cute.size(row_sum)):
            row = tScS_mn[r, 0][0]
            row_sum_cta = cute.Float32(0.0)
            for w in cutlass.range_constexpr(self.num_warps):
                row_sum_cta += sRed[row, w]
            inv_sum = cute.Float32(0.0)
            if row_sum_cta > cute.Float32(0.0):
                inv_sum = cute.arch.rcp_approx(row_sum_cta)
            acc_O_mn[r, None] = acc_O_mn[r, None].load() * inv_sum
            if row + m_block * self.m_block_size < group_size:
                if lane_idx % 4 == 0:
                    mLse[
                        batch_idx, kv_head_idx * group_size + row + m_block * self.m_block_size
                    ] = row_max[r] * sm_scale_log2 + cute.math.log2(row_sum_cta, fastmath=True)

        rO.store(acc_O.load().to(dtype))
        cute.copy(tiled_r2s_PO, tOrO_copy_view, tOsO_copy_view)
        cute.arch.sync_threads()

        for m in cutlass.range_constexpr(tOsO.shape[1]):
            if tQOcQO[0, m, 0][0] < group_size:
                cute.copy(
                    tiled_s2g_O,
                    tOsO[None, m, None],
                    tOgO[None, m, None],
                )


# q, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len, output, lse are tensors on the GPU
@cute.jit
def solve(
    q: cute.Tensor,  # [batch_size, num_qo_heads, head_dim], bf16
    k_cache: cute.Tensor,  # [num_pages, page_size, num_kv_heads, head_dim], bf16
    v_cache: cute.Tensor,  # [num_pages, page_size, num_kv_heads, head_dim], bf16
    kv_indptr: cute.Tensor,  # [len_indptr], int32
    kv_indices: cute.Tensor,  # [num_kv_indices], int32
    kv_last_page_len: cute.Tensor,  # [batch_size], int32
    sm_scale: cute.Float32,
    output: cute.Tensor,  # [batch_size, num_qo_heads, head_dim], bf16
    lse: cute.Tensor,  # [batch_size, num_qo_heads], fp32
    batch_size: cute.Int32,
    num_qo_heads: cute.Int32,
    head_dim: cute.Int32,
    num_pages: cute.Int32,
    num_kv_heads: cute.Int32,
    len_indptr: cute.Int32,
    num_kv_indices: cute.Int32,
):
    op = GQAPagedDecodeSm80()
    op(
        q,
        k_cache,
        v_cache,
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        sm_scale,
        output,
        lse,
        batch_size,
        num_qo_heads,
        head_dim,
        num_pages,
        num_kv_heads,
        len_indptr,
        num_kv_indices,
    )
