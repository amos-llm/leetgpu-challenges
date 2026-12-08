import cutlass
import cutlass.cute as cute

M_BLOCK_SIZE = 64
N_BLOCK_SIZE = 64
THREADS = 128
LOG2_E = 1.4426950408889634


@cute.jit
def make_acc_tensor_mn_view(acc: cute.Tensor) -> cute.Tensor:
    acc_layout_col_major = cute.make_layout(acc.layout.shape)
    acc_layout_mn = cute.make_layout(
        (
            (acc_layout_col_major.shape[0][1], acc_layout_col_major.shape[1]),
            (acc_layout_col_major.shape[0][0], acc_layout_col_major.shape[2]),
        ),
        stride=(
            (acc_layout_col_major.stride[0][1], acc_layout_col_major.stride[1]),
            (acc_layout_col_major.stride[0][0], acc_layout_col_major.stride[2]),
        ),
    )
    acc_layout_mn = cute.composition(acc.layout, acc_layout_mn)
    return cute.make_tensor(acc.iterator, acc_layout_mn)


@cute.jit
def threadquad_reduce_max(val: cute.Float32) -> cute.Float32:
    val = cute.arch.fmax(val, cute.arch.shuffle_sync_bfly(val, offset=2))
    val = cute.arch.fmax(val, cute.arch.shuffle_sync_bfly(val, offset=1))
    return val


@cute.jit
def threadquad_reduce_sum(val: cute.Float32) -> cute.Float32:
    val += cute.arch.shuffle_sync_bfly(val, offset=2)
    val += cute.arch.shuffle_sync_bfly(val, offset=1)
    return val


@cute.kernel
def gqa_ragged_prefill_kernel(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mCuSeqlensQ: cute.Tensor,
    mCuSeqlensK: cute.Tensor,
    softmax_scale_log2: cute.Float32,
    mO: cute.Tensor,
    mLse: cute.Tensor,
    sQ_layout: cute.Layout,
    sKV_layout: cute.Layout,
    gmem_tiled_copy_QKV: cute.TiledCopy,
    gmem_tiled_copy_O: cute.TiledCopy,
    tiled_mma: cute.TiledMma,
    smem_tiled_copy_Q: cute.TiledCopy,
    smem_tiled_copy_K: cute.TiledCopy,
    smem_tiled_copy_Vt: cute.TiledCopy,
    smem_tiled_copy_O: cute.TiledCopy,
):
    tidx, _, _ = cute.arch.thread_idx()
    m_block, batch_idx, head_idx = cute.arch.block_idx()

    dtype = mQ.element_type
    head_dim = mO.shape[2]

    smem = cutlass.utils.SmemAllocator()
    sQ = smem.allocate_tensor(dtype, sQ_layout, byte_alignment=16)
    sK = smem.allocate_tensor(dtype, sKV_layout, byte_alignment=16)
    sV = smem.allocate_tensor(dtype, sKV_layout, byte_alignment=16)
    sVt = cute.make_tensor(sV.iterator, cute.select(sV.layout, mode=[1, 0]))

    q_offset = mCuSeqlensQ[batch_idx]
    seqlen_q = mCuSeqlensQ[batch_idx + 1] - q_offset
    kv_offset = mCuSeqlensK[batch_idx]
    seqlen_kv = mCuSeqlensK[batch_idx + 1] - kv_offset
    kv_head_idx = head_idx // (mQ.shape[1] // mK.shape[1])

    mQ = cute.make_tensor(
        (mQ.iterator + q_offset * mQ.stride[0] + head_idx * mQ.stride[1]).align(16),
        cute.make_layout(
            (seqlen_q, head_dim),
            stride=(mQ.stride[0], mQ.stride[2]),
        ),
    )
    mK = cute.make_tensor(
        (mK.iterator + kv_offset * mK.stride[0] + kv_head_idx * mK.stride[1]).align(16),
        cute.make_layout(
            (seqlen_kv, head_dim),
            stride=(mK.stride[0], mK.stride[2]),
        ),
    )
    mV = cute.make_tensor(
        (mV.iterator + kv_offset * mV.stride[0] + kv_head_idx * mV.stride[1]).align(16),
        cute.make_layout(
            (seqlen_kv, head_dim),
            stride=(mV.stride[0], mV.stride[2]),
        ),
    )
    mO = cute.make_tensor(
        (mO.iterator + q_offset * mO.stride[0] + head_idx * mO.stride[1]).align(16),
        cute.make_layout(
            (seqlen_q, head_dim),
            stride=(mO.stride[0], mO.stride[2]),
        ),
    )

    mcQO = cute.make_identity_tensor(mQ.shape)
    mcKV = cute.make_identity_tensor(mK.shape)
    mcS = cute.make_identity_tensor((seqlen_q, seqlen_kv))

    gQ = cute.local_tile(mQ, (M_BLOCK_SIZE, head_dim), (m_block, 0))
    gK = cute.local_tile(mK, (N_BLOCK_SIZE, head_dim), (None, 0))
    gV = cute.local_tile(mV, (N_BLOCK_SIZE, head_dim), (None, 0))
    gO = cute.local_tile(mO, (M_BLOCK_SIZE, head_dim), (m_block, 0))
    cQO = cute.local_tile(mcQO, (M_BLOCK_SIZE, head_dim), (m_block, 0))
    cKV = cute.local_tile(mcKV, (N_BLOCK_SIZE, head_dim), (None, 0))
    cS = cute.local_tile(mcS, (M_BLOCK_SIZE, N_BLOCK_SIZE), (m_block, 0))

    gmem_thr_copy_QKV = gmem_tiled_copy_QKV.get_slice(tidx)
    thr_mma = tiled_mma.get_slice(tidx)
    smem_thr_copy_Q = smem_tiled_copy_Q.get_slice(tidx)
    smem_thr_copy_K = smem_tiled_copy_K.get_slice(tidx)
    smem_thr_copy_Vt = smem_tiled_copy_Vt.get_slice(tidx)

    tQgQ = gmem_thr_copy_QKV.partition_S(gQ)
    tKgK = gmem_thr_copy_QKV.partition_S(gK)
    tVgV = gmem_thr_copy_QKV.partition_S(gV)
    tQOcQO = gmem_thr_copy_QKV.partition_S(cQO)
    tKVcKV = gmem_thr_copy_QKV.partition_S(cKV)
    tQsQ = gmem_thr_copy_QKV.partition_D(sQ)
    tKsK = gmem_thr_copy_QKV.partition_D(sK)
    tVsV = gmem_thr_copy_QKV.partition_D(sV)

    tSsQ = thr_mma.partition_A(sQ)
    tSrQ = thr_mma.make_fragment_A(tSsQ)
    tSsK = thr_mma.partition_B(sK)
    tSrK = thr_mma.make_fragment_B(tSsK)
    tOsVt = thr_mma.partition_B(sVt)
    tOrVt = thr_mma.make_fragment_B(tOsVt)

    tScS_mn = make_acc_tensor_mn_view(thr_mma.partition_C(cS))

    acc_O = thr_mma.make_fragment_C(thr_mma.partition_C(gO))
    acc_O.fill(0.0)
    acc_O_mn = make_acc_tensor_mn_view(acc_O)

    tSsQ_copy_view = smem_thr_copy_Q.partition_S(sQ)
    tSrQ_copy_view = smem_thr_copy_Q.retile(tSrQ)
    tSsK_copy_view = smem_thr_copy_K.partition_S(sK)
    tSrK_copy_view = smem_thr_copy_K.retile(tSrK)
    tOsVt_copy_view = smem_thr_copy_Vt.partition_S(sVt)
    tOrVt_copy_view = smem_thr_copy_Vt.retile(tOrVt)

    row_max = cute.make_rmem_tensor(
        (cute.size(acc_O_mn.shape[0]),),
        cute.Float32,
    )
    row_max.fill(-cute.Float32.inf)
    row_sum = cute.make_rmem_tensor(
        (cute.size(acc_O_mn.shape[0]),),
        cute.Float32,
    )
    row_sum.fill(0.0)

    def attend_kv_blocks(
        start_block: cute.Int32,
        num_blocks: cute.Int32,
        need_kv_pred: bool,
        apply_mask: bool,
    ):
        nonlocal acc_O_mn, row_max, row_sum
        shape_S = thr_mma.partition_shape_C((M_BLOCK_SIZE, N_BLOCK_SIZE))
        acc_S = cute.make_rmem_tensor(shape_S, cute.Float32)
        acc_S_mn = make_acc_tensor_mn_view(acc_S)
        rP = cute.make_fragment_like(acc_S, dtype)
        rP_layout_divided = cute.logical_divide(rP.layout, (None, None, 2))
        rP_mma_view = cute.make_layout(
            (
                (rP_layout_divided.shape[0], rP_layout_divided.shape[2][0]),
                rP_layout_divided.shape[1],
                rP_layout_divided.shape[2][1],
            ),
            stride=(
                (rP_layout_divided.stride[0], rP_layout_divided.stride[2][0]),
                rP_layout_divided.stride[1],
                rP_layout_divided.stride[2][1],
            ),
        )
        tOrP = cute.make_tensor(rP.iterator, rP_mma_view)

        for i in cutlass.range(num_blocks):
            n_block = start_block - i
            acc_S.fill(0.0)

            if cutlass.const_expr(need_kv_pred):
                pred_V = cute.make_rmem_tensor(
                    cute.make_layout(
                        (
                            cute.size(tVsV, mode=[0, 1]),
                            cute.size(tVsV, mode=[1]),
                            cute.size(tVsV, mode=[2]),
                        ),
                        stride=(0, 1, 0),
                    ),
                    cute.Boolean,
                )
                for n in cutlass.range_constexpr(cute.size(tVsV.shape[1])):
                    pred_V[0, n, 0] = tKVcKV[0, n, 0, n_block][0] < seqlen_kv
                cute.copy(
                    gmem_tiled_copy_QKV,
                    tVgV[None, None, None, n_block],
                    tVsV,
                    pred=pred_V,
                )
            else:
                cute.copy(
                    gmem_tiled_copy_QKV,
                    tVgV[None, None, None, n_block],
                    tVsV,
                )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
            cute.arch.sync_threads()

            cute.copy(
                smem_tiled_copy_Q,
                tSsQ_copy_view[None, None, 0],
                tSrQ_copy_view[None, None, 0],
            )
            cute.copy(
                smem_tiled_copy_K,
                tSsK_copy_view[None, None, 0],
                tSrK_copy_view[None, None, 0],
            )
            for k_tile in cutlass.range_constexpr(
                cute.size(tSrQ_copy_view.shape[2]),
            ):
                next_k_tile = k_tile + 1
                if next_k_tile < cute.size(tSrQ_copy_view.shape[2]):
                    cute.copy(
                        smem_tiled_copy_Q,
                        tSsQ_copy_view[None, None, next_k_tile],
                        tSrQ_copy_view[None, None, next_k_tile],
                    )
                    cute.copy(
                        smem_tiled_copy_K,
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
            if n_block > 0:
                cute.copy(
                    gmem_tiled_copy_QKV,
                    tKgK[None, None, None, n_block - 1],
                    tKsK,
                )
            cute.arch.cp_async_commit_group()

            if cutlass.const_expr(apply_mask):
                n_col_offset = n_block * N_BLOCK_SIZE
                for r in cutlass.range_constexpr(cute.size(acc_S_mn.shape[0])):
                    col_limit = cutlass.min(
                        tScS_mn[r, 0][0] + seqlen_kv - seqlen_q,
                        seqlen_kv - 1,
                    )
                    for c in cutlass.range_constexpr(cute.size(tScS_mn.shape[1])):
                        if tScS_mn[0, c][1] + n_col_offset > col_limit:
                            acc_S_mn[r, c] = -cutlass.Float32.inf

            for r in cutlass.range_constexpr(cute.size(acc_S_mn.shape[0])):
                s = acc_S_mn[r, None].load()
                row_max_cur = s.reduce(cute.ReductionOp.MAX, row_max[r], 0)
                row_max_cur = threadquad_reduce_max(row_max_cur)
                row_max_prev = row_max[r]
                row_max[r] = row_max_cur

                row_max_safe = row_max_cur
                if cutlass.const_expr(apply_mask):
                    row_max_safe = (
                        cute.Float32(0.0) if row_max_cur == -cute.Float32.inf else row_max_cur
                    )

                row_max_scaled = row_max_safe * softmax_scale_log2
                p = cute.math.exp2(
                    s * softmax_scale_log2 - row_max_scaled,
                    fastmath=True,
                )
                acc_S_mn[r, None] = p

                row_scale = cute.math.exp2(
                    (row_max_prev - row_max_safe) * softmax_scale_log2,
                    fastmath=True,
                )
                row_sum[r] = p.reduce(cute.ReductionOp.ADD, row_sum[r] * row_scale, 0)
                acc_O_mn[r, None] = acc_O_mn[r, None].load() * row_scale

            rP.store(acc_S.load().to(dtype))

            cute.arch.cp_async_wait_group(1)
            cute.arch.sync_threads()

            cute.copy(
                smem_tiled_copy_Vt,
                tOsVt_copy_view[None, None, 0],
                tOrVt_copy_view[None, None, 0],
            )
            for k_tile in cutlass.range_constexpr(cute.size(tOrP.shape[2])):
                next_k_tile = k_tile + 1
                if next_k_tile < cute.size(tOrP.shape[2]):
                    cute.copy(
                        smem_tiled_copy_Vt,
                        tOsVt_copy_view[None, None, next_k_tile],
                        tOrVt_copy_view[None, None, next_k_tile],
                    )
                cute.gemm(
                    tiled_mma,
                    acc_O,
                    tOrP[None, None, k_tile],
                    tOrVt[None, None, k_tile],
                    acc_O,
                )
            cute.arch.sync_threads()

    q_block_start = m_block * M_BLOCK_SIZE
    n_block_max = cute.Int32(0)
    if q_block_start < seqlen_q:
        n_block_max = cute.ceil_div(seqlen_kv, N_BLOCK_SIZE)
        causal_col_end = (m_block + 1) * M_BLOCK_SIZE + seqlen_kv - seqlen_q
        n_block_max = cutlass.min(
            n_block_max,
            cute.ceil_div(causal_col_end, N_BLOCK_SIZE),
        )

    n_block_last = cutlass.max(n_block_max - 1, 0)
    causal_col_start = q_block_start + seqlen_kv - seqlen_q
    n_block_min_causal_mask = cutlass.min(
        n_block_last,
        (causal_col_start + 1) // N_BLOCK_SIZE,
    )

    if n_block_max > 0:
        for m in cutlass.range_constexpr(cute.size(tQsQ.shape[1])):
            if tQOcQO[0, m, 0][0] < seqlen_q:
                cute.copy(
                    gmem_tiled_copy_QKV,
                    tQgQ[None, m, None],
                    tQsQ[None, m, None],
                )
        for n in cutlass.range_constexpr(cute.size(tKsK.shape[1])):
            if tKVcKV[0, n, 0, n_block_last][0] < seqlen_kv:
                cute.copy(
                    gmem_tiled_copy_QKV,
                    tKgK[None, n, None, n_block_last],
                    tKsK[None, n, None],
                )
    cute.arch.cp_async_commit_group()

    attend_kv_blocks(
        n_block_last,
        cutlass.min(n_block_max, 1),
        need_kv_pred=True,
        apply_mask=True,
    )
    attend_kv_blocks(
        n_block_last - 1,
        n_block_last - n_block_min_causal_mask,
        need_kv_pred=False,
        apply_mask=True,
    )
    attend_kv_blocks(
        n_block_min_causal_mask - 1,
        n_block_min_causal_mask,
        need_kv_pred=False,
        apply_mask=False,
    )
    cute.arch.cp_async_wait_group(0)

    is_quad_leader = tScS_mn[0, 0][1] == 0
    for r in cutlass.range_constexpr(cute.size(row_sum)):
        row_sum_new = threadquad_reduce_sum(row_sum[r])
        lse = -cute.Float32.inf
        if row_sum_new > 0.0:
            inv_sum = cute.arch.rcp_approx(row_sum_new)
            acc_O_mn[r, None] = acc_O_mn[r, None].load() * inv_sum
            lse = row_max[r] * softmax_scale_log2 + cute.math.log2(row_sum_new, fastmath=True)
        else:
            acc_O_mn[r, None].fill(0.0)
        if is_quad_leader:
            query_pos = tScS_mn[r, 0][0]
            if query_pos < seqlen_q:
                mLse[q_offset + query_pos, head_idx] = lse

    sO = sQ
    rO = cute.make_fragment_like(acc_O, dtype)
    rO.store(acc_O.load().to(dtype))
    smem_thr_copy_O = smem_tiled_copy_O.get_slice(tidx)
    taccOrO = smem_thr_copy_O.retile(rO)
    taccOsO = smem_thr_copy_O.partition_D(sO)
    cute.copy(smem_tiled_copy_O, taccOrO, taccOsO)
    cute.arch.sync_threads()

    gmem_thr_copy_O = gmem_tiled_copy_O.get_slice(tidx)
    tOsO = gmem_thr_copy_O.partition_S(sO)
    tOgO = gmem_thr_copy_O.partition_D(gO)
    tOcO = gmem_thr_copy_O.partition_D(cQO)
    for m in cutlass.range_constexpr(tOgO.shape[1]):
        if tOcO[0, m, 0][0] < seqlen_q:
            cute.copy(
                gmem_tiled_copy_O,
                tOsO[None, m, None],
                tOgO[None, m, None],
            )


# q, k, v, qo_indptr, kv_indptr, output, lse are tensors on the GPU
@cute.jit
def solve(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    qo_indptr: cute.Tensor,
    kv_indptr: cute.Tensor,
    sm_scale: cute.Float32,
    output: cute.Tensor,
    lse: cute.Tensor,
    total_q: cute.Int32,
    num_qo_heads: cute.Int32,
    head_dim: cute.Int32,
    total_kv: cute.Int32,
    num_kv_heads: cute.Int32,
    len_indptr: cute.Int32,
    max_seqlen_q: cute.Int32,
    max_seqlen_k: cute.Int32,
):
    dtype = q.element_type
    head_dim = output.shape[2]
    softmax_scale_log2 = sm_scale * LOG2_E

    sQ_layout = cute.make_layout((M_BLOCK_SIZE, head_dim), stride=(head_dim, 1))
    sKV_layout = cute.make_layout((N_BLOCK_SIZE, head_dim), stride=(head_dim, 1))

    gmem_tiled_copy_QKV = cute.make_tiled_copy_tv(
        cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(),
            dtype,
            num_bits_per_copy=128,
        ),
        cute.make_layout((32, 4), stride=(4, 1)),
        cute.make_layout((1, 8)),
    )
    gmem_tiled_copy_O = cute.make_tiled_copy_tv(
        cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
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
        (THREADS // 32, 1, 1),
        permutation_mnk=(THREADS // 32 * 16, 16, 16),
    )
    smem_tiled_copy_Q = cute.make_tiled_copy_A(
        cute.make_copy_atom(
            cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4),
            dtype,
        ),
        tiled_mma,
    )
    smem_tiled_copy_K = cute.make_tiled_copy_B(
        cute.make_copy_atom(
            cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4),
            dtype,
        ),
        tiled_mma,
    )
    smem_tiled_copy_Vt = cute.make_tiled_copy_B(
        cute.make_copy_atom(
            cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 4),
            dtype,
        ),
        tiled_mma,
    )
    smem_tiled_copy_O = cute.make_tiled_copy_C(
        cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            dtype,
        ),
        tiled_mma,
    )

    gqa_ragged_prefill_kernel(
        q,
        k,
        v,
        qo_indptr,
        kv_indptr,
        softmax_scale_log2,
        output,
        lse,
        sQ_layout,
        sKV_layout,
        gmem_tiled_copy_QKV,
        gmem_tiled_copy_O,
        tiled_mma,
        smem_tiled_copy_Q,
        smem_tiled_copy_K,
        smem_tiled_copy_Vt,
        smem_tiled_copy_O,
    ).launch(
        grid=[
            cute.ceil_div(max_seqlen_q, M_BLOCK_SIZE),
            len_indptr - 1,
            num_qo_heads,
        ],
        block=[THREADS, 1, 1],
    )
