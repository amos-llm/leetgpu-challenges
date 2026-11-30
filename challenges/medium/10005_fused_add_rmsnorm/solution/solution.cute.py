import cutlass
import cutlass.cute as cute

WARP_SIZE = 32
THREADS = 256
EPS = 1e-06


@cute.kernel
def fused_add_rmsnorm_kernel(
    mH: cute.Tensor,
    mR: cute.Tensor,
    mW: cute.Tensor,
    mO: cute.Tensor,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()

    hidden_size = mH.shape[1]

    tiled_copy = cute.make_tiled_copy_tv(
        cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            mH.element_type,
            num_bits_per_copy=128,
        ),
        cute.make_layout((THREADS,)),
        cute.make_layout((128 // mH.element_type.width,)),
    )

    thr_copy = tiled_copy.get_slice(tidx)

    gH = mH[bidx, None]
    gR = mR[bidx, None]
    gO = mO[bidx, None]

    tHgH = thr_copy.partition_S(gH)
    tHrH = cute.make_fragment_like(tHgH)
    tHrH.fill(0)
    tRgR = thr_copy.partition_S(gR)
    tRrR = cute.make_fragment_like(tRgR)
    tRrR.fill(0)
    tWgW = thr_copy.partition_S(mW)
    tWrW = cute.make_fragment_like(tWgW)
    tWrW.fill(0)
    tOgO = thr_copy.partition_D(gO)
    tOrO = cute.make_fragment_like(tOgO)

    tHcH = thr_copy.partition_S(cute.make_identity_tensor(gH.shape))
    tHpH = cute.make_rmem_tensor((1, tHcH.shape[1]), cute.Boolean)
    for i in range(cute.size(tHcH, mode=[1])):
        tHpH[0, i] = tHcH[0, i][0] < hidden_size

    cute.copy(tiled_copy, tHgH, tHrH, pred=tHpH)
    cute.copy(tiled_copy, tRgR, tRrR, pred=tHpH)
    cute.copy(tiled_copy, tWgW, tWrW, pred=tHpH)

    h = tHrH.load().to(cute.Float32)
    r = tRrR.load().to(cute.Float32)
    w = tWrW.load().to(cute.Float32)

    x = h + r
    sum_sq = (x * x).reduce(cute.ReductionOp.ADD, 0.0, 0)
    for offset in (16, 8, 4, 2, 1):
        sum_sq += cute.arch.shuffle_sync_bfly(sum_sq, offset)
    smem = cutlass.utils.SmemAllocator()
    sSumSq = smem.allocate_tensor(cute.Float32, cute.make_layout((THREADS // WARP_SIZE,)))
    if lane == 0:
        sSumSq[warp] = sum_sq
    cute.arch.sync_threads()

    sum_sq = cute.Float32(sSumSq.load().reduce(cute.ReductionOp.ADD, 0.0, 0))
    inv_rms = cute.math.rsqrt(sum_sq / hidden_size + EPS)
    y = x * inv_rms * w

    tOrO.store(y.to(mO.element_type))
    cute.copy(tiled_copy, tOrO, tOgO, pred=tHpH)


# hidden_states, residual, weight, output are tensors on the GPU
@cute.jit
def solve(
    hidden_states: cute.Tensor,
    residual: cute.Tensor,
    weight: cute.Tensor,
    output: cute.Tensor,
    batch_size: cute.Int32,
    hidden_size: cute.Int32,
):
    fused_add_rmsnorm_kernel(hidden_states, residual, weight, output).launch(
        grid=[batch_size, 1, 1],
        block=[THREADS, 1, 1],
    )
