import cutlass
import cutlass.cute as cute


class GemmSm80:
    def __init__(
        self,
        m_block_size: int = 64,
        n_block_size: int = 128,
        k_block_size: int = 32,
        num_threads: int = 128,
        num_stages: int = 3,
    ):
        self.m_block_size = m_block_size
        self.n_block_size = n_block_size
        self.k_block_size = k_block_size
        self.num_threads = num_threads
        self.num_warps = num_threads // 32
        self.num_stages = num_stages

    @staticmethod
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

    @cute.jit
    def __call__(
        self,
        A: cute.Tensor,
        B: cute.Tensor,
        C: cute.Tensor,
        M: cute.Int32,
        K: cute.Int32,
        N: cute.Int32,
    ):
        dtype = A.element_type

        sA_layout = cute.make_layout(
            (self.m_block_size, self.k_block_size, self.num_stages),
            stride=(self.k_block_size, 1, self.m_block_size * self.k_block_size),
        )
        sB_layout = cute.make_layout(
            (self.n_block_size, self.k_block_size, self.num_stages),
            stride=(self.k_block_size, 1, self.n_block_size * self.k_block_size),
        )

        tiled_g2s_AB = cute.make_tiled_copy_tv(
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
            cute.make_layout((1, self.num_warps, 1)),
        )
        tiled_s2r_A = cute.make_tiled_copy_A(
            cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), dtype),
            tiled_mma,
        )
        tiled_s2r_B = cute.make_tiled_copy_B(
            cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), dtype),
            tiled_mma,
        )

        self.kernel(
            A,
            B,
            C,
            sA_layout,
            sB_layout,
            tiled_g2s_AB,
            tiled_mma,
            tiled_s2r_A,
            tiled_s2r_B,
        ).launch(
            grid=[cute.ceil_div(M, self.m_block_size), cute.ceil_div(N, self.n_block_size), 1],
            block=[self.num_threads, 1, 1],
        )

    @cute.kernel
    def kernel(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        sA_layout: cute.Layout,
        sB_layout: cute.Layout,
        tiled_g2s_AB: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
        tiled_s2r_A: cute.TiledCopy,
        tiled_s2r_B: cute.TiledCopy,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()

        dtype = mA.element_type
        M, N = mA.shape[0], mB.shape[0]

        smem = cutlass.utils.SmemAllocator()
        sA = smem.allocate_tensor(dtype, sA_layout, byte_alignment=16)
        sB = smem.allocate_tensor(dtype, sB_layout, byte_alignment=16)

        mcA = cute.make_identity_tensor(mA.shape)
        mcB = cute.make_identity_tensor(mB.shape)
        mcC = cute.make_identity_tensor(mC.shape)
        gA = cute.local_tile(mA, (self.m_block_size, self.k_block_size), (bidx, None))
        cA = cute.local_tile(mcA, (self.m_block_size, self.k_block_size), (bidx, None))
        gB = cute.local_tile(mB, (self.n_block_size, self.k_block_size), (bidy, None))
        cB = cute.local_tile(mcB, (self.n_block_size, self.k_block_size), (bidy, None))
        gC = cute.local_tile(mC, (self.m_block_size, self.n_block_size), (bidx, bidy))
        cC = cute.local_tile(mcC, (self.m_block_size, self.n_block_size), (bidx, bidy))

        thr_mma = tiled_mma.get_slice(tidx)
        thr_g2s_AB = tiled_g2s_AB.get_slice(tidx)
        thr_s2r_A = tiled_s2r_A.get_slice(tidx)
        thr_s2r_B = tiled_s2r_B.get_slice(tidx)

        tAgA = thr_g2s_AB.partition_S(gA)
        tAcA = thr_g2s_AB.partition_S(cA)
        tAsA = thr_g2s_AB.partition_D(sA)
        tBgB = thr_g2s_AB.partition_S(gB)
        tBcB = thr_g2s_AB.partition_S(cB)
        tBsB = thr_g2s_AB.partition_D(sB)

        tCsA = thr_mma.partition_A(sA)
        tCrA = thr_mma.make_fragment_A(tCsA[None, None, None, 0])
        tCsB = thr_mma.partition_B(sB)
        tCrB = thr_mma.make_fragment_B(tCsB[None, None, None, 0])
        tCgC = thr_mma.partition_C(gC)
        tCcC = thr_mma.partition_C(cC)
        tCrC = thr_mma.make_fragment_C(tCgC)
        tCrC.fill(0)

        tCsA_copy_view = thr_s2r_A.partition_S(sA)
        tCrA_copy_view = thr_s2r_A.retile(tCrA)
        tCsB_copy_view = thr_s2r_B.partition_S(sB)
        tCrB_copy_view = thr_s2r_B.retile(tCrB)

        tApA = self.make_copy_predicate(tAcA, M)
        tBpB = self.make_copy_predicate(tBcB, N)

        num_k_tiles = cute.size(tAgA, mode=[3])
        for stage in cutlass.range_constexpr(self.num_stages - 1):
            if stage < num_k_tiles:
                cute.copy(
                    tiled_g2s_AB,
                    tAgA[None, None, None, stage],
                    tAsA[None, None, None, stage],
                    pred=tApA,
                )
                cute.copy(
                    tiled_g2s_AB,
                    tBgB[None, None, None, stage],
                    tBsB[None, None, None, stage],
                    pred=tBpB,
                )
            cute.arch.cp_async_commit_group()

        smem_pipe_read = 0
        smem_pipe_write = self.num_stages - 1

        for k_tile in range(num_k_tiles):
            next_k_tile = k_tile + self.num_stages - 1
            if next_k_tile < num_k_tiles:
                cute.copy(
                    tiled_g2s_AB,
                    tAgA[None, None, None, next_k_tile],
                    tAsA[None, None, None, smem_pipe_write],
                    pred=tApA,
                )
                cute.copy(
                    tiled_g2s_AB,
                    tBgB[None, None, None, next_k_tile],
                    tBsB[None, None, None, smem_pipe_write],
                    pred=tBpB,
                )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(self.num_stages - 1)

            cute.arch.sync_threads()

            num_k_blocks = cute.size(tCrA.shape[2])
            for k_block in cutlass.range_constexpr(num_k_blocks):
                cute.copy(
                    tiled_s2r_A,
                    tCsA_copy_view[None, None, k_block, smem_pipe_read],
                    tCrA_copy_view[None, None, k_block],
                )
                cute.copy(
                    tiled_s2r_B,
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

            smem_pipe_read = (smem_pipe_read + 1) % self.num_stages
            smem_pipe_write = (smem_pipe_write + 1) % self.num_stages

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
    op = GemmSm80()
    op(A, B, C, M, K, N)
