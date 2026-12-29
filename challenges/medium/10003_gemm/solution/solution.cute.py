import cutlass
import cutlass.cute as cute
from cutlass.base_dsl import BaseDSL
from cutlass.cute.arch import Arch


class GEMMSm80:
    def __init__(
        self,
        m_block_size: int = 64,
        n_block_size: int = 128,
        k_block_size: int = 32,
        num_threads: int = 128,
        num_stages: int = 4,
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
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
    ):
        dtype = mA.element_type
        M, N = mA.shape[0], mB.shape[0]

        smem_atom = cute.make_composed_layout(
            cute.make_swizzle(2, 4, 3),
            0,
            cute.make_layout((8, 32), stride=(32, 1)),
        )
        sA_layout = cute.tile_to_shape(
            smem_atom,
            (self.m_block_size, self.k_block_size, self.num_stages),
            order=(0, 1, 2),
        )
        sB_layout = cute.tile_to_shape(
            smem_atom,
            (self.n_block_size, self.k_block_size, self.num_stages),
            order=(0, 1, 2),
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
            mA,
            mB,
            mC,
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
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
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
        sA = smem.allocate_tensor(
            dtype,
            sA_layout.outer,
            byte_alignment=1024,
            swizzle=sA_layout.inner,
        )
        sB = smem.allocate_tensor(
            dtype,
            sB_layout.outer,
            byte_alignment=1024,
            swizzle=sB_layout.inner,
        )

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

            num_k_blocks = cute.size(tCrA, mode=[2])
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


class GEMMSm90:
    def __init__(
        self,
        m_block_size: int = 128,
        n_block_size: int = 256,
        k_block_size: int = 64,
        num_mma_warpgroups: int = 2,
        num_stages: int = 3,
        group_m: int = 8,
    ):
        self.m_block_size = m_block_size
        self.n_block_size = n_block_size
        self.k_block_size = k_block_size
        self.num_mma_warpgroups = num_mma_warpgroups
        self.num_dma_warpgroups = 1
        self.num_stages = num_stages
        self.group_m = group_m

    @cute.jit
    def _tile_to_mn(self, tile_idx: cute.Int32, grid_m: cute.Int32, grid_n: cute.Int32):
        tiles_per_group = self.group_m * grid_n
        group_id = tile_idx // tiles_per_group
        first_m = group_id * self.group_m
        group_size_m = min(self.group_m, grid_m - first_m)
        idx_in_group = tile_idx - group_id * tiles_per_group
        m_tile = first_m + (idx_in_group % group_size_m)
        n_tile = idx_in_group // group_size_m
        return m_tile, n_tile

    @cute.jit
    def __call__(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor):
        dtype = mA.element_type
        M = mA.shape[0]
        N = mB.shape[0]

        smem_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            cute.nvgpu.warpgroup.SmemLayoutAtomKind.K_SW128, dtype
        )
        sA_layout = cute.tile_to_shape(
            smem_atom,
            (self.m_block_size, self.k_block_size, self.num_stages),
            order=(0, 1, 2),
        )
        sB_layout = cute.tile_to_shape(
            smem_atom,
            (self.n_block_size, self.k_block_size, self.num_stages),
            order=(0, 1, 2),
        )
        sC_layout = cute.tile_to_shape(
            smem_atom,
            (self.m_block_size, self.n_block_size),
            order=(0, 1),
        )
        tma_atom_A, tma_tensor_A = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
            mA,
            cute.slice_(sA_layout, (None, None, 0)),
            (self.m_block_size, self.k_block_size),
        )
        tma_atom_B, tma_tensor_B = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
            mB,
            cute.slice_(sB_layout, (None, None, 0)),
            (self.n_block_size, self.k_block_size),
        )
        tma_atom_C, tma_tensor_C = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp(),
            mC,
            sC_layout,
            (self.m_block_size, self.n_block_size),
        )
        tiled_mma = cute.make_tiled_mma(
            cute.make_mma_atom(
                cute.nvgpu.warpgroup.MmaF16BF16Op(
                    dtype,
                    cute.Float32,
                    (64, self.n_block_size, 16),
                    cute.nvgpu.warpgroup.OperandSource.SMEM,
                    cute.nvgpu.OperandMajorMode.K,
                    cute.nvgpu.OperandMajorMode.K,
                ),
            ),
            (self.num_mma_warpgroups, 1, 1),
        )
        tiled_r2s_C = cute.make_tiled_copy_C(
            cute.make_copy_atom(
                cute.nvgpu.warp.StMatrix8x8x16bOp(transpose=False, num_matrices=4),
                dtype,
            ),
            tiled_mma,
        )

        grid_m = cute.ceil_div(M, self.m_block_size)
        grid_n = cute.ceil_div(N, self.n_block_size)
        num_tiles = grid_m * grid_n
        num_sms = cutlass.utils.HardwareInfo().get_device_multiprocessor_count()
        grid_size = num_sms
        if num_tiles < num_sms:
            grid_size = num_tiles

        self.kernel(
            tma_atom_A,
            tma_tensor_A,
            tma_atom_B,
            tma_tensor_B,
            tma_atom_C,
            tma_tensor_C,
            sA_layout,
            sB_layout,
            sC_layout,
            tiled_mma,
            tiled_r2s_C,
        ).launch(
            grid=[grid_size, 1, 1],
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
        tma_atom_A: cute.CopyAtom,
        tma_tensor_A: cute.Tensor,
        tma_atom_B: cute.CopyAtom,
        tma_tensor_B: cute.Tensor,
        tma_atom_C: cute.CopyAtom,
        tma_tensor_C: cute.Tensor,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        sC_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
        tiled_r2s_C: cute.TiledCopy,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_dim_x, _, _ = cute.arch.grid_dim()
        warp_idx = cute.arch.warp_idx()
        wg_idx = cute.arch.make_warp_uniform(warp_idx // cute.arch.WARPS_PER_WARPGROUP)
        warp_idx_in_wg = cute.arch.make_warp_uniform(warp_idx % cute.arch.WARPS_PER_WARPGROUP)

        dtype = tma_atom_A.value_type

        smem = cutlass.utils.SmemAllocator()
        full_mbars = smem.allocate_array(cute.Int64, self.num_stages)
        empty_mbars = smem.allocate_array(cute.Int64, self.num_stages)
        sA = smem.allocate_tensor(
            dtype,
            sA_layout.outer,
            byte_alignment=1024,
            swizzle=sA_layout.inner,
        )
        sB = smem.allocate_tensor(
            dtype,
            sB_layout.outer,
            byte_alignment=1024,
            swizzle=sB_layout.inner,
        )
        sC = smem.allocate_tensor(
            dtype,
            sC_layout.outer,
            byte_alignment=1024,
            swizzle=sC_layout.inner,
        )

        if warp_idx == 0:
            with cute.arch.elect_one():
                cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_A)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_B)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_C)
                for s in cutlass.range_constexpr(self.num_stages):
                    cute.arch.mbarrier_init(full_mbars + s, 1)
                    cute.arch.mbarrier_init(
                        empty_mbars + s,
                        self.num_mma_warpgroups * cute.arch.WARPS_PER_WARPGROUP,
                    )
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        grid_m = cute.ceil_div(tma_tensor_A.shape[0], self.m_block_size)
        grid_n = cute.ceil_div(tma_tensor_B.shape[0], self.n_block_size)
        num_tiles = grid_m * grid_n
        num_k_tiles = cute.ceil_div(tma_tensor_A.shape[1], self.k_block_size)

        if wg_idx == self.num_mma_warpgroups:
            cute.arch.setmaxregister_decrease(40)

            if warp_idx_in_wg == 0:
                tma_copy_bytes = cute.size_in_bytes(
                    dtype,
                    cute.slice_(sA_layout, (None, None, 0)),
                ) + cute.size_in_bytes(
                    dtype,
                    cute.slice_(sB_layout, (None, None, 0)),
                )

                stage = 0
                phase = 1
                tile_idx = bidx
                while tile_idx < num_tiles:
                    m_tile, n_tile = self._tile_to_mn(tile_idx, grid_m, grid_n)
                    gA = cute.local_tile(
                        tma_tensor_A,
                        (self.m_block_size, self.k_block_size),
                        (m_tile, None),
                    )
                    gB = cute.local_tile(
                        tma_tensor_B,
                        (self.n_block_size, self.k_block_size),
                        (n_tile, None),
                    )
                    tAsA, tAgA = cute.nvgpu.cpasync.tma_partition(
                        tma_atom_A,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sA, 0, 2),
                        cute.group_modes(gA, 0, 2),
                    )
                    tBsB, tBgB = cute.nvgpu.cpasync.tma_partition(
                        tma_atom_B,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sB, 0, 2),
                        cute.group_modes(gB, 0, 2),
                    )

                    for k_tile in range(num_k_tiles):
                        cute.arch.mbarrier_wait(empty_mbars + stage, phase)

                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                full_mbars + stage,
                                tma_copy_bytes,
                            )

                        cute.copy(
                            tma_atom_A,
                            tAgA[None, k_tile],
                            tAsA[None, stage],
                            tma_bar_ptr=full_mbars + stage,
                        )
                        cute.copy(
                            tma_atom_B,
                            tBgB[None, k_tile],
                            tBsB[None, stage],
                            tma_bar_ptr=full_mbars + stage,
                        )

                        stage += 1
                        if stage == self.num_stages:
                            stage = 0
                            phase ^= 1

                    tile_idx += grid_dim_x
        else:
            cute.arch.setmaxregister_increase(232)

            thr_mma = tiled_mma.get_slice(tidx)
            thr_r2s_C = tiled_r2s_C.get_slice(tidx)

            tCsA = thr_mma.partition_A(sA)
            tCrA = thr_mma.make_fragment_A(tCsA)
            tCsB = thr_mma.partition_B(sB)
            tCrB = thr_mma.make_fragment_B(tCsB)
            acc_shape = thr_mma.partition_shape_C((self.m_block_size, self.n_block_size))
            acc = cute.make_rmem_tensor(acc_shape, cute.Float32)

            tRS_rAcc = thr_r2s_C.retile(acc)
            tRS_rC = cute.make_rmem_tensor_like(tRS_rAcc, dtype)
            tRS_sC = thr_r2s_C.partition_D(sC)

            stage = 0
            phase = 0
            tile_idx = bidx
            while tile_idx < num_tiles:
                m_tile, n_tile = self._tile_to_mn(tile_idx, grid_m, grid_n)

                for k_tile in range(num_k_tiles):
                    cute.arch.mbarrier_wait(full_mbars + stage, phase)
                    tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, k_tile > 0)
                    cute.nvgpu.warpgroup.fence()
                    for k_block in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                        cute.gemm(
                            tiled_mma,
                            acc,
                            tCrA[None, None, k_block, stage],
                            tCrB[None, None, k_block, stage],
                            acc,
                        )
                        tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                    cute.nvgpu.warpgroup.commit_group()
                    cute.nvgpu.warpgroup.wait_group(0)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(empty_mbars + stage)

                    stage += 1
                    if stage == self.num_stages:
                        stage = 0
                        phase ^= 1

                tRS_rC.store(tRS_rAcc.load().to(dtype))

                if warp_idx == 0:
                    cute.arch.cp_async_bulk_wait_group(0)
                cute.arch.barrier(
                    barrier_id=1,
                    number_of_threads=self.num_mma_warpgroups * cute.arch.THREADS_PER_WARPGROUP,
                )

                cute.copy(tiled_r2s_C, tRS_rC, tRS_sC)

                cute.arch.fence_view_async_shared()
                cute.arch.barrier(
                    barrier_id=1,
                    number_of_threads=self.num_mma_warpgroups * cute.arch.THREADS_PER_WARPGROUP,
                )

                if warp_idx == 0:
                    gC = cute.local_tile(
                        tma_tensor_C,
                        (self.m_block_size, self.n_block_size),
                        (m_tile, n_tile),
                    )
                    bSG_sC, bSG_gC = cute.nvgpu.cpasync.tma_partition(
                        tma_atom_C,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sC, 0, 2),
                        cute.group_modes(gC, 0, 2),
                    )
                    cute.copy(tma_atom_C, bSG_sC, bSG_gC)
                    cute.arch.cp_async_bulk_commit_group()

                tile_idx += grid_dim_x

            if warp_idx == 0:
                cute.arch.cp_async_bulk_wait_group(0)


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
    arch = BaseDSL._get_dsl().get_arch_enum()
    if cutlass.const_expr(arch == Arch.sm_90a):
        A = cute.make_tensor(A.iterator, cute.make_layout((M, K), stride=(K, 1)))
        B = cute.make_tensor(B.iterator, cute.make_layout((N, K), stride=(K, 1)))
        C = cute.make_tensor(C.iterator, cute.make_layout((M, N), stride=(N, 1)))
        op = GEMMSm90()
        op(A, B, C)
    else:
        op = GEMMSm80()
        op(A, B, C)
