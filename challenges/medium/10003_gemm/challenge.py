# Adapted from FlashInfer Trace (Apache-2.0).
import ctypes

import torch
from core.challenge_base import ChallengeBase, OutTensor, RandnTensor


class Challenge(ChallengeBase):
    name = "Inference FP16 GEMM"
    atol = 2e-04
    rtol = 8e-03
    num_gpus = 1
    access_tier = "free"

    def reference_impl(self, A, B, C, M, K, N):
        assert A.shape == (M, K)
        assert A.dtype == torch.float16
        assert B.shape == (N, K)
        assert B.dtype == torch.float16
        assert C.shape == (M, N)
        assert C.dtype == torch.float16
        result = self._trace_reference(A=A, B=B)
        C.copy_(result)

    def _trace_reference(self, A, B):
        C = torch.matmul(A, B.T)
        return C

    def get_solve_signature(self):
        return {
            "A": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "B": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "C": (ctypes.POINTER(ctypes.c_uint16), "out"),
            "M": (ctypes.c_int32, "in"),
            "K": (ctypes.c_int32, "in"),
            "N": (ctypes.c_int32, "in"),
        }

    def _input(self, shape, dtype, example):
        if example:
            return torch.zeros(shape, dtype=dtype, device=self.device)
        return RandnTensor(shape, dtype=str(dtype).removeprefix("torch."))

    def _make_case(self, M, K, N, *, example=False):
        A = self._input((M, K), torch.float16, example)
        B = self._input((N, K), torch.float16, example)
        C = OutTensor((M, N), dtype="float16")
        return {
            "A": A,
            "B": B,
            "C": C,
            "M": M,
            "K": K,
            "N": N,
        }

    def generate_example_test(self):
        case = self._make_case(1, 2048, 128, example=True)

        case["A"][0, :2] = torch.tensor([2, -1], dtype=torch.float16, device=self.device)
        case["B"][0, :2] = torch.tensor([3, 4], dtype=torch.float16, device=self.device)
        case["B"][1, :2] = torch.tensor([-2, 1], dtype=torch.float16, device=self.device)
        return case

    def generate_functional_test(self):
        return [
            self._make_case(8, 8192, 10240),
            self._make_case(1024, 8192, 10240),
            self._make_case(1, 2048, 128),
            self._make_case(952, 2048, 128),
            self._make_case(1, 2048, 16384),
            self._make_case(972, 2048, 16384),
            self._make_case(8, 3072, 16384),
            self._make_case(1024, 3072, 16384),
            self._make_case(1, 2048, 2048),
            self._make_case(972, 2048, 2048),
            self._make_case(1, 4096, 2048),
            self._make_case(969, 4096, 2048),
            self._make_case(8, 5376, 2048),
            self._make_case(1024, 5376, 2048),
            self._make_case(1, 8192, 2048),
            self._make_case(972, 8192, 2048),
            self._make_case(8, 5376, 21504),
            self._make_case(1024, 5376, 21504),
            self._make_case(8, 3072, 256),
            self._make_case(1024, 3072, 256),
            self._make_case(1, 7168, 256),
            self._make_case(901, 7168, 256),
            self._make_case(1, 4096, 28672),
            self._make_case(972, 4096, 28672),
            self._make_case(1, 2048, 3072),
            self._make_case(972, 2048, 3072),
            self._make_case(8, 3072, 3072),
            self._make_case(1024, 3072, 3072),
            self._make_case(8, 6144, 3072),
            self._make_case(1024, 6144, 3072),
            self._make_case(8, 8192, 3072),
            self._make_case(1024, 8192, 3072),
            self._make_case(1, 5120, 34816),
            self._make_case(256, 5120, 34816),
            self._make_case(8, 18944, 3584),
            self._make_case(1024, 18944, 3584),
            self._make_case(8, 3584, 3584),
            self._make_case(1024, 3584, 3584),
            self._make_case(8, 3584, 37888),
            self._make_case(1024, 3584, 37888),
            self._make_case(1, 14336, 4096),
            self._make_case(972, 14336, 4096),
            self._make_case(1, 4096, 4096),
            self._make_case(972, 4096, 4096),
            self._make_case(8, 5376, 4096),
            self._make_case(1024, 5376, 4096),
            self._make_case(8, 3584, 4608),
            self._make_case(1024, 3584, 4608),
            self._make_case(1, 17408, 5120),
            self._make_case(972, 17408, 5120),
            self._make_case(1, 2048, 5120),
            self._make_case(952, 2048, 5120),
            self._make_case(8, 3072, 5120),
            self._make_case(1024, 3072, 5120),
            self._make_case(1, 5120, 5120),
            self._make_case(972, 5120, 5120),
            self._make_case(8, 21504, 5376),
            self._make_case(1024, 21504, 5376),
            self._make_case(8, 4096, 5376),
            self._make_case(1024, 4096, 5376),
            self._make_case(8, 8192, 57344),
            self._make_case(256, 8192, 57344),
            self._make_case(1, 4096, 6144),
            self._make_case(972, 4096, 6144),
            self._make_case(1, 5120, 7168),
            self._make_case(972, 5120, 7168),
            self._make_case(8, 28672, 8192),
            self._make_case(256, 28672, 8192),
            self._make_case(8, 3072, 8192),
            self._make_case(1024, 3072, 8192),
            self._make_case(8, 8192, 8192),
            self._make_case(1024, 8192, 8192),
        ]

    def generate_performance_test(self):
        return self._make_case(1024, 3584, 37888)
