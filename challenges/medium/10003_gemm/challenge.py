# Adapted from FlashInfer Trace (Apache-2.0).
import ctypes

import torch
from core.challenge_base import ChallengeBase, OutTensor, RandnTensor


class Challenge(ChallengeBase):
    name = "Inference FP16 GEMM"
    # FlashInfer-Bench default evaluator; MoE uses its op-specific matched ratio.
    atol = 1e-2
    rtol = 1e-2
    required_matched_ratio = 1.0
    num_gpus = 1
    access_tier = "free"

    def reference_impl(self, A, B, C, M, K, N):
        assert A.shape == (M, K)
        assert A.dtype == torch.float16
        assert B.shape == (N, K)
        assert B.dtype == torch.float16
        assert C.shape == (M, N)
        assert C.dtype == torch.float16

        C.copy_(torch.matmul(A, B.T))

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
            self._make_case(1, 2048, 128),
            self._make_case(952, 2048, 128),
            self._make_case(1, 2048, 16384),
            self._make_case(1, 2048, 2048),
            self._make_case(972, 2048, 2048),
            self._make_case(8, 5376, 2048),
            self._make_case(1, 4096, 28672),
            self._make_case(1, 5120, 34816),
            self._make_case(8, 18944, 3584),
            self._make_case(8, 3584, 37888),
            self._make_case(1024, 3584, 37888),
            self._make_case(8, 8192, 57344),
            self._make_case(8, 28672, 8192),
        ]

    def generate_performance_test(self):
        return self._make_case(1024, 3584, 37888)
