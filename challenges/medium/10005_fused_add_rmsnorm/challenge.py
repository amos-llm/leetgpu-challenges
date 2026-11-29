# Adapted from FlashInfer Trace (Apache-2.0).
import ctypes

import torch
from core.challenge_base import ChallengeBase, OutTensor, RandnTensor


class Challenge(ChallengeBase):
    name = "Inference BF16 Residual RMS Normalization"
    atol = 2e-04
    rtol = 8e-03
    num_gpus = 1
    access_tier = "free"

    def reference_impl(self, hidden_states, residual, weight, output, batch_size, hidden_size):
        assert hidden_states.shape == (batch_size, hidden_size)
        assert hidden_states.dtype == torch.bfloat16
        assert residual.shape == (batch_size, hidden_size)
        assert residual.dtype == torch.bfloat16
        assert weight.shape == (hidden_size,)
        assert weight.dtype == torch.bfloat16
        assert output.shape == (batch_size, hidden_size)
        assert output.dtype == torch.bfloat16
        result = self._trace_reference(
            hidden_states=hidden_states, residual=residual, weight=weight
        )
        output.copy_(result)

    @torch.no_grad()
    def _trace_reference(self, hidden_states, residual, weight):
        _, _ = hidden_states.shape
        EPS = 1e-06
        x = hidden_states.to(torch.float32) + residual.to(torch.float32)
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + EPS)
        y = x * inv_rms * weight.to(torch.float32)
        return y.to(hidden_states.dtype)

    def get_solve_signature(self):
        return {
            "hidden_states": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "residual": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "weight": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "output": (ctypes.POINTER(ctypes.c_uint16), "out"),
            "batch_size": (ctypes.c_int32, "in"),
            "hidden_size": (ctypes.c_int32, "in"),
        }

    def _input(self, shape, dtype, example):
        if example:
            return torch.zeros(shape, dtype=dtype, device=self.device)
        return RandnTensor(shape, dtype=str(dtype).removeprefix("torch."))

    def _make_case(self, batch_size, hidden_size, *, example=False):
        device = self.device
        hidden_states = self._input((batch_size, hidden_size), torch.bfloat16, example)
        residual = self._input((batch_size, hidden_size), torch.bfloat16, example)
        weight = torch.empty((hidden_size,), device=device, dtype=torch.bfloat16).uniform_(0.5, 1.5)
        output = OutTensor((batch_size, hidden_size), dtype="bfloat16")
        return {
            "hidden_states": hidden_states,
            "residual": residual,
            "weight": weight,
            "output": output,
            "batch_size": batch_size,
            "hidden_size": hidden_size,
        }

    def generate_example_test(self):
        case = self._make_case(1, 2048, example=True)
        case["hidden_states"][0, 0] = 2
        case["residual"][0, 0] = -1
        case["weight"][0] = 1
        return case

    def generate_functional_test(self):
        return [
            self._make_case(1, 2048),
            self._make_case(79, 2048),
            self._make_case(1, 3072),
            self._make_case(128, 3072),
            self._make_case(1, 4096),
            self._make_case(170, 4096),
            self._make_case(1, 5120),
            self._make_case(1174, 5120),
            self._make_case(1, 5376),
            self._make_case(128, 5376),
            self._make_case(1, 7168),
            self._make_case(539, 7168),
        ]

    def generate_performance_test(self):
        return self._make_case(1174, 5120)
