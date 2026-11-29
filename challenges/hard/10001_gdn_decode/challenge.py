# Adapted from FlashInfer Trace (Apache-2.0).
import ctypes
import math

import torch
from core.challenge_base import ChallengeBase, OutTensor, RandnTensor


class Challenge(ChallengeBase):
    name = "Gated DeltaNet Decode"
    atol = 2e-04
    rtol = 8e-03
    num_gpus = 1
    access_tier = "free"

    def reference_impl(
        self,
        q,
        k,
        v,
        state,
        A_log,
        a,
        dt_bias,
        b,
        scale,
        output,
        new_state,
        batch_size,
        num_q_heads,
        num_k_heads,
        num_v_heads,
    ):
        seq_len = 1
        head_size = 128
        assert q.shape == (batch_size, seq_len, num_q_heads, head_size)
        assert q.dtype == torch.bfloat16
        assert k.shape == (batch_size, seq_len, num_k_heads, head_size)
        assert k.dtype == torch.bfloat16
        assert v.shape == (batch_size, seq_len, num_v_heads, head_size)
        assert v.dtype == torch.bfloat16
        assert state.shape == (batch_size, num_v_heads, head_size, head_size)
        assert state.dtype == torch.float32
        assert A_log.shape == (num_v_heads,)
        assert A_log.dtype == torch.float32
        assert a.shape == (batch_size, seq_len, num_v_heads)
        assert a.dtype == torch.bfloat16
        assert dt_bias.shape == (num_v_heads,)
        assert dt_bias.dtype == torch.float32
        assert b.shape == (batch_size, seq_len, num_v_heads)
        assert b.dtype == torch.bfloat16
        assert output.shape == (batch_size, seq_len, num_v_heads, head_size)
        assert output.dtype == torch.bfloat16
        assert new_state.shape == (batch_size, num_v_heads, head_size, head_size)
        assert new_state.dtype == torch.float32
        result = self._trace_reference(
            q=q, k=k, v=v, state=state, A_log=A_log, a=a, dt_bias=dt_bias, b=b, scale=scale
        )
        output.copy_(result[0])
        new_state.copy_(result[1])

    @torch.no_grad()
    def _trace_reference(self, q, k, v, state, A_log, a, dt_bias, b, scale):
        group = v.shape[2] // q.shape[2]
        q = q[:, 0].float().repeat_interleave(group, dim=1)
        k = k[:, 0].float().repeat_interleave(group, dim=1)
        decay = torch.exp(-A_log.exp() * torch.nn.functional.softplus(a[:, 0].float() + dt_bias))
        beta = b[:, 0].float().sigmoid()
        decayed = state * decay[..., None, None]
        predicted = (decayed * k.unsqueeze(-2)).sum(dim=-1)
        delta = beta.unsqueeze(-1) * (v[:, 0].float() - predicted)
        updated = decayed + delta.unsqueeze(-1) * k.unsqueeze(-2)
        output = (updated * q.unsqueeze(-2)).sum(dim=-1) * (scale or q.shape[-1] ** -0.5)
        return output[:, None].to(v.dtype), updated

    def get_solve_signature(self):
        return {
            "q": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "k": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "v": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "state": (ctypes.POINTER(ctypes.c_float), "in"),
            "A_log": (ctypes.POINTER(ctypes.c_float), "in"),
            "a": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "dt_bias": (ctypes.POINTER(ctypes.c_float), "in"),
            "b": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "scale": (ctypes.c_float, "in"),
            "output": (ctypes.POINTER(ctypes.c_uint16), "out"),
            "new_state": (ctypes.POINTER(ctypes.c_float), "out"),
            "batch_size": (ctypes.c_int32, "in"),
            "num_q_heads": (ctypes.c_int32, "in"),
            "num_k_heads": (ctypes.c_int32, "in"),
            "num_v_heads": (ctypes.c_int32, "in"),
        }

    def _input(self, shape, dtype, example):
        if example:
            return torch.zeros(shape, dtype=dtype, device=self.device)
        return RandnTensor(shape, dtype=str(dtype).removeprefix("torch."))

    def _dense_input(self, shape, dtype, example):
        if example:
            return torch.zeros(shape, dtype=dtype, device=self.device)
        return torch.randn(shape, dtype=dtype, device=self.device)

    def _make_case(
        self, batch_size, num_q_heads, num_k_heads, num_v_heads, scale, *, example=False
    ):
        seq_len = 1
        head_size = 128

        q = (
            self._dense_input(
                (batch_size, seq_len, num_q_heads, head_size), torch.float32, example
            ).mul_(head_size**-0.5)
        ).to(torch.bfloat16)
        k = (
            self._dense_input(
                (batch_size, seq_len, num_k_heads, head_size), torch.float32, example
            ).mul_(head_size**-0.5)
        ).to(torch.bfloat16)
        v = self._input((batch_size, seq_len, num_v_heads, head_size), torch.bfloat16, example)
        state = self._input((batch_size, num_v_heads, head_size, head_size), torch.float32, example)
        A_log = self._input((num_v_heads,), torch.float32, example)
        a = self._input((batch_size, seq_len, num_v_heads), torch.bfloat16, example)
        dt_bias = self._input((num_v_heads,), torch.float32, example)
        b = self._input((batch_size, seq_len, num_v_heads), torch.bfloat16, example)
        output = OutTensor((batch_size, seq_len, num_v_heads, head_size), dtype="bfloat16")
        new_state = OutTensor((batch_size, num_v_heads, head_size, head_size), dtype="float32")
        return {
            "q": q,
            "k": k,
            "v": v,
            "state": state,
            "A_log": A_log,
            "a": a,
            "dt_bias": dt_bias,
            "b": b,
            "scale": scale,
            "output": output,
            "new_state": new_state,
            "batch_size": batch_size,
            "num_q_heads": num_q_heads,
            "num_k_heads": num_k_heads,
            "num_v_heads": num_v_heads,
        }

    def generate_example_test(self):
        return self._make_case(1, 4, 4, 8, 0.08838834764831843, example=True)

    def generate_functional_test(self):
        return [
            self._make_case(1, 16, 16, 32, 0.08838834764831845),
            self._make_case(64, 16, 16, 32, 0.08838834764831845),
            self._make_case(2, 16, 16, 32, 0.08838834764831845),
            self._make_case(4, 16, 16, 32, 0.08838834764831845),
            self._make_case(8, 16, 16, 32, 0.08838834764831845),
            self._make_case(16, 16, 16, 32, 0.08838834764831845),
            self._make_case(32, 16, 16, 32, 0.08838834764831845),
            self._make_case(1, 4, 4, 8, 0.08838834764831843),
            self._make_case(64, 4, 4, 8, 0.08838834764831843),
            self._make_case(4, 4, 4, 8, 0.08838834764831843),
            self._make_case(8, 4, 4, 8, 0.08838834764831843),
            self._make_case(16, 4, 4, 8, 0.08838834764831843),
            self._make_case(32, 4, 4, 8, 0.08838834764831843),
            self._make_case(48, 4, 4, 8, 0.08838834764831843),
            self._make_case(1, 8, 8, 16, 0.08838834764831843),
            self._make_case(64, 8, 8, 16, 0.08838834764831843),
            self._make_case(4, 8, 8, 16, 0.08838834764831843),
            self._make_case(8, 8, 8, 16, 0.08838834764831843),
            self._make_case(16, 8, 8, 16, 0.08838834764831843),
            self._make_case(32, 8, 8, 16, 0.08838834764831843),
            self._make_case(48, 8, 8, 16, 0.08838834764831843),
        ]

    def generate_performance_test(self):
        return self._make_case(64, 16, 16, 32, 0.08838834764831845)
