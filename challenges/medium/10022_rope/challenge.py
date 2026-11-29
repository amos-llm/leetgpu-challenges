# Adapted from FlashInfer Trace (Apache-2.0).
import ctypes

import torch
from core.challenge_base import ChallengeBase, OutTensor, RandnTensor


class Challenge(ChallengeBase):
    name = "Inference NeoX Rotary Embedding"
    atol = 2e-04
    rtol = 8e-03
    num_gpus = 1
    access_tier = "free"

    def reference_impl(
        self,
        q,
        k,
        cos_sin_cache,
        positions,
        q_out,
        k_out,
        num_tokens,
        num_qo_heads,
        num_kv_heads,
        max_seq_len,
    ):
        head_size = 128
        rotary_dim = 64
        assert q.shape == (num_tokens, num_qo_heads, head_size)
        assert q.dtype == torch.bfloat16
        assert k.shape == (num_tokens, num_kv_heads, head_size)
        assert k.dtype == torch.bfloat16
        assert cos_sin_cache.shape == (max_seq_len, rotary_dim)
        assert cos_sin_cache.dtype == torch.float32
        assert positions.shape == (num_tokens,)
        assert positions.dtype == torch.int64
        assert q_out.shape == (num_tokens, num_qo_heads, head_size)
        assert q_out.dtype == torch.bfloat16
        assert k_out.shape == (num_tokens, num_kv_heads, head_size)
        assert k_out.dtype == torch.bfloat16
        result = self._trace_reference(q=q, k=k, cos_sin_cache=cos_sin_cache, positions=positions)
        q_out.copy_(result[0])
        k_out.copy_(result[1])

    @torch.no_grad()
    def _trace_reference(self, q, k, cos_sin_cache, positions):
        head_size = 128
        rotary_dim = 64
        num_tokens = q.shape[0]
        assert q.shape[-1] == head_size
        assert cos_sin_cache.shape[-1] == rotary_dim
        cos_sin = cos_sin_cache[positions]
        cos, sin = cos_sin.chunk(2, dim=-1)

        def apply_rotary_emb_neox(x, cos, sin):
            """NeoX-style: split into first/second half, rotate, concatenate."""
            cos = cos.unsqueeze(-2).to(x.dtype)
            sin = sin.unsqueeze(-2).to(x.dtype)
            x1, x2 = torch.chunk(x, 2, dim=-1)
            o1 = x1 * cos - x2 * sin
            o2 = x2 * cos + x1 * sin
            return torch.cat((o1, o2), dim=-1)

        q_f32 = q.to(torch.float32)
        q_shape = q_f32.shape
        q_3d = q_f32.view(num_tokens, -1, head_size)
        q_rot = q_3d[..., :rotary_dim]
        q_pass = q_3d[..., rotary_dim:]
        q_rot = apply_rotary_emb_neox(q_rot, cos, sin)
        q_out = torch.cat((q_rot, q_pass), dim=-1).reshape(q_shape).to(q.dtype)
        k_f32 = k.to(torch.float32)
        k_shape = k_f32.shape
        k_3d = k_f32.view(num_tokens, -1, head_size)
        k_rot = k_3d[..., :rotary_dim]
        k_pass = k_3d[..., rotary_dim:]
        k_rot = apply_rotary_emb_neox(k_rot, cos, sin)
        k_out = torch.cat((k_rot, k_pass), dim=-1).reshape(k_shape).to(k.dtype)
        return (q_out, k_out)

    def get_solve_signature(self):
        return {
            "q": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "k": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "cos_sin_cache": (ctypes.POINTER(ctypes.c_float), "in"),
            "positions": (ctypes.POINTER(ctypes.c_int64), "in"),
            "q_out": (ctypes.POINTER(ctypes.c_uint16), "out"),
            "k_out": (ctypes.POINTER(ctypes.c_uint16), "out"),
            "num_tokens": (ctypes.c_int32, "in"),
            "num_qo_heads": (ctypes.c_int32, "in"),
            "num_kv_heads": (ctypes.c_int32, "in"),
            "max_seq_len": (ctypes.c_int32, "in"),
        }

    def _input(self, shape, dtype, example):
        if example:
            return torch.zeros(shape, dtype=dtype, device=self.device)
        return RandnTensor(shape, dtype=str(dtype).removeprefix("torch."))

    def _make_case(self, num_tokens, num_qo_heads, num_kv_heads, max_seq_len, *, example=False):
        device = self.device
        head_size = 128
        rotary_dim = 64
        frequency = torch.arange(rotary_dim // 2, device=device, dtype=torch.float32)
        frequency = 10000.0 ** (-2 * frequency / rotary_dim)
        position_axis = torch.arange(max_seq_len, device=device)
        phase = position_axis[:, None] * frequency
        cos_sin_cache = torch.cat((phase.cos(), phase.sin()), dim=-1)
        positions = torch.arange(num_tokens, device=device, dtype=torch.int64) % max_seq_len
        q = self._input((num_tokens, num_qo_heads, head_size), torch.bfloat16, example)
        k = self._input((num_tokens, num_kv_heads, head_size), torch.bfloat16, example)
        q_out = OutTensor((num_tokens, num_qo_heads, head_size), dtype="bfloat16")
        k_out = OutTensor((num_tokens, num_kv_heads, head_size), dtype="bfloat16")
        return {
            "q": q,
            "k": k,
            "cos_sin_cache": cos_sin_cache,
            "positions": positions,
            "q_out": q_out,
            "k_out": k_out,
            "num_tokens": num_tokens,
            "num_qo_heads": num_qo_heads,
            "num_kv_heads": num_kv_heads,
            "max_seq_len": max_seq_len,
        }

    def generate_example_test(self):
        return self._make_case(32, 32, 4, 4096, example=True)

    def generate_functional_test(self):
        return [
            self._make_case(32, 32, 4, 4096),
            self._make_case(2048, 32, 4, 4096),
            self._make_case(64, 32, 4, 4096),
            self._make_case(128, 32, 4, 4096),
            self._make_case(256, 32, 4, 4096),
            self._make_case(512, 32, 4, 4096),
            self._make_case(1024, 32, 4, 4096),
        ]

    def generate_performance_test(self):
        return self._make_case(2048, 32, 4, 4096)
