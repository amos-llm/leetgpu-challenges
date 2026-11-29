# Adapted from FlashInfer Trace (Apache-2.0).
import ctypes
import math

import torch
from core.challenge_base import ChallengeBase, OutTensor, RandnTensor


class Challenge(ChallengeBase):
    name = "DeepSeek Sparse Attention"
    atol = 2e-04
    rtol = 8e-03
    num_gpus = 1
    access_tier = "free"

    def reference_impl(
        self,
        q_nope,
        q_pe,
        ckv_cache,
        kpe_cache,
        sparse_indices,
        sm_scale,
        output,
        lse,
        num_tokens,
        num_pages,
        page_size,
    ):
        num_qo_heads = 16
        head_dim_ckv = 512
        head_dim_kpe = 64
        topk = 2048
        assert q_nope.shape == (num_tokens, num_qo_heads, head_dim_ckv)
        assert q_nope.dtype == torch.bfloat16
        assert q_pe.shape == (num_tokens, num_qo_heads, head_dim_kpe)
        assert q_pe.dtype == torch.bfloat16
        assert ckv_cache.shape == (num_pages, page_size, head_dim_ckv)
        assert ckv_cache.dtype == torch.bfloat16
        assert kpe_cache.shape == (num_pages, page_size, head_dim_kpe)
        assert kpe_cache.dtype == torch.bfloat16
        assert sparse_indices.shape == (num_tokens, topk)
        assert sparse_indices.dtype == torch.int32
        assert output.shape == (num_tokens, num_qo_heads, head_dim_ckv)
        assert output.dtype == torch.bfloat16
        assert lse.shape == (num_tokens, num_qo_heads)
        assert lse.dtype == torch.float32
        result = self._trace_reference(
            q_nope=q_nope,
            q_pe=q_pe,
            ckv_cache=ckv_cache,
            kpe_cache=kpe_cache,
            sparse_indices=sparse_indices,
            sm_scale=sm_scale,
        )
        output.copy_(result[0])
        lse.copy_(result[1])

    @torch.no_grad()
    def _trace_reference(self, q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale):
        valid = sparse_indices != -1
        slots = sparse_indices.clamp_min(0).long()
        ckv = ckv_cache.flatten(0, 1)[slots].float()
        kpe = kpe_cache.flatten(0, 1)[slots].float()
        logits = q_nope.float() @ ckv.transpose(-1, -2) + q_pe.float() @ kpe.transpose(-1, -2)
        logits = (logits * sm_scale).masked_fill(~valid[:, None, :], -torch.inf)
        has_keys = valid.any(dim=-1)[:, None, None]
        weights = logits.masked_fill(~has_keys, 0).softmax(dim=-1).masked_fill(~has_keys, 0)
        return (weights @ ckv).to(q_nope.dtype), logits.logsumexp(dim=-1) / math.log(2.0)

    def get_solve_signature(self):
        return {
            "q_nope": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "q_pe": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "ckv_cache": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "kpe_cache": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "sparse_indices": (ctypes.POINTER(ctypes.c_int32), "in"),
            "sm_scale": (ctypes.c_float, "in"),
            "output": (ctypes.POINTER(ctypes.c_uint16), "out"),
            "lse": (ctypes.POINTER(ctypes.c_float), "out"),
            "num_tokens": (ctypes.c_int32, "in"),
            "num_pages": (ctypes.c_int32, "in"),
            "page_size": (ctypes.c_int32, "in"),
        }

    def _input(self, shape, dtype, example):
        if example:
            return torch.zeros(shape, dtype=dtype, device=self.device)
        return RandnTensor(shape, dtype=str(dtype).removeprefix("torch."))

    def _make_case(self, num_tokens, num_pages, page_size, sm_scale, *, example=False):
        device = self.device
        num_qo_heads = 16
        head_dim_ckv = 512
        head_dim_kpe = 64
        topk = 2048
        ranks = torch.arange(topk, dtype=torch.int32, device=device)
        slot_count = num_pages * page_size
        starts = torch.arange(num_tokens, device=device, dtype=torch.int32)[:, None]
        stride = max(slot_count // topk, 1)
        sparse_indices = (starts + ranks * stride) % slot_count
        counts = min(slot_count, topk) - (starts % 7)
        sparse_indices.masked_fill_(ranks >= counts.clamp_min(1), -1)
        q_nope = self._input((num_tokens, num_qo_heads, head_dim_ckv), torch.bfloat16, example)
        q_pe = self._input((num_tokens, num_qo_heads, head_dim_kpe), torch.bfloat16, example)
        ckv_cache = self._input((num_pages, page_size, head_dim_ckv), torch.bfloat16, example)
        kpe_cache = self._input((num_pages, page_size, head_dim_kpe), torch.bfloat16, example)
        output = OutTensor((num_tokens, num_qo_heads, head_dim_ckv), dtype="bfloat16")
        lse = OutTensor((num_tokens, num_qo_heads), dtype="float32")
        return {
            "q_nope": q_nope,
            "q_pe": q_pe,
            "ckv_cache": ckv_cache,
            "kpe_cache": kpe_cache,
            "sparse_indices": sparse_indices,
            "sm_scale": sm_scale,
            "output": output,
            "lse": lse,
            "num_tokens": num_tokens,
            "num_pages": num_pages,
            "page_size": page_size,
        }

    def generate_example_test(self):
        return self._make_case(1, 4096, 1, 0.07216878364870322, example=True)

    def generate_functional_test(self):
        return [
            self._make_case(1, 4096, 1, 0.07216878364870322),
            self._make_case(64, 4096, 1, 0.07216878364870322),
            self._make_case(2, 4096, 1, 0.07216878364870322),
            self._make_case(4, 4096, 1, 0.07216878364870322),
            self._make_case(8, 4096, 1, 0.07216878364870322),
            self._make_case(16, 4096, 1, 0.07216878364870322),
            self._make_case(32, 4096, 1, 0.07216878364870322),
            self._make_case(1, 6419, 64, 0.1352337788608801),
            self._make_case(62, 6465, 64, 0.1352337788608801),
            self._make_case(11, 6465, 64, 0.1352337788608801),
            self._make_case(23, 6465, 64, 0.1352337788608801),
        ]

    def generate_performance_test(self):
        return self._make_case(64, 4096, 1, 0.07216878364870322)
