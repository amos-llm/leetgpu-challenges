# Adapted from FlashInfer Trace (Apache-2.0).
import ctypes
import math

import torch
from core.challenge_base import ChallengeBase, OutTensor, RandnTensor


class Challenge(ChallengeBase):
    name = "Grouped Query Attention Paged Decode"
    atol = 2e-04
    rtol = 8e-03
    num_gpus = 1
    access_tier = "free"

    def reference_impl(
        self,
        q,
        k_cache,
        v_cache,
        kv_indptr,
        kv_indices,
        sm_scale,
        output,
        lse,
        batch_size,
        num_qo_heads,
        head_dim,
        num_pages,
        num_kv_heads,
        len_indptr,
        num_kv_indices,
    ):
        page_size = 1
        assert q.shape == (batch_size, num_qo_heads, head_dim)
        assert q.dtype == torch.bfloat16
        assert k_cache.shape == (num_pages, page_size, num_kv_heads, head_dim)
        assert k_cache.dtype == torch.bfloat16
        assert v_cache.shape == (num_pages, page_size, num_kv_heads, head_dim)
        assert v_cache.dtype == torch.bfloat16
        assert kv_indptr.shape == (len_indptr,)
        assert kv_indptr.dtype == torch.int32
        assert kv_indices.shape == (num_kv_indices,)
        assert kv_indices.dtype == torch.int32
        assert output.shape == (batch_size, num_qo_heads, head_dim)
        assert output.dtype == torch.bfloat16
        assert lse.shape == (batch_size, num_qo_heads)
        assert lse.dtype == torch.float32
        result = self._trace_reference(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            kv_indptr=kv_indptr,
            kv_indices=kv_indices,
            sm_scale=sm_scale,
        )
        output.copy_(result[0])
        lse.copy_(result[1])

    @torch.no_grad()
    def _trace_reference(self, q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale):
        output = q.new_zeros((*q.shape[:2], v_cache.shape[-1]))
        lse = torch.full(q.shape[:2], -torch.inf, device=q.device, dtype=torch.float32)
        offsets = kv_indptr.tolist()
        queries = range(q.shape[0] + 1)
        for batch in range(len(offsets) - 1):
            start, end = queries[batch : batch + 2]
            kv_start, kv_end = offsets[batch : batch + 2]
            if start == end or kv_start == kv_end:
                continue
            pages = kv_indices[kv_start:kv_end].long()
            keys = k_cache[pages].flatten(0, 1).float()
            other = v_cache[pages].flatten(0, 1).float()
            group = q.shape[1] // keys.shape[1]
            keys = keys.transpose(0, 1).repeat_interleave(group, dim=0)
            other = other.transpose(0, 1).repeat_interleave(group, dim=0)
            for chunk_start in range(start, end, 256):
                chunk_end = min(chunk_start + 256, end)
                query = q[chunk_start:chunk_end].float().transpose(0, 1)
                scores = (query @ keys.transpose(-1, -2)) * sm_scale
                lse[chunk_start:chunk_end] = (scores.logsumexp(-1) / math.log(2.0)).transpose(0, 1)
                weights = scores.softmax(-1)
                output[chunk_start:chunk_end] = (weights @ other).transpose(0, 1)
        return output, lse

    def get_solve_signature(self):
        return {
            "q": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "k_cache": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "v_cache": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "kv_indptr": (ctypes.POINTER(ctypes.c_int32), "in"),
            "kv_indices": (ctypes.POINTER(ctypes.c_int32), "in"),
            "sm_scale": (ctypes.c_float, "in"),
            "output": (ctypes.POINTER(ctypes.c_uint16), "out"),
            "lse": (ctypes.POINTER(ctypes.c_float), "out"),
            "batch_size": (ctypes.c_int32, "in"),
            "num_qo_heads": (ctypes.c_int32, "in"),
            "head_dim": (ctypes.c_int32, "in"),
            "num_pages": (ctypes.c_int32, "in"),
            "num_kv_heads": (ctypes.c_int32, "in"),
            "len_indptr": (ctypes.c_int32, "in"),
            "num_kv_indices": (ctypes.c_int32, "in"),
        }

    def _input(self, shape, dtype, example):
        if example:
            return torch.zeros(shape, dtype=dtype, device=self.device)
        return RandnTensor(shape, dtype=str(dtype).removeprefix("torch."))

    def _make_case(
        self,
        batch_size,
        num_qo_heads,
        head_dim,
        num_pages,
        num_kv_heads,
        len_indptr,
        num_kv_indices,
        sm_scale,
        *,
        example=False
    ):
        device = self.device
        page_size = 1
        sequences = len_indptr - 1
        order = torch.arange(len_indptr, device=device, dtype=torch.int64)
        kv_offsets = order * num_kv_indices // sequences
        kv_indptr = kv_offsets.to(torch.int32)

        page_ids = torch.arange(num_kv_indices, device=device, dtype=torch.int32)
        page_start = 0 if example else torch.randint(num_pages, (), device=device)
        stride = 1 if example else num_pages - 1
        kv_indices = ((page_ids.to(torch.int64) * stride + page_start) % num_pages).int()
        q = self._input((batch_size, num_qo_heads, head_dim), torch.bfloat16, example)
        k_cache = self._input(
            (num_pages, page_size, num_kv_heads, head_dim), torch.bfloat16, example
        )
        v_cache = self._input(
            (num_pages, page_size, num_kv_heads, head_dim), torch.bfloat16, example
        )
        output = OutTensor((batch_size, num_qo_heads, head_dim), dtype="bfloat16")
        lse = OutTensor((batch_size, num_qo_heads), dtype="float32")
        return {
            "q": q,
            "k_cache": k_cache,
            "v_cache": v_cache,
            "kv_indptr": kv_indptr,
            "kv_indices": kv_indices,
            "sm_scale": sm_scale,
            "output": output,
            "lse": lse,
            "batch_size": batch_size,
            "num_qo_heads": num_qo_heads,
            "head_dim": head_dim,
            "num_pages": num_pages,
            "num_kv_heads": num_kv_heads,
            "len_indptr": len_indptr,
            "num_kv_indices": num_kv_indices,
        }

    def generate_example_test(self):
        return self._make_case(1, 5, 128, 3, 1, 2, 2, 0.08838834764831843, example=True)

    def generate_functional_test(self):
        return [
            self._make_case(1, 16, 128, 53, 2, 2, 52, 0.08838834764831843),
            self._make_case(64, 16, 128, 15997, 2, 65, 3356, 0.08838834764831843),
            self._make_case(1, 20, 128, 52, 4, 2, 51, 0.08838834764831843),
            self._make_case(64, 20, 128, 15996, 4, 65, 3292, 0.08838834764831843),
            self._make_case(1, 24, 128, 9, 8, 2, 8, 0.08838834764831843),
            self._make_case(15, 24, 128, 42784, 8, 16, 9625, 0.08838834764831843),
            self._make_case(1, 32, 128, 258, 16, 2, 256, 0.08838834764831845),
            self._make_case(128, 32, 128, 32770, 16, 129, 32768, 0.08838834764831845),
            self._make_case(1, 32, 128, 8, 4, 2, 7, 0.0883883461356163),
            self._make_case(64, 32, 128, 61535, 4, 65, 61519, 0.0883883461356163),
            self._make_case(1, 32, 128, 11, 8, 2, 10, 0.0883883461356163),
            self._make_case(64, 32, 128, 68237, 8, 65, 58966, 0.0883883461356163),
            self._make_case(1, 32, 64, 9, 8, 2, 8, 0.08838834764831843),
            self._make_case(1, 32, 64, 73, 8, 2, 56, 0.08838834764831843),
            self._make_case(1, 48, 128, 62, 8, 2, 61, 0.08838834764831843),
            self._make_case(64, 48, 128, 19696, 8, 65, 4373, 0.08838834764831843),
            self._make_case(1, 5, 128, 3, 1, 2, 2, 0.08838834764831843),
            self._make_case(63, 5, 128, 53173, 1, 64, 19134, 0.08838834764831843),
            self._make_case(1, 6, 128, 258, 1, 2, 256, 0.08838834764831845),
            self._make_case(128, 6, 128, 32770, 1, 129, 32768, 0.08838834764831845),
        ]

    def generate_performance_test(self):
        return self._make_case(128, 32, 128, 32770, 16, 129, 32768, 0.08838834764831845)
