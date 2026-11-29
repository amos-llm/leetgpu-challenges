# Adapted from FlashInfer Trace (Apache-2.0).
import ctypes
import math

import torch
from core.challenge_base import ChallengeBase, OutTensor, RandnTensor


class Challenge(ChallengeBase):
    name = "Grouped Query Attention Paged Decode with Last Page Lengths"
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
        kv_last_page_len,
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
        page_size = 64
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
        assert kv_last_page_len.shape == (batch_size,)
        assert kv_last_page_len.dtype == torch.int32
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
            kv_last_page_len=kv_last_page_len,
            sm_scale=sm_scale,
        )
        output.copy_(result[0])
        lse.copy_(result[1])

    @torch.no_grad()
    def _trace_reference(
        self, q, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len, sm_scale
    ):
        output = q.new_zeros((*q.shape[:2], v_cache.shape[-1]))
        lse = torch.full(q.shape[:2], -torch.inf, device=q.device, dtype=torch.float32)
        offsets = kv_indptr.tolist()
        queries = range(q.shape[0] + 1)
        last_lengths = kv_last_page_len.tolist()
        for batch in range(len(offsets) - 1):
            start, end = queries[batch : batch + 2]
            kv_start, kv_end = offsets[batch : batch + 2]
            if start == end or kv_start == kv_end:
                continue
            pages = kv_indices[kv_start:kv_end].long()
            key_count = (kv_end - kv_start - 1) * k_cache.shape[1] + last_lengths[batch]
            if key_count == 0:
                continue
            keys = k_cache[pages].flatten(0, 1)[:key_count].float()
            other = v_cache[pages].flatten(0, 1)[:key_count].float()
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
            "kv_last_page_len": (ctypes.POINTER(ctypes.c_int32), "in"),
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
        page_size = 64
        sequences = len_indptr - 1
        order = torch.arange(len_indptr, device=device, dtype=torch.int64)
        kv_offsets = order * num_kv_indices // sequences
        kv_indptr = kv_offsets.to(torch.int32)

        page_ids = torch.arange(num_kv_indices, device=device, dtype=torch.int32)
        page_start = 0 if example else torch.randint(num_pages, (), device=device)
        stride = 1 if example else num_pages - 1
        kv_indices = ((page_ids.to(torch.int64) * stride + page_start) % num_pages).int()

        page_counts = kv_indptr.diff()
        kv_last_page_len = torch.zeros((batch_size,), device=device, dtype=torch.int32)
        kv_last_page_len[:sequences] = (page_counts > 0).int() * (page_size // 2)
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
            "kv_last_page_len": kv_last_page_len,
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
        return self._make_case(1, 6, 128, 6, 1, 2, 4, 0.08838834764831845, example=True)

    def generate_functional_test(self):
        return [
            self._make_case(1, 16, 128, 116, 2, 2, 52, 0.08838834764831843),
            self._make_case(4, 16, 128, 5266, 2, 5, 1284, 0.08838834764831843),
            self._make_case(1, 20, 128, 52, 4, 2, 51, 0.08838834764831843),
            self._make_case(2, 20, 128, 1624, 4, 3, 500, 0.08838834764831843),
            self._make_case(1, 24, 128, 425, 4, 2, 361, 0.08838834764831843),
            self._make_case(4, 24, 128, 1729, 4, 5, 275, 0.08838834764831843),
            self._make_case(1, 24, 128, 6, 8, 2, 4, 0.08838834764831845),
            self._make_case(128, 24, 128, 514, 8, 129, 512, 0.08838834764831845),
            self._make_case(1, 32, 128, 6, 16, 2, 4, 0.08838834764831845),
            self._make_case(128, 32, 128, 514, 16, 129, 512, 0.08838834764831845),
            self._make_case(1, 32, 128, 115, 4, 2, 51, 0.08838834764831843),
            self._make_case(4096, 32, 128, 1, 4, 4097, 4096, 0.08838834764831843),
            self._make_case(4, 32, 128, 349, 8, 5, 212, 0.08838834764831843),
            self._make_case(8, 32, 128, 910, 8, 9, 640, 0.08838834764831843),
            self._make_case(1, 32, 64, 66, 8, 2, 2, 0.08838834764831843),
            self._make_case(1, 32, 64, 120, 8, 2, 56, 0.08838834764831843),
            self._make_case(1, 6, 128, 6, 1, 2, 4, 0.08838834764831845),
            self._make_case(128, 6, 128, 514, 1, 129, 512, 0.08838834764831845),
        ]

    def generate_performance_test(self):
        return self._make_case(4096, 32, 128, 1, 4, 4097, 4096, 0.08838834764831843)
