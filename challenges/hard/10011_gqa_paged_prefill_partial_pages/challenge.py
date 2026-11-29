# Adapted from FlashInfer Trace (Apache-2.0).
import ctypes
import math

import torch
from core.challenge_base import ChallengeBase, OutTensor, RandnTensor


class Challenge(ChallengeBase):
    name = "Grouped Query Attention Paged Prefill with Last Page Lengths"
    atol = 2e-04
    rtol = 8e-03
    num_gpus = 1
    access_tier = "free"

    def reference_impl(
        self,
        q,
        k_cache,
        v_cache,
        qo_indptr,
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        sm_scale,
        output,
        lse,
        total_q,
        num_qo_heads,
        head_dim,
        num_pages,
        num_kv_heads,
        len_indptr,
        num_kv_indices,
        last_page_lengths,
    ):
        page_size = 64
        assert q.shape == (total_q, num_qo_heads, head_dim)
        assert q.dtype == torch.bfloat16
        assert k_cache.shape == (num_pages, page_size, num_kv_heads, head_dim)
        assert k_cache.dtype == torch.bfloat16
        assert v_cache.shape == (num_pages, page_size, num_kv_heads, head_dim)
        assert v_cache.dtype == torch.bfloat16
        assert qo_indptr.shape == (len_indptr,)
        assert qo_indptr.dtype == torch.int32
        assert kv_indptr.shape == (len_indptr,)
        assert kv_indptr.dtype == torch.int32
        assert kv_indices.shape == (num_kv_indices,)
        assert kv_indices.dtype == torch.int32
        assert kv_last_page_len.shape == (last_page_lengths,)
        assert kv_last_page_len.dtype == torch.int32
        assert output.shape == (total_q, num_qo_heads, head_dim)
        assert output.dtype == torch.bfloat16
        assert lse.shape == (total_q, num_qo_heads)
        assert lse.dtype == torch.float32
        result = self._trace_reference(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            qo_indptr=qo_indptr,
            kv_indptr=kv_indptr,
            kv_indices=kv_indices,
            kv_last_page_len=kv_last_page_len,
            sm_scale=sm_scale,
        )
        output.copy_(result[0])
        lse.copy_(result[1])

    @torch.no_grad()
    def _trace_reference(
        self, q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, kv_last_page_len, sm_scale
    ):
        output = q.new_zeros((*q.shape[:2], v_cache.shape[-1]))
        lse = torch.full(q.shape[:2], -torch.inf, device=q.device, dtype=torch.float32)
        offsets = kv_indptr.tolist()
        queries = qo_indptr.tolist()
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
            key_count = keys.shape[1]
            key_pos = torch.arange(key_count, device=q.device)
            prefix = key_count - (end - start)
            for chunk_start in range(start, end, 256):
                chunk_end = min(chunk_start + 256, end)
                query = q[chunk_start:chunk_end].float().transpose(0, 1)
                scores = (query @ keys.transpose(-1, -2)) * sm_scale
                query_pos = torch.arange(chunk_start - start, chunk_end - start, device=q.device)
                mask = key_pos[None, :] > (query_pos[:, None] + prefix)
                scores = scores.masked_fill(mask, -torch.inf)
                lse[chunk_start:chunk_end] = (scores.logsumexp(-1) / math.log(2.0)).transpose(0, 1)
                weights = scores.softmax(-1)
                weights = weights.masked_fill(mask.all(-1, keepdim=True), 0)
                output[chunk_start:chunk_end] = (weights @ other).transpose(0, 1)
        return output, lse

    def get_solve_signature(self):
        return {
            "q": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "k_cache": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "v_cache": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "qo_indptr": (ctypes.POINTER(ctypes.c_int32), "in"),
            "kv_indptr": (ctypes.POINTER(ctypes.c_int32), "in"),
            "kv_indices": (ctypes.POINTER(ctypes.c_int32), "in"),
            "kv_last_page_len": (ctypes.POINTER(ctypes.c_int32), "in"),
            "sm_scale": (ctypes.c_float, "in"),
            "output": (ctypes.POINTER(ctypes.c_uint16), "out"),
            "lse": (ctypes.POINTER(ctypes.c_float), "out"),
            "total_q": (ctypes.c_int32, "in"),
            "num_qo_heads": (ctypes.c_int32, "in"),
            "head_dim": (ctypes.c_int32, "in"),
            "num_pages": (ctypes.c_int32, "in"),
            "num_kv_heads": (ctypes.c_int32, "in"),
            "len_indptr": (ctypes.c_int32, "in"),
            "num_kv_indices": (ctypes.c_int32, "in"),
            "last_page_lengths": (ctypes.c_int32, "in"),
        }

    def _input(self, shape, dtype, example):
        if example:
            return torch.zeros(shape, dtype=dtype, device=self.device)
        return RandnTensor(shape, dtype=str(dtype).removeprefix("torch."))

    def _make_case(
        self,
        total_q,
        num_qo_heads,
        head_dim,
        num_pages,
        num_kv_heads,
        len_indptr,
        num_kv_indices,
        last_page_lengths,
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

        qo_indptr = (kv_offsets * total_q // num_kv_indices).to(torch.int32)

        page_ids = torch.arange(num_kv_indices, device=device, dtype=torch.int32)
        page_start = 0 if example else torch.randint(num_pages, (), device=device)
        stride = 1 if example else num_pages - 1
        kv_indices = ((page_ids.to(torch.int64) * stride + page_start) % num_pages).int()

        page_counts = kv_indptr.diff()
        needed = qo_indptr.diff() - (page_counts - 1) * page_size
        last = torch.where(page_counts > 0, needed.clamp(page_size // 2, page_size), 0)
        kv_last_page_len = torch.zeros((last_page_lengths,), device=device, dtype=torch.int32)
        kv_last_page_len[:sequences] = last
        q = self._input((total_q, num_qo_heads, head_dim), torch.bfloat16, example)
        k_cache = self._input(
            (num_pages, page_size, num_kv_heads, head_dim), torch.bfloat16, example
        )
        v_cache = self._input(
            (num_pages, page_size, num_kv_heads, head_dim), torch.bfloat16, example
        )
        output = OutTensor((total_q, num_qo_heads, head_dim), dtype="bfloat16")
        lse = OutTensor((total_q, num_qo_heads), dtype="float32")
        return {
            "q": q,
            "k_cache": k_cache,
            "v_cache": v_cache,
            "qo_indptr": qo_indptr,
            "kv_indptr": kv_indptr,
            "kv_indices": kv_indices,
            "kv_last_page_len": kv_last_page_len,
            "sm_scale": sm_scale,
            "output": output,
            "lse": lse,
            "total_q": total_q,
            "num_qo_heads": num_qo_heads,
            "head_dim": head_dim,
            "num_pages": num_pages,
            "num_kv_heads": num_kv_heads,
            "len_indptr": len_indptr,
            "num_kv_indices": num_kv_indices,
            "last_page_lengths": last_page_lengths,
        }

    def generate_example_test(self):
        return self._make_case(4, 32, 64, 1, 8, 2, 4, 2, 0.08838834764831843, example=True)

    def generate_functional_test(self):
        return [
            self._make_case(1, 16, 128, 16, 1, 2, 1, 2, 0.08838834764831843),
            self._make_case(93, 16, 128, 1233, 1, 2, 93, 2, 0.08838834764831843),
            self._make_case(1, 16, 128, 65, 2, 2, 1, 2, 0.08838834764831843),
            self._make_case(106, 16, 128, 682, 2, 2, 106, 2, 0.08838834764831843),
            self._make_case(1, 20, 128, 65, 4, 2, 1, 2, 0.08838834764831843),
            self._make_case(154, 20, 128, 218, 4, 2, 154, 2, 0.08838834764831843),
            self._make_case(1, 24, 128, 65, 4, 2, 1, 2, 0.08838834764831843),
            self._make_case(7, 24, 128, 71, 4, 2, 7, 2, 0.08838834764831843),
            self._make_case(1, 24, 128, 17, 8, 2, 1, 2, 0.08838834764831843),
            self._make_case(170, 24, 128, 1142, 8, 2, 170, 2, 0.08838834764831843),
            self._make_case(16, 32, 128, 6, 16, 2, 4, 2, 0.08838834764831845),
            self._make_case(2048, 32, 128, 514, 16, 129, 512, 129, 0.08838834764831845),
            self._make_case(992, 32, 128, 16, 4, 2, 16, 2, 0.08838834764831843),
            self._make_case(16, 32, 128, 6, 8, 2, 4, 1, 0.08838834764831845),
            self._make_case(2048, 32, 128, 514, 8, 129, 512, 128, 0.08838834764831845),
            self._make_case(4, 32, 64, 1, 8, 2, 4, 2, 0.08838834764831843),
            self._make_case(16, 5, 128, 6, 1, 2, 4, 1, 0.08838834764831845),
            self._make_case(2048, 5, 128, 514, 1, 129, 512, 128, 0.08838834764831845),
            self._make_case(16, 6, 128, 6, 1, 2, 4, 1, 0.08838834764831845),
            self._make_case(2048, 6, 128, 514, 1, 129, 512, 128, 0.08838834764831845),
        ]

    def generate_performance_test(self):
        return self._make_case(170, 24, 128, 1142, 8, 2, 170, 2, 0.08838834764831843)
