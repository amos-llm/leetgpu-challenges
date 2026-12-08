# Adapted from FlashInfer Trace (Apache-2.0).
import ctypes
import math

import torch
from core.challenge_base import ChallengeBase, OutTensor, RandnTensor


class Challenge(ChallengeBase):
    name = "Latent Attention Paged Prefill"
    # FlashInfer-Bench default evaluator; MoE uses its op-specific matched ratio.
    atol = 1e-2
    rtol = 1e-2
    required_matched_ratio = 1.0
    num_gpus = 1
    access_tier = "free"

    @torch.no_grad()
    def reference_impl(
        self,
        q_nope,
        q_pe,
        ckv_cache,
        kpe_cache,
        qo_indptr,
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        sm_scale,
        output,
        lse,
        total_q,
        num_pages,
        len_indptr,
        num_kv_indices,
        batch_size,
        max_seqlen_q,
        max_seqlen_k,
    ):
        num_qo_heads = 16
        head_dim_ckv = 512
        head_dim_kpe = 64
        page_size = 64
        assert q_nope.shape == (total_q, num_qo_heads, head_dim_ckv)
        assert q_nope.dtype == torch.bfloat16
        assert q_pe.shape == (total_q, num_qo_heads, head_dim_kpe)
        assert q_pe.dtype == torch.bfloat16
        assert ckv_cache.shape == (num_pages, page_size, head_dim_ckv)
        assert ckv_cache.dtype == torch.bfloat16
        assert kpe_cache.shape == (num_pages, page_size, head_dim_kpe)
        assert kpe_cache.dtype == torch.bfloat16
        assert qo_indptr.shape == (len_indptr,)
        assert qo_indptr.dtype == torch.int32
        assert kv_indptr.shape == (len_indptr,)
        assert kv_indptr.dtype == torch.int32
        assert kv_indices.shape == (num_kv_indices,)
        assert kv_indices.dtype == torch.int32
        assert kv_last_page_len.shape == (batch_size,)
        assert kv_last_page_len.dtype == torch.int32
        assert output.shape == (total_q, num_qo_heads, head_dim_ckv)
        assert output.dtype == torch.bfloat16
        assert lse.shape == (total_q, num_qo_heads)
        assert lse.dtype == torch.float32

        output.zero_()
        lse.fill_(-torch.inf)
        offsets = kv_indptr.tolist()
        queries = qo_indptr.tolist()
        last_lengths = kv_last_page_len.tolist()
        for batch in range(len(offsets) - 1):
            start, end = queries[batch : batch + 2]
            kv_start, kv_end = offsets[batch : batch + 2]
            if start == end or kv_start == kv_end:
                continue
            pages = kv_indices[kv_start:kv_end].long()
            key_count = (kv_end - kv_start - 1) * ckv_cache.shape[1] + last_lengths[batch]
            if key_count == 0:
                continue
            keys = ckv_cache[pages].flatten(0, 1)[:key_count].float()
            other = kpe_cache[pages].flatten(0, 1)[:key_count].float()
            key_count = keys.shape[0]
            key_pos = torch.arange(key_count, device=q_nope.device)
            prefix = key_count - (end - start)
            for chunk_start in range(start, end, 256):
                chunk_end = min(chunk_start + 256, end)
                content = q_nope[chunk_start:chunk_end].float().transpose(0, 1)
                position = q_pe[chunk_start:chunk_end].float().transpose(0, 1)
                scores = (content @ keys.T + position @ other.T) * sm_scale
                query_pos = torch.arange(
                    chunk_start - start, chunk_end - start, device=q_nope.device
                )
                mask = key_pos[None, :] > (query_pos[:, None] + prefix)
                scores = scores.masked_fill(mask, -torch.inf)
                lse[chunk_start:chunk_end] = (scores.logsumexp(-1) / math.log(2.0)).transpose(0, 1)
                weights = scores.softmax(-1)
                weights = weights.masked_fill(mask.all(-1, keepdim=True), 0)
                output[chunk_start:chunk_end] = (weights @ keys).transpose(0, 1)

    def get_solve_signature(self):
        return {
            "q_nope": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "q_pe": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "ckv_cache": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "kpe_cache": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "qo_indptr": (ctypes.POINTER(ctypes.c_int32), "in"),
            "kv_indptr": (ctypes.POINTER(ctypes.c_int32), "in"),
            "kv_indices": (ctypes.POINTER(ctypes.c_int32), "in"),
            "kv_last_page_len": (ctypes.POINTER(ctypes.c_int32), "in"),
            "sm_scale": (ctypes.c_float, "in"),
            "output": (ctypes.POINTER(ctypes.c_uint16), "out"),
            "lse": (ctypes.POINTER(ctypes.c_float), "out"),
            "total_q": (ctypes.c_int32, "in"),
            "num_pages": (ctypes.c_int32, "in"),
            "len_indptr": (ctypes.c_int32, "in"),
            "num_kv_indices": (ctypes.c_int32, "in"),
            "batch_size": (ctypes.c_int32, "in"),
            "max_seqlen_q": (ctypes.c_int32, "in"),
            "max_seqlen_k": (ctypes.c_int32, "in"),
        }

    def _input(self, shape, dtype, example):
        if example:
            return torch.zeros(shape, dtype=dtype, device=self.device)
        return RandnTensor(shape, dtype=str(dtype).removeprefix("torch."))

    def _make_case(
        self, total_q, num_pages, len_indptr, num_kv_indices, batch_size, sm_scale, *, example=False
    ):
        device = self.device
        num_qo_heads = 16
        head_dim_ckv = 512
        head_dim_kpe = 64
        page_size = 64
        sequences = len_indptr - 1
        order = torch.arange(len_indptr, device=device, dtype=torch.int64)
        kv_offsets = order * num_kv_indices // sequences
        kv_indptr = kv_offsets.to(torch.int32)

        qo_indptr = (kv_offsets * total_q // num_kv_indices).to(torch.int32)
        kv_offsets_host = [i * num_kv_indices // sequences for i in range(len_indptr)]
        qo_offsets_host = [offset * total_q // num_kv_indices for offset in kv_offsets_host]
        q_lengths = [b - a for a, b in zip(qo_offsets_host, qo_offsets_host[1:])]
        kv_lengths = [b - a for a, b in zip(kv_offsets_host, kv_offsets_host[1:])]
        max_seqlen_q = max(q_lengths)

        page_ids = torch.arange(num_kv_indices, device=device, dtype=torch.int32)
        page_start = 0 if example else torch.randint(num_pages, (), device=device)
        stride = 1 if example else num_pages - 1
        kv_indices = ((page_ids.to(torch.int64) * stride + page_start) % num_pages).int()

        pattern = [page_size // 2] if example else [1, page_size // 2, page_size - 1, page_size]
        last_host = [
            min(page_size, max(pattern[i % len(pattern)], q_len - (pages - 1) * page_size))
            if pages > 0
            else 0
            for i, (q_len, pages) in enumerate(zip(q_lengths, kv_lengths))
        ]
        max_seqlen_k = max(
            ((pages - 1) * page_size + last_len if pages > 0 else 0)
            for pages, last_len in zip(kv_lengths, last_host)
        )
        kv_last_page_len = torch.zeros((batch_size,), device=device, dtype=torch.int32)
        kv_last_page_len[:sequences] = torch.tensor(last_host, device=device, dtype=torch.int32)
        q_nope = self._input((total_q, num_qo_heads, head_dim_ckv), torch.bfloat16, example)
        q_pe = self._input((total_q, num_qo_heads, head_dim_kpe), torch.bfloat16, example)
        ckv_cache = self._input((num_pages, page_size, head_dim_ckv), torch.bfloat16, example)
        kpe_cache = self._input((num_pages, page_size, head_dim_kpe), torch.bfloat16, example)
        output = OutTensor((total_q, num_qo_heads, head_dim_ckv), dtype="bfloat16")
        lse = OutTensor((total_q, num_qo_heads), dtype="float32")
        return {
            "q_nope": q_nope,
            "q_pe": q_pe,
            "ckv_cache": ckv_cache,
            "kpe_cache": kpe_cache,
            "qo_indptr": qo_indptr,
            "kv_indptr": kv_indptr,
            "kv_indices": kv_indices,
            "kv_last_page_len": kv_last_page_len,
            "sm_scale": sm_scale,
            "output": output,
            "lse": lse,
            "total_q": total_q,
            "num_pages": num_pages,
            "len_indptr": len_indptr,
            "num_kv_indices": num_kv_indices,
            "batch_size": batch_size,
            "max_seqlen_q": max_seqlen_q,
            "max_seqlen_k": max_seqlen_k,
        }

    def generate_example_test(self):
        return self._make_case(16, 6, 2, 4, 1, 0.07216878364870322, example=True)

    def generate_functional_test(self):
        return [
            self._make_case(16, 6, 2, 4, 1, 0.07216878364870322),
            self._make_case(1024, 258, 65, 256, 64, 0.07216878364870322),
            self._make_case(32, 10, 3, 8, 2, 0.07216878364870322),
            self._make_case(64, 18, 5, 16, 4, 0.07216878364870322),
            self._make_case(128, 34, 9, 32, 8, 0.07216878364870322),
            self._make_case(256, 66, 17, 64, 16, 0.07216878364870322),
            self._make_case(512, 130, 33, 128, 32, 0.07216878364870322),
        ]

    def generate_performance_test(self):
        return self._make_case(1024, 258, 65, 256, 64, 0.07216878364870322)
