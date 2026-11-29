# Adapted from FlashInfer Trace (Apache-2.0).
import ctypes
import math

import torch
from core.challenge_base import ChallengeBase, OutTensor, RandnTensor


class Challenge(ChallengeBase):
    name = "Latent Attention Paged Decode"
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
        kv_indptr,
        kv_indices,
        sm_scale,
        output,
        lse,
        batch_size,
        num_qo_heads,
        num_pages,
        len_indptr,
        num_kv_indices,
    ):
        head_dim_ckv = 512
        head_dim_kpe = 64
        page_size = 1
        assert q_nope.shape == (batch_size, num_qo_heads, head_dim_ckv)
        assert q_nope.dtype == torch.bfloat16
        assert q_pe.shape == (batch_size, num_qo_heads, head_dim_kpe)
        assert q_pe.dtype == torch.bfloat16
        assert ckv_cache.shape == (num_pages, page_size, head_dim_ckv)
        assert ckv_cache.dtype == torch.bfloat16
        assert kpe_cache.shape == (num_pages, page_size, head_dim_kpe)
        assert kpe_cache.dtype == torch.bfloat16
        assert kv_indptr.shape == (len_indptr,)
        assert kv_indptr.dtype == torch.int32
        assert kv_indices.shape == (num_kv_indices,)
        assert kv_indices.dtype == torch.int32
        assert output.shape == (batch_size, num_qo_heads, head_dim_ckv)
        assert output.dtype == torch.bfloat16
        assert lse.shape == (batch_size, num_qo_heads)
        assert lse.dtype == torch.float32
        result = self._trace_reference(
            q_nope=q_nope,
            q_pe=q_pe,
            ckv_cache=ckv_cache,
            kpe_cache=kpe_cache,
            kv_indptr=kv_indptr,
            kv_indices=kv_indices,
            sm_scale=sm_scale,
        )
        output.copy_(result[0])
        lse.copy_(result[1])

    @torch.no_grad()
    def _trace_reference(self, q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale):
        output = q_nope.new_zeros((*q_nope.shape[:2], q_nope.shape[-1]))
        lse = torch.full(q_nope.shape[:2], -torch.inf, device=q_nope.device, dtype=torch.float32)
        offsets = kv_indptr.tolist()
        queries = range(q_nope.shape[0] + 1)
        for batch in range(len(offsets) - 1):
            start, end = queries[batch : batch + 2]
            kv_start, kv_end = offsets[batch : batch + 2]
            if start == end or kv_start == kv_end:
                continue
            pages = kv_indices[kv_start:kv_end].long()
            keys = ckv_cache[pages].flatten(0, 1).float()
            other = kpe_cache[pages].flatten(0, 1).float()
            for chunk_start in range(start, end, 256):
                chunk_end = min(chunk_start + 256, end)
                content = q_nope[chunk_start:chunk_end].float().transpose(0, 1)
                position = q_pe[chunk_start:chunk_end].float().transpose(0, 1)
                scores = (content @ keys.T + position @ other.T) * sm_scale
                lse[chunk_start:chunk_end] = (scores.logsumexp(-1) / math.log(2.0)).transpose(0, 1)
                weights = scores.softmax(-1)
                output[chunk_start:chunk_end] = (weights @ keys).transpose(0, 1)
        return output, lse

    def get_solve_signature(self):
        return {
            "q_nope": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "q_pe": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "ckv_cache": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "kpe_cache": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "kv_indptr": (ctypes.POINTER(ctypes.c_int32), "in"),
            "kv_indices": (ctypes.POINTER(ctypes.c_int32), "in"),
            "sm_scale": (ctypes.c_float, "in"),
            "output": (ctypes.POINTER(ctypes.c_uint16), "out"),
            "lse": (ctypes.POINTER(ctypes.c_float), "out"),
            "batch_size": (ctypes.c_int32, "in"),
            "num_qo_heads": (ctypes.c_int32, "in"),
            "num_pages": (ctypes.c_int32, "in"),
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
        num_pages,
        len_indptr,
        num_kv_indices,
        sm_scale,
        *,
        example=False
    ):
        device = self.device
        head_dim_ckv = 512
        head_dim_kpe = 64
        page_size = 1
        sequences = len_indptr - 1
        order = torch.arange(len_indptr, device=device, dtype=torch.int64)
        kv_offsets = order * num_kv_indices // sequences
        kv_indptr = kv_offsets.to(torch.int32)

        page_ids = torch.arange(num_kv_indices, device=device, dtype=torch.int32)
        page_start = 0 if example else torch.randint(num_pages, (), device=device)
        stride = 1 if example else num_pages - 1
        kv_indices = ((page_ids.to(torch.int64) * stride + page_start) % num_pages).int()
        q_nope = self._input((batch_size, num_qo_heads, head_dim_ckv), torch.bfloat16, example)
        q_pe = self._input((batch_size, num_qo_heads, head_dim_kpe), torch.bfloat16, example)
        ckv_cache = self._input((num_pages, page_size, head_dim_ckv), torch.bfloat16, example)
        kpe_cache = self._input((num_pages, page_size, head_dim_kpe), torch.bfloat16, example)
        output = OutTensor((batch_size, num_qo_heads, head_dim_ckv), dtype="bfloat16")
        lse = OutTensor((batch_size, num_qo_heads), dtype="float32")
        return {
            "q_nope": q_nope,
            "q_pe": q_pe,
            "ckv_cache": ckv_cache,
            "kpe_cache": kpe_cache,
            "kv_indptr": kv_indptr,
            "kv_indices": kv_indices,
            "sm_scale": sm_scale,
            "output": output,
            "lse": lse,
            "batch_size": batch_size,
            "num_qo_heads": num_qo_heads,
            "num_pages": num_pages,
            "len_indptr": len_indptr,
            "num_kv_indices": num_kv_indices,
        }

    def generate_example_test(self):
        return self._make_case(1, 8, 258, 2, 256, 0.07216878364870322, example=True)

    def generate_functional_test(self):
        return [
            self._make_case(1, 16, 989669, 2, 8, 0.1352337747812271),
            self._make_case(64, 16, 989669, 65, 75145, 0.1352337747812271),
            self._make_case(1, 8, 258, 2, 256, 0.07216878364870322),
            self._make_case(128, 8, 32770, 129, 32768, 0.07216878364870322),
            self._make_case(2, 8, 514, 3, 512, 0.07216878364870322),
            self._make_case(4, 8, 1026, 5, 1024, 0.07216878364870322),
            self._make_case(16, 8, 4098, 17, 4096, 0.07216878364870322),
            self._make_case(32, 8, 8194, 33, 8192, 0.07216878364870322),
            self._make_case(64, 8, 16386, 65, 16384, 0.07216878364870322),
        ]

    def generate_performance_test(self):
        return self._make_case(128, 8, 32770, 129, 32768, 0.07216878364870322)
