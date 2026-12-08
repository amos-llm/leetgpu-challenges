# Adapted from FlashInfer Trace (Apache-2.0).
import ctypes
import math

import torch
from core.challenge_base import ChallengeBase, OutTensor, RandnTensor


class Challenge(ChallengeBase):
    name = "Grouped Query Attention Ragged Prefill"
    # FlashInfer-Bench default evaluator; MoE uses its op-specific matched ratio.
    atol = 1e-2
    rtol = 1e-2
    required_matched_ratio = 1.0
    num_gpus = 1
    access_tier = "free"

    @torch.no_grad()
    def reference_impl(
        self,
        q,
        k,
        v,
        qo_indptr,
        kv_indptr,
        sm_scale,
        output,
        lse,
        total_q,
        num_qo_heads,
        head_dim,
        total_kv,
        num_kv_heads,
        len_indptr,
        max_seqlen_q,
        max_seqlen_k,
    ):
        assert q.shape == (total_q, num_qo_heads, head_dim)
        assert q.dtype == torch.bfloat16
        assert k.shape == (total_kv, num_kv_heads, head_dim)
        assert k.dtype == torch.bfloat16
        assert v.shape == (total_kv, num_kv_heads, head_dim)
        assert v.dtype == torch.bfloat16
        assert qo_indptr.shape == (len_indptr,)
        assert qo_indptr.dtype == torch.int32
        assert kv_indptr.shape == (len_indptr,)
        assert kv_indptr.dtype == torch.int32
        assert output.shape == (total_q, num_qo_heads, head_dim)
        assert output.dtype == torch.bfloat16
        assert lse.shape == (total_q, num_qo_heads)
        assert lse.dtype == torch.float32

        output.zero_()
        lse.fill_(-torch.inf)
        offsets = kv_indptr.tolist()
        queries = qo_indptr.tolist()
        for batch in range(len(offsets) - 1):
            start, end = queries[batch : batch + 2]
            kv_start, kv_end = offsets[batch : batch + 2]
            if start == end or kv_start == kv_end:
                continue
            keys = k[kv_start:kv_end].float()
            other = v[kv_start:kv_end].float()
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

    def get_solve_signature(self):
        return {
            "q": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "k": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "v": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "qo_indptr": (ctypes.POINTER(ctypes.c_int32), "in"),
            "kv_indptr": (ctypes.POINTER(ctypes.c_int32), "in"),
            "sm_scale": (ctypes.c_float, "in"),
            "output": (ctypes.POINTER(ctypes.c_uint16), "out"),
            "lse": (ctypes.POINTER(ctypes.c_float), "out"),
            "total_q": (ctypes.c_int32, "in"),
            "num_qo_heads": (ctypes.c_int32, "in"),
            "head_dim": (ctypes.c_int32, "in"),
            "total_kv": (ctypes.c_int32, "in"),
            "num_kv_heads": (ctypes.c_int32, "in"),
            "len_indptr": (ctypes.c_int32, "in"),
            "max_seqlen_q": (ctypes.c_int32, "in"),
            "max_seqlen_k": (ctypes.c_int32, "in"),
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
        total_kv,
        num_kv_heads,
        len_indptr,
        sm_scale,
        *,
        example=False
    ):
        device = self.device
        sequences = len_indptr - 1
        order = torch.arange(len_indptr, device=device, dtype=torch.int64)
        kv_offsets = order * total_kv // sequences
        kv_indptr = kv_offsets.to(torch.int32)

        qo_indptr = (kv_offsets * total_q // total_kv).to(torch.int32)
        kv_offsets_host = [i * total_kv // sequences for i in range(len_indptr)]
        qo_offsets_host = [offset * total_q // total_kv for offset in kv_offsets_host]
        max_seqlen_q = max(b - a for a, b in zip(qo_offsets_host, qo_offsets_host[1:]))
        max_seqlen_k = max(b - a for a, b in zip(kv_offsets_host, kv_offsets_host[1:]))
        q = self._input((total_q, num_qo_heads, head_dim), torch.bfloat16, example)
        k = self._input((total_kv, num_kv_heads, head_dim), torch.bfloat16, example)
        v = self._input((total_kv, num_kv_heads, head_dim), torch.bfloat16, example)
        output = OutTensor((total_q, num_qo_heads, head_dim), dtype="bfloat16")
        lse = OutTensor((total_q, num_qo_heads), dtype="float32")
        return {
            "q": q,
            "k": k,
            "v": v,
            "qo_indptr": qo_indptr,
            "kv_indptr": kv_indptr,
            "sm_scale": sm_scale,
            "output": output,
            "lse": lse,
            "total_q": total_q,
            "num_qo_heads": num_qo_heads,
            "head_dim": head_dim,
            "total_kv": total_kv,
            "num_kv_heads": num_kv_heads,
            "len_indptr": len_indptr,
            "max_seqlen_q": max_seqlen_q,
            "max_seqlen_k": max_seqlen_k,
        }

    def generate_example_test(self):
        return self._make_case(1, 8, 256, 1, 1, 2, 0.08838834764831843, example=True)

    def generate_functional_test(self):
        ragged = self._make_case(4, 16, 128, 6, 2, 4, 0.08838834764831843)
        ragged["qo_indptr"] = torch.tensor([0, 1, 3, 4], dtype=torch.int32, device=self.device)
        ragged["kv_indptr"] = torch.tensor([0, 0, 4, 6], dtype=torch.int32, device=self.device)
        ragged["max_seqlen_q"] = 2
        ragged["max_seqlen_k"] = 4
        return [
            ragged,
            self._make_case(1, 16, 128, 1, 2, 2, 0.08838834764831843),
            self._make_case(1232, 16, 128, 1232, 2, 5, 0.08838834764831843),
            self._make_case(1024, 20, 128, 1024, 4, 2, 0.088388),
            self._make_case(2259, 24, 128, 2259, 8, 4, 0.08838834764831843),
            self._make_case(5104, 32, 128, 5104, 16, 64, 0.08838834764831843),
            self._make_case(969, 32, 128, 969, 4, 16, 0.08838834764831843),
            self._make_case(35, 32, 128, 35, 8, 2, 0.08838834764831843),
            self._make_case(1, 32, 64, 1, 8, 2, 0.08838834764831843),
            self._make_case(35, 32, 64, 35, 8, 2, 0.08838834764831843),
            self._make_case(16, 5, 128, 128, 1, 2, 0.08838834764831845),
            self._make_case(2048, 5, 128, 16384, 1, 129, 0.08838834764831845),
            self._make_case(16, 6, 128, 128, 1, 2, 0.08838834764831845),
            self._make_case(1, 8, 256, 1, 1, 2, 0.08838834764831843),
        ]

    def generate_performance_test(self):
        return self._make_case(2259, 24, 128, 2259, 8, 4, 0.08838834764831843)
