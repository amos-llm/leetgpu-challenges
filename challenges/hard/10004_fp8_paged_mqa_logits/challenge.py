# Adapted from FlashInfer Trace (Apache-2.0).
import ctypes

import torch
from core.challenge_base import ChallengeBase, OutTensor


class Challenge(ChallengeBase):
    name = "DeepSeek FP8 Paged MQA Logits"
    atol = 1e-2
    rtol = 1e-2
    required_matched_ratio = 1.0
    num_gpus = 1
    access_tier = "free"

    @torch.no_grad()
    def reference_impl(
        self,
        q_index_fp8,
        k_index_cache_fp8,
        weights,
        seq_lens,
        block_table,
        logits,
        batch_size,
        num_pages,
        max_num_pages,
    ):
        num_index_heads = 64
        index_head_dim = 128
        page_size = 64
        kv_cache_num_heads = 1
        head_dim_with_scale = 132
        max_seq_len = max_num_pages * page_size
        assert q_index_fp8.shape == (batch_size, num_index_heads, index_head_dim)
        assert q_index_fp8.dtype == torch.float8_e4m3fn
        assert k_index_cache_fp8.shape == (
            num_pages,
            page_size,
            kv_cache_num_heads,
            head_dim_with_scale,
        )
        assert k_index_cache_fp8.dtype == torch.int8
        assert weights.shape == (batch_size, num_index_heads)
        assert weights.dtype == torch.float32
        assert seq_lens.shape == (batch_size,)
        assert seq_lens.dtype == torch.int32
        assert block_table.shape == (batch_size, max_num_pages)
        assert block_table.dtype == torch.int32
        assert logits.shape == (batch_size, max_seq_len)
        assert logits.dtype == torch.float32

        q = q_index_fp8.to(torch.float32)
        K_all = self._dequant_fp8_kv_cache(k_index_cache_fp8)
        logits.fill_(float("-inf"))
        for b in range(batch_size):
            seq_len = int(seq_lens[b].item())
            if seq_len == 0:
                continue
            num_pages_for_seq = (seq_len + page_size - 1) // page_size
            page_indices = block_table[b, :num_pages_for_seq].to(torch.long)
            K_paged = K_all[page_indices]
            K = K_paged.reshape(-1, index_head_dim)[:seq_len]
            q_b = q[b]
            scores = q_b @ K.T
            scores_relu = torch.relu(scores)
            w = weights[b]
            weighted_scores = scores_relu * w[:, None]
            logits[b, :seq_len] = weighted_scores.sum(dim=0)

    def _dequant_fp8_kv_cache(self, k_index_cache_fp8):
        k_index_cache_fp8 = k_index_cache_fp8.view(torch.uint8)
        num_pages, page_size, _, head_dim_sf = k_index_cache_fp8.shape
        head_dim = head_dim_sf - 4
        kv_flat = k_index_cache_fp8.view(num_pages, page_size * head_dim_sf)
        fp8_bytes = kv_flat[:, : page_size * head_dim].contiguous()
        fp8_tensor = fp8_bytes.view(num_pages, page_size, head_dim).view(torch.float8_e4m3fn)
        fp8_float = fp8_tensor.to(torch.float32)
        scale_bytes = kv_flat[:, page_size * head_dim :].contiguous()
        scale = scale_bytes.view(num_pages, page_size, 4).view(torch.float32)
        return fp8_float * scale

    def get_solve_signature(self):
        return {
            "q_index_fp8": (ctypes.POINTER(ctypes.c_uint8), "in"),
            "k_index_cache_fp8": (ctypes.POINTER(ctypes.c_int8), "in"),
            "weights": (ctypes.POINTER(ctypes.c_float), "in"),
            "seq_lens": (ctypes.POINTER(ctypes.c_int32), "in"),
            "block_table": (ctypes.POINTER(ctypes.c_int32), "in"),
            "logits": (ctypes.POINTER(ctypes.c_float), "out"),
            "batch_size": (ctypes.c_int32, "in"),
            "num_pages": (ctypes.c_int32, "in"),
            "max_num_pages": (ctypes.c_int32, "in"),
        }

    def _dense_input(self, shape, dtype, example):
        if example:
            vals = torch.linspace(-1.0, 1.0, steps=shape[-1], dtype=dtype, device=self.device)
            return vals.view(1, 1, -1).expand(shape).clone()
        return torch.randn(shape, dtype=dtype, device=self.device)

    def _make_case(self, batch_size, num_pages, max_num_pages, *, example=False):
        device = self.device
        num_index_heads = 64
        index_head_dim = 128
        page_size = 64
        head_dim_with_scale = 132
        max_seq_len = max_num_pages * page_size
        keys = torch.empty(
            (num_pages, page_size * head_dim_with_scale), device=device, dtype=torch.uint8
        )
        for start in range(0, num_pages, 256):
            page = keys[start : start + 256]
            shape = (page.shape[0], page_size, index_head_dim)
            values = torch.randn(shape, device=device, dtype=torch.float32)
            scales = values.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448.0
            quantized = (values / scales).to(torch.float8_e4m3fn)
            page[:, : page_size * index_head_dim] = quantized.view(torch.uint8).flatten(1)
            page[:, page_size * index_head_dim :] = scales.view(torch.uint8).flatten(1)
        k_index_cache_fp8 = keys.view(num_pages, page_size, 1, head_dim_with_scale).view(torch.int8)
        table_offsets = torch.arange(max_num_pages, device=device, dtype=torch.int64)
        table_starts = torch.arange(batch_size, device=device, dtype=torch.int64)[:, None]
        block_table = ((table_starts * max_num_pages + table_offsets) % num_pages).int()
        seq_lens = (max_num_pages * page_size - table_starts[:, 0] % page_size).int()
        q_index_fp8 = (
            self._dense_input((batch_size, num_index_heads, index_head_dim), torch.float32, example)
            .clamp_(-2, 2)
            .to(torch.float8_e4m3fn)
        )
        weights = (
            torch.rand((batch_size, num_index_heads), device=device, dtype=torch.float32) + 0.125
        )
        logits = OutTensor((batch_size, max_seq_len), dtype="float32")
        return {
            "q_index_fp8": q_index_fp8,
            "k_index_cache_fp8": k_index_cache_fp8,
            "weights": weights,
            "seq_lens": seq_lens,
            "block_table": block_table,
            "logits": logits,
            "batch_size": batch_size,
            "num_pages": num_pages,
            "max_num_pages": max_num_pages,
        }

    def generate_example_test(self):
        return self._make_case(1, 11923, 1, example=True)

    def generate_functional_test(self):
        return [
            self._make_case(1, 11923, 1),
            self._make_case(31, 11923, 43),
            self._make_case(4, 11923, 31),
            self._make_case(8, 11923, 17),
            self._make_case(14, 11923, 84),
            self._make_case(15, 11923, 90),
            self._make_case(29, 11923, 89),
        ]

    def generate_performance_test(self):
        return self._make_case(31, 11923, 43)
