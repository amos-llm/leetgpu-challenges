# Adapted from FlashInfer Trace (Apache-2.0).
import ctypes

import torch
from core.challenge_base import ChallengeBase, OutTensor


class Challenge(ChallengeBase):
    name = "DeepSeek Sparse Attention Paged Top-K"
    atol = 0.0
    rtol = 0.0
    num_gpus = 1
    access_tier = "free"

    @torch.no_grad()
    def reference_impl(
        self,
        logits,
        seq_lens,
        block_table,
        topk_indices,
        batch_size,
        num_pages,
        max_num_pages,
    ):
        page_size = 64
        topk = 2048
        max_seq_len = max_num_pages * page_size
        assert logits.shape == (batch_size, max_seq_len)
        assert logits.dtype == torch.float32
        assert seq_lens.shape == (batch_size,)
        assert seq_lens.dtype == torch.int32
        assert block_table.shape == (batch_size, max_num_pages)
        assert block_table.dtype == torch.int32
        assert topk_indices.shape == (batch_size, topk)
        assert topk_indices.dtype == torch.int32

        topk_indices.fill_(-1)
        for b in range(batch_size):
            seq_len = int(seq_lens[b].item())
            if seq_len == 0:
                continue
            num_pages_for_seq = (seq_len + page_size - 1) // page_size
            page_indices = block_table[b, :num_pages_for_seq].to(torch.long)
            scores = logits[b, :seq_len]
            actual_topk = min(topk, seq_len)
            topk_idx = scores.argsort(descending=True, stable=True)[:actual_topk]
            page_idx_per_token = topk_idx // page_size
            offset_per_token = topk_idx % page_size
            global_page_idx = page_indices[page_idx_per_token]
            topk_tokens = global_page_idx * page_size + offset_per_token
            topk_indices[b, :actual_topk] = topk_tokens.to(torch.int32)

    def get_solve_signature(self):
        return {
            "logits": (ctypes.POINTER(ctypes.c_float), "in"),
            "seq_lens": (ctypes.POINTER(ctypes.c_int32), "in"),
            "block_table": (ctypes.POINTER(ctypes.c_int32), "in"),
            "topk_indices": (ctypes.POINTER(ctypes.c_int32), "out"),
            "batch_size": (ctypes.c_int32, "in"),
            "num_pages": (ctypes.c_int32, "in"),
            "max_num_pages": (ctypes.c_int32, "in"),
        }

    def verify_outputs(self, case, expected, actual):
        exp = expected.get("topk_indices")
        act = actual.get("topk_indices")
        if isinstance(act, (list, tuple)) and len(act) == 1:
            act = act[0]
        if not (isinstance(exp, torch.Tensor) and isinstance(act, torch.Tensor)):
            return False, ["topk_indices: expected torch.Tensor output"]
        if exp.shape != act.shape or exp.dtype != act.dtype:
            return False, [
                f"topk_indices: shape/dtype mismatch expected=({tuple(exp.shape)}, {exp.dtype}) "
                f"actual=({tuple(act.shape)}, {act.dtype})"
            ]
        batch_size = int(case["batch_size"])
        max_slot = int(case["num_pages"]) * 64
        seq_lens = case["seq_lens"].tolist()
        exp_cpu = exp.cpu().tolist()
        act_cpu = act.cpu().tolist()
        total_match = 0
        total_count = 0
        for b in range(batch_size):
            actual_topk = min(2048, int(seq_lens[b]))
            ref_set = set(exp_cpu[b][:actual_topk]) - {-1}
            act_valid = [x for x in act_cpu[b] if x != -1]
            if len(act_valid) != len(ref_set):
                return False, [
                    f"topk_indices: batch {b} expected {len(ref_set)} valid indices and "
                    f"{2048 - len(ref_set)} padding (-1), got {len(act_valid)} valid indices"
                ]
            act_set = set(act_valid)
            if len(act_set) != len(act_valid):
                return False, [f"topk_indices: batch {b} contains duplicate token indices"]
            if any(x < 0 or x >= max_slot for x in act_set):
                return False, [
                    f"topk_indices: batch {b} contains out-of-range token index "
                    f"(valid [0, {max_slot}))"
                ]
            total_match += len(ref_set & act_set)
            total_count += len(ref_set)
        recall = total_match / total_count if total_count > 0 else 1.0
        if recall < 0.99:
            return False, [
                f"topk_indices: set recall {recall:.4f} ({total_match}/{total_count}) < 0.99"
            ]
        return True, []

    def _make_case(
        self,
        batch_size,
        num_pages,
        max_num_pages,
        *,
        example=False,
        clustered=False,
        zero_first_seq=False,
    ):
        device = self.device
        page_size = 64
        topk = 2048
        max_seq_len = max_num_pages * page_size
        table_offsets = torch.arange(max_num_pages, device=device, dtype=torch.int64)
        table_starts = torch.arange(batch_size, device=device, dtype=torch.int64)[:, None]
        block_table = ((table_starts * max_num_pages + table_offsets) % num_pages).int()
        seq_lens = (max_num_pages * page_size - table_starts[:, 0] % page_size).int()
        if zero_first_seq and batch_size > 0:
            seq_lens[0] = 0

        if example:
            logits = (
                torch.linspace(0.0, 10.0, steps=max_seq_len, dtype=torch.float32, device=device)
                .unsqueeze(0)
                .expand(batch_size, -1)
                .clone()
            )
        elif clustered:
            # Distinct FP32 values clustered into one coarse FP16 bin to stress radix refinement.
            logits = (
                1.0
                + torch.randn((batch_size, max_seq_len), dtype=torch.float32, device=device) * 1e-4
            )
        else:
            logits = (
                torch.randn((batch_size, max_seq_len), dtype=torch.float32, device=device) * 5.0
                + 10.0
            )

        positions = torch.arange(max_seq_len, device=device, dtype=torch.int32)[None, :]
        logits = torch.where(
            positions < seq_lens[:, None], logits, torch.full_like(logits, float("-inf"))
        )
        topk_indices = OutTensor((batch_size, topk), dtype="int32")
        return {
            "logits": logits,
            "seq_lens": seq_lens,
            "block_table": block_table,
            "topk_indices": topk_indices,
            "batch_size": batch_size,
            "num_pages": num_pages,
            "max_num_pages": max_num_pages,
        }

    def generate_example_test(self):
        return self._make_case(1, 11923, 1, example=True)

    def generate_functional_test(self):
        return [
            self._make_case(1, 11923, 1),
            self._make_case(2, 11923, 32, zero_first_seq=True),
            self._make_case(31, 11923, 43),
            self._make_case(4, 11923, 31),
            self._make_case(8, 11923, 17),
            self._make_case(14, 11923, 84),
            self._make_case(15, 11923, 90),
            self._make_case(29, 11923, 89),
            self._make_case(8, 11923, 45, clustered=True),
        ]

    def generate_performance_test(self):
        return self._make_case(31, 11923, 43)
