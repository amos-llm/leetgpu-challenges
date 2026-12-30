import unittest

import run_local


@unittest.skipUnless(run_local._HAS_TORCH, "PyTorch is required")
class FlashInferComparisonTest(unittest.TestCase):
    def test_error_rule_and_ratio(self):
        torch = run_local.torch
        ref = torch.ones(100)
        out = ref.clone()
        # Both errors exceed 0.01; the combined allclose tolerance would accept it.
        out[:5] = 1.015
        self.assertFalse(run_local.outputs_match_with_ratio(ref, out, 0.01, 0.01, 1.0))
        self.assertTrue(run_local.outputs_match_with_ratio(ref, out, 0.01, 0.01, 0.95))
        out[5] = 1.015
        self.assertFalse(run_local.outputs_match_with_ratio(ref, out, 0.01, 0.01, 0.95))

    def test_zero_nonfinite_shape_and_dtype(self):
        torch = run_local.torch
        compare = run_local.outputs_match_with_ratio
        self.assertTrue(compare(torch.tensor([0.0]), torch.tensor([0.009]), 0.01, 0.01, 1.0))
        self.assertFalse(
            compare(torch.tensor([0.0]), torch.tensor([float("nan")]), 0.01, 0.01, 0.95)
        )
        neg_inf = torch.tensor([float("-inf")])
        self.assertTrue(compare(neg_inf, neg_inf.clone(), 0.01, 0.01, 1.0))
        self.assertFalse(compare(neg_inf, torch.tensor([float("inf")]), 0.01, 0.01, 0.95))
        self.assertFalse(compare(neg_inf, torch.tensor([0.0]), 0.01, 0.01, 0.95))
        nan = torch.tensor([float("nan")])
        self.assertFalse(compare(nan, nan.clone(), 0.01, 0.01, 0.95))
        self.assertFalse(compare(torch.ones(2), torch.ones(1), 0.01, 0.01, 1.0))
        self.assertFalse(
            compare(torch.ones(1), torch.ones(1, dtype=torch.float16), 0.01, 0.01, 1.0)
        )
        self.assertTrue(compare(torch.empty(0), torch.empty(0), 0.01, 0.01, 1.0))

    def test_dsa_topk_indexer_recall_verifier(self):
        import importlib.util
        import sys
        from pathlib import Path

        torch = run_local.torch
        repo = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo / "challenges"))
        spec = importlib.util.spec_from_file_location(
            "dsa_paged_topk_mod", repo / "challenges/hard/10024_dsa_paged_topk/challenge.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ch = mod.Challenge(device="cpu")

        case = {
            "batch_size": 1,
            "num_pages": 40,
            "seq_lens": torch.tensor([2500], dtype=torch.int32),
        }
        expected = {"topk_indices": torch.arange(2048, dtype=torch.int32).unsqueeze(0)}
        # Reversed order should pass with 100% recall
        shuffled = {"topk_indices": torch.arange(2047, -1, -1, dtype=torch.int32).unsqueeze(0)}
        ok, _ = ch.verify_outputs(case, expected, shuffled)
        self.assertTrue(ok)
        # 1% mismatch (20 tokens swapped -> 2028/2048 = 99.02%) should pass
        almost = expected["topk_indices"].clone()
        almost[0, :20] = torch.arange(2100, 2120, dtype=torch.int32)
        ok, _ = ch.verify_outputs(case, expected, {"topk_indices": almost})
        self.assertTrue(ok)
        # Duplicate indices should fail
        dup = expected["topk_indices"].clone()
        dup[0, 1] = dup[0, 0]
        ok, _ = ch.verify_outputs(case, expected, {"topk_indices": dup})
        self.assertFalse(ok)
        # Low recall should fail
        low = expected["topk_indices"].clone()
        low[0, :100] = torch.arange(2100, 2200, dtype=torch.int32)
        ok, _ = ch.verify_outputs(case, expected, {"topk_indices": low})
        self.assertFalse(ok)

    def test_sampling_distribution_verifier(self):
        import importlib.util
        import sys
        from pathlib import Path

        torch = run_local.torch
        repo = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo / "challenges"))
        spec = importlib.util.spec_from_file_location(
            "topk_sampling_mod", repo / "challenges/medium/10019_top_k_sampling/challenge.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ch = mod.Challenge(device="cpu")

        case = run_local.materialize(ch._make_distribution_case(512, 128, 8), "cpu")
        ref_case = run_local.clone_case(case)
        ch.reference_impl(**ref_case)
        expected = {"samples": ref_case["samples"]}

        # Reference (descending sorted FP64) passes
        ok, _ = ch.verify_outputs(case, expected, expected)
        self.assertTrue(ok)

        # Unsorted token-ID-order FP32 inverse-CDF also passes!
        probs = case["probs"]
        cutoff = probs.topk(8, dim=-1).values[:, -1:]
        filtered = torch.where(probs >= cutoff, probs, torch.zeros_like(probs))
        cdf = filtered.cumsum(dim=-1)
        target = case["uniform_samples"][:, None] * cdf[:, -1:]
        unsorted_samples = (cdf <= target).sum(dim=-1).clamp_max(127)
        ok, _ = ch.verify_outputs(case, expected, {"samples": unsorted_samples})
        self.assertTrue(ok)

        # Always picking argmax (ignoring uniform_samples) fails TVD check
        cheat = torch.zeros(512, dtype=torch.int64)
        ok, _ = ch.verify_outputs(case, expected, {"samples": cheat})
        self.assertFalse(ok)

        # Picking an out-of-top-k token fails support check
        bad = expected["samples"].clone()
        bad[0] = 20
        ok, _ = ch.verify_outputs(case, expected, {"samples": bad})
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
