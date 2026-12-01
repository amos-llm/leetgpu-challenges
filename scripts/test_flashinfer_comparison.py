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


if __name__ == "__main__":
    unittest.main()
