# Adapted from FlashInfer Trace (Apache-2.0).
import ctypes

import torch
from core.challenge_base import ChallengeBase, OutTensor, RandnTensor


class Challenge(ChallengeBase):
    name = "Batched Top K Top P Sampling"
    atol = 0.0
    rtol = 0.0
    num_gpus = 1
    access_tier = "free"

    def reference_impl(self, probs, top_k, top_p, uniform_samples, samples, batch_size, vocab_size):
        assert probs.shape == (batch_size, vocab_size)
        assert probs.dtype == torch.float32
        assert top_k.shape == (batch_size,)
        assert top_k.dtype == torch.int32
        assert top_p.shape == (batch_size,)
        assert top_p.dtype == torch.float32
        assert uniform_samples.shape == (batch_size,)
        assert uniform_samples.dtype == torch.float32
        assert samples.shape == (batch_size,)
        assert samples.dtype == torch.int64

        weights, token_ids = probs.sort(dim=-1, descending=True, stable=True)
        cdf = weights.cumsum(dim=-1, dtype=torch.float64)
        nonzero = (weights > 0).sum(dim=-1, keepdim=True)
        limit = torch.where((top_k > 0) & (top_k < vocab_size), top_k, vocab_size)[:, None]
        kept = torch.minimum(nonzero, limit)
        mass = cdf.gather(1, kept - 1)
        previous = cdf - weights.double()
        threshold = top_p[:, None].double() * mass
        nucleus = (previous <= threshold).sum(dim=-1, keepdim=True)
        nucleus = torch.where(top_p[:, None] <= 0.0, 1, nucleus)
        kept = torch.minimum(kept, nucleus)
        mass = cdf.gather(1, kept - 1)
        target = uniform_samples[:, None].double() * mass
        draw = (cdf <= target).sum(dim=-1, keepdim=True)
        draw = torch.minimum(draw, kept - 1)
        samples.copy_(token_ids.gather(1, draw).squeeze(1))

    def get_solve_signature(self):
        return {
            "probs": (ctypes.POINTER(ctypes.c_float), "in"),
            "top_k": (ctypes.POINTER(ctypes.c_int32), "in"),
            "top_p": (ctypes.POINTER(ctypes.c_float), "in"),
            "uniform_samples": (ctypes.POINTER(ctypes.c_float), "in"),
            "samples": (ctypes.POINTER(ctypes.c_int64), "out"),
            "batch_size": (ctypes.c_int32, "in"),
            "vocab_size": (ctypes.c_int32, "in"),
        }

    def _make_case(self, batch_size, vocab_size, *, example=False):
        device = self.device
        probs = torch.empty((batch_size, vocab_size), device=device, dtype=torch.float32)
        if example:
            probs.zero_()
            probs[:, :3] = torch.tensor([0.5, 0.25, 0.25], device=device)
            uniform_samples = torch.full((batch_size,), 0.875, device=device)
        else:
            probs = probs.normal_(std=2.0).softmax(-1)
            uniform_samples = torch.rand((batch_size,), device=device, dtype=torch.float32)

        top_k = torch.full((batch_size,), 2, device=device, dtype=torch.int32)
        if not example:
            top_k = torch.randint(16, 257, (batch_size,), device=device, dtype=torch.int32)
            top_k[0] = vocab_size

        top_p = torch.full((batch_size,), 0.6, device=device, dtype=torch.float32)
        if not example:
            top_p.uniform_(0.5, 0.99)
        samples = OutTensor((batch_size,), dtype="int64")
        return {
            "probs": probs,
            "top_k": top_k,
            "top_p": top_p,
            "uniform_samples": uniform_samples,
            "samples": samples,
            "batch_size": batch_size,
            "vocab_size": vocab_size,
        }

    def _filtered_dist_and_cutoff(self, probs, top_k, top_p):
        vocab_size = probs.shape[-1]
        weights, token_ids = probs.sort(dim=-1, descending=True, stable=True)
        cdf = weights.cumsum(dim=-1, dtype=torch.float64)
        nonzero = (weights > 0).sum(dim=-1, keepdim=True)
        limit = torch.where((top_k > 0) & (top_k < vocab_size), top_k, vocab_size)[:, None]
        kept = torch.minimum(nonzero, limit).clamp_min(1)
        mass = cdf.gather(1, kept - 1)
        previous = cdf - weights.double()
        threshold = top_p[:, None].double() * mass
        nucleus = (previous <= threshold).sum(dim=-1, keepdim=True)
        nucleus = torch.where(top_p[:, None] <= 0.0, 1, nucleus)
        kept = torch.minimum(kept, nucleus).clamp_min(1)
        cutoff = weights.gather(1, kept - 1).squeeze(1)
        return weights, token_ids, kept, cutoff

    def verify_outputs(self, case, expected, actual):
        exp = expected.get("samples")
        act = actual.get("samples")
        if isinstance(act, (list, tuple)) and len(act) == 1:
            act = act[0]
        if not (isinstance(exp, torch.Tensor) and isinstance(act, torch.Tensor)):
            return False, ["samples: expected torch.Tensor output"]
        if exp.shape != act.shape or exp.dtype != act.dtype:
            return False, [
                f"samples: shape/dtype mismatch expected=({tuple(exp.shape)}, {exp.dtype}) "
                f"actual=({tuple(act.shape)}, {act.dtype})"
            ]
        probs = case["probs"]
        top_k = case["top_k"]
        top_p = case["top_p"]
        batch_size, vocab_size = probs.shape
        if ((act < 0) | (act >= vocab_size)).any():
            return False, [f"samples: token id out of range [0, {vocab_size})"]
        weights, token_ids, kept, cutoff = self._filtered_dist_and_cutoff(probs, top_k, top_p)
        picked_probs = probs.gather(1, act[:, None]).squeeze(1)
        invalid = (picked_probs <= 0) | (picked_probs + 1e-5 < cutoff)
        if invalid.any():
            bad = int(invalid.nonzero(as_tuple=False)[0].item())
            return False, [
                f"samples: row {bad} picked token {int(act[bad].item())} with prob "
                f"{float(picked_probs[bad].item()):.6g} < top-k/top-p cutoff {float(cutoff[bad].item()):.6g}"
            ]
        if (
            batch_size >= 64
            and torch.equal(probs, probs[:1].expand_as(probs))
            and torch.equal(top_k, top_k[:1].expand_as(top_k))
            and torch.equal(top_p, top_p[:1].expand_as(top_p))
        ):
            k0 = int(kept[0].item())
            target = torch.zeros(vocab_size, dtype=torch.float64)
            w0 = weights[0, :k0].double().cpu()
            target[token_ids[0, :k0].cpu()] = w0 / w0.sum()
            emp = torch.bincount(act.cpu(), minlength=vocab_size).double() / batch_size
            tvd = 0.5 * (emp - target).abs().sum().item()
            if tvd > 0.05:
                return False, [
                    f"samples: empirical distribution TVD {tvd:.4f} > 0.05 (batch_size={batch_size})"
                ]
        return True, []

    def _make_distribution_case(self, batch_size, vocab_size, k, p):
        device = self.device
        row = torch.full((vocab_size,), -20.0, device=device, dtype=torch.float32)
        row[:32] = torch.linspace(3.0, 0.0, steps=32, device=device, dtype=torch.float32)
        probs = row.softmax(-1).unsqueeze(0).expand(batch_size, vocab_size).contiguous()
        top_k = torch.full((batch_size,), k, device=device, dtype=torch.int32)
        top_p = torch.full((batch_size,), p, device=device, dtype=torch.float32)
        uniform_samples = (
            torch.arange(batch_size, device=device, dtype=torch.float32) + 0.5
        ) / batch_size
        return {
            "probs": probs,
            "top_k": top_k,
            "top_p": top_p,
            "uniform_samples": uniform_samples,
            "samples": OutTensor((batch_size,), dtype="int64"),
            "batch_size": batch_size,
            "vocab_size": vocab_size,
        }

    def generate_example_test(self):
        return self._make_case(1, 128256, example=True)

    def generate_functional_test(self):
        return [
            self._make_distribution_case(512, 128256, 16, 0.8),
            self._make_case(1, 128256),
            self._make_case(64, 128256),
            self._make_case(1, 151936),
            self._make_case(64, 152064),
            self._make_case(1, 163840),
            self._make_case(1, 202048),
            self._make_case(63, 202048),
            self._make_case(2, 248320),
            self._make_case(1, 262208),
            self._make_case(64, 262208),
        ]

    def generate_performance_test(self):
        return self._make_case(64, 262208)
