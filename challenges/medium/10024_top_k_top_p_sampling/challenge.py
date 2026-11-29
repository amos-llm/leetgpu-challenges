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
        result = self._trace_reference(
            probs=probs, top_k=top_k, top_p=top_p, uniform_samples=uniform_samples
        )
        samples.copy_(result)

    def _trace_reference(self, probs, top_k, top_p, uniform_samples):
        weights, token_ids = probs.sort(dim=-1, descending=True, stable=True)
        cdf = weights.cumsum(dim=-1, dtype=torch.float64)
        vocab_size = probs.shape[-1]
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
        return token_ids.gather(1, draw).squeeze(1)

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

    def generate_example_test(self):
        return self._make_case(1, 128256, example=True)

    def generate_functional_test(self):
        return [
            self._make_case(1, 128256),
            self._make_case(64, 128256),
            self._make_case(1, 129280),
            self._make_case(64, 129280),
            self._make_case(1, 151936),
            self._make_case(64, 151936),
            self._make_case(1, 152064),
            self._make_case(64, 152064),
            self._make_case(1, 163840),
            self._make_case(64, 163840),
            self._make_case(1, 200064),
            self._make_case(64, 200064),
            self._make_case(1, 202048),
            self._make_case(63, 202048),
            self._make_case(2, 248320),
            self._make_case(41, 248320),
            self._make_case(1, 262208),
            self._make_case(64, 262208),
        ]

    def generate_performance_test(self):
        return self._make_case(64, 262208)
