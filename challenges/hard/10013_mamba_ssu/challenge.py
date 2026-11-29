# Adapted from FlashInfer Trace (Apache-2.0).
import ctypes

import torch
import torch.nn.functional as F
from core.challenge_base import ChallengeBase, OutTensor, RandnTensor


class Challenge(ChallengeBase):
    name = "Mamba Selective State Update"
    atol = 2e-04
    rtol = 8e-03
    num_gpus = 1
    access_tier = "free"

    def reference_impl(
        self,
        state,
        x,
        dt,
        A,
        B,
        C,
        D,
        dt_bias,
        state_batch_indices,
        output,
        new_state,
        state_cache_size,
        nheads,
        batch_size,
        ngroups,
    ):
        head_dim = 64
        dstate = 128
        assert state.shape == (state_cache_size, nheads, head_dim, dstate)
        assert state.dtype == torch.bfloat16
        assert x.shape == (batch_size, nheads, head_dim)
        assert x.dtype == torch.bfloat16
        assert dt.shape == (batch_size, nheads, head_dim)
        assert dt.dtype == torch.bfloat16
        assert A.shape == (nheads, head_dim, dstate)
        assert A.dtype == torch.float32
        assert B.shape == (batch_size, ngroups, dstate)
        assert B.dtype == torch.bfloat16
        assert C.shape == (batch_size, ngroups, dstate)
        assert C.dtype == torch.bfloat16
        assert D.shape == (nheads, head_dim)
        assert D.dtype == torch.bfloat16
        assert dt_bias.shape == (nheads, head_dim)
        assert dt_bias.dtype == torch.bfloat16
        assert state_batch_indices.shape == (batch_size,)
        assert state_batch_indices.dtype == torch.int32
        assert output.shape == (batch_size, nheads, head_dim)
        assert output.dtype == torch.bfloat16
        assert new_state.shape == (state_cache_size, nheads, head_dim, dstate)
        assert new_state.dtype == torch.bfloat16
        result = self._trace_reference(
            state=state,
            x=x,
            dt=dt,
            A=A,
            B=B,
            C=C,
            D=D,
            dt_bias=dt_bias,
            state_batch_indices=state_batch_indices,
        )
        output.copy_(result[0])
        new_state.copy_(result[1])

    @torch.no_grad()
    def _trace_reference(self, state, x, dt, A, B, C, D, dt_bias, state_batch_indices):
        batch, nheads, head_dim = x.shape
        ngroups, _ = (B.shape[1], B.shape[2])
        ratio = nheads // ngroups
        dt_f = F.softplus(dt.float() + dt_bias.float())
        dA = torch.exp(A.float().unsqueeze(0) * dt_f.unsqueeze(-1))
        B_exp = B.float().repeat_interleave(ratio, dim=1)
        C_exp = C.float().repeat_interleave(ratio, dim=1)
        dt_x = dt_f * x.float()
        dB_x = dt_x.unsqueeze(-1) * B_exp.unsqueeze(-2)
        new_state = state.clone()
        output = torch.zeros(batch, nheads, head_dim, dtype=torch.float32, device=x.device)
        for b in range(batch):
            slot = int(state_batch_indices[b])
            if slot < 0:
                continue
            s = new_state[slot].float()
            s = s * dA[b] + dB_x[b]
            new_state[slot] = s.to(state.dtype)
            y = (s * C_exp[b].unsqueeze(-2)).sum(-1)
            y = y + x[b].float() * D.float()
            output[b] = y
        return (output.to(x.dtype), new_state)

    def get_solve_signature(self):
        return {
            "state": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "x": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "dt": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "A": (ctypes.POINTER(ctypes.c_float), "in"),
            "B": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "C": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "D": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "dt_bias": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "state_batch_indices": (ctypes.POINTER(ctypes.c_int32), "in"),
            "output": (ctypes.POINTER(ctypes.c_uint16), "out"),
            "new_state": (ctypes.POINTER(ctypes.c_uint16), "out"),
            "state_cache_size": (ctypes.c_int32, "in"),
            "nheads": (ctypes.c_int32, "in"),
            "batch_size": (ctypes.c_int32, "in"),
            "ngroups": (ctypes.c_int32, "in"),
        }

    def _input(self, shape, dtype, example):
        if example:
            return torch.zeros(shape, dtype=dtype, device=self.device)
        return RandnTensor(shape, dtype=str(dtype).removeprefix("torch."))

    def _make_case(self, state_cache_size, nheads, batch_size, ngroups, *, example=False):
        device = self.device
        head_dim = 64
        dstate = 128
        state_batch_indices = torch.arange(batch_size, device=device, dtype=torch.int32)
        state_batch_indices = (state_batch_indices * 2) % state_cache_size
        state = self._input((state_cache_size, nheads, head_dim, dstate), torch.bfloat16, example)
        x = self._input((batch_size, nheads, head_dim), torch.bfloat16, example)
        dt = self._input((batch_size, nheads, head_dim), torch.bfloat16, example)
        A = -torch.rand((nheads, head_dim, dstate), device=device, dtype=torch.float32)
        B = self._input((batch_size, ngroups, dstate), torch.bfloat16, example)
        C = self._input((batch_size, ngroups, dstate), torch.bfloat16, example)
        D = self._input((nheads, head_dim), torch.bfloat16, example)
        dt_bias = self._input((nheads, head_dim), torch.bfloat16, example)
        output = OutTensor((batch_size, nheads, head_dim), dtype="bfloat16")
        new_state = OutTensor((state_cache_size, nheads, head_dim, dstate), dtype="bfloat16")
        return {
            "state": state,
            "x": x,
            "dt": dt,
            "A": A,
            "B": B,
            "C": C,
            "D": D,
            "dt_bias": dt_bias,
            "state_batch_indices": state_batch_indices,
            "output": output,
            "new_state": new_state,
            "state_cache_size": state_cache_size,
            "nheads": nheads,
            "batch_size": batch_size,
            "ngroups": ngroups,
        }

    def generate_example_test(self):
        return self._make_case(2, 64, 1, 4, example=True)

    def generate_functional_test(self):
        return [
            self._make_case(2, 128, 1, 8),
            self._make_case(64, 128, 32, 8),
            self._make_case(4, 128, 2, 8),
            self._make_case(8, 128, 4, 8),
            self._make_case(16, 128, 8, 8),
            self._make_case(32, 128, 16, 8),
            self._make_case(2, 64, 1, 4),
            self._make_case(64, 64, 32, 4),
            self._make_case(4, 64, 2, 4),
            self._make_case(8, 64, 4, 4),
            self._make_case(16, 64, 8, 4),
            self._make_case(32, 64, 16, 4),
        ]

    def generate_performance_test(self):
        return self._make_case(64, 128, 32, 8)
