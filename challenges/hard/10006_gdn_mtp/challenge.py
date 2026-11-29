# Adapted from FlashInfer Trace (Apache-2.0).
import ctypes
import math

import torch
import torch.nn.functional as F
from core.challenge_base import ChallengeBase, OutTensor, RandnTensor


class Challenge(ChallengeBase):
    name = "Gated DeltaNet Speculative Verification"
    atol = 2e-04
    rtol = 8e-03
    num_gpus = 1
    access_tier = "free"

    def reference_impl(
        self,
        q,
        k,
        v,
        initial_state,
        initial_state_indices,
        A_log,
        a,
        dt_bias,
        b,
        scale,
        output,
        final_state,
        batch_size,
        seq_len,
        num_q_heads,
        num_k_heads,
        num_v_heads,
        pool_size,
    ):
        head_size = 128
        assert q.shape == (batch_size, seq_len, num_q_heads, head_size)
        assert q.dtype == torch.bfloat16
        assert k.shape == (batch_size, seq_len, num_k_heads, head_size)
        assert k.dtype == torch.bfloat16
        assert v.shape == (batch_size, seq_len, num_v_heads, head_size)
        assert v.dtype == torch.bfloat16
        assert initial_state.shape == (pool_size, num_v_heads, head_size, head_size)
        assert initial_state.dtype == torch.float32
        assert initial_state_indices.shape == (batch_size,)
        assert initial_state_indices.dtype == torch.int32
        assert A_log.shape == (num_v_heads,)
        assert A_log.dtype == torch.float32
        assert a.shape == (batch_size, seq_len, num_v_heads)
        assert a.dtype == torch.bfloat16
        assert dt_bias.shape == (num_v_heads,)
        assert dt_bias.dtype == torch.float32
        assert b.shape == (batch_size, seq_len, num_v_heads)
        assert b.dtype == torch.bfloat16
        assert output.shape == (batch_size, seq_len, num_v_heads, head_size)
        assert output.dtype == torch.bfloat16
        assert final_state.shape == (pool_size, num_v_heads, head_size, head_size)
        assert final_state.dtype == torch.float32
        result = self._trace_reference(
            q=q,
            k=k,
            v=v,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            b=b,
            scale=scale,
        )
        output.copy_(result[0])
        final_state.copy_(result[1])

    def _matmul(self, a: torch.Tensor, b: torch.Tensor):
        return a.float() @ b.float()

    @torch.no_grad()
    def _trace_reference(
        self,
        q,
        k,
        v,
        initial_state,
        initial_state_indices,
        A_log,
        a,
        dt_bias,
        b,
        scale,
        intermediate_states_buffer=None,
    ):
        B, T, num_q_heads, head_size = q.shape
        _, _, num_k_heads, _ = k.shape
        _, _, num_v_heads, _ = v.shape
        _ = initial_state.shape[0]
        device = q.device
        if scale is None or scale == 0.0:
            scale = 1.0 / math.sqrt(head_size)
        x = a.float() + dt_bias.float()
        g = torch.exp(-torch.exp(A_log.float()) * F.softplus(x))
        beta = torch.sigmoid(b.float())
        q_exp = q.repeat_interleave(num_v_heads // num_q_heads, dim=2)
        k_exp = k.repeat_interleave(num_v_heads // num_k_heads, dim=2)
        output = torch.zeros((B, T, num_v_heads, head_size), dtype=torch.bfloat16, device=device)
        cache_intermediate = intermediate_states_buffer is not None
        for b_idx in range(B):
            state_idx = int(initial_state_indices[b_idx].item())
            state_HVK = initial_state[state_idx].clone().float().transpose(-1, -2)
            for t in range(T):
                q_HK = q_exp[b_idx, t].float()
                k_HK = k_exp[b_idx, t].float()
                v_HV = v[b_idx, t].float()
                g_H = g[b_idx, t]
                beta_H = beta[b_idx, t]
                for h_idx in range(num_v_heads):
                    q_h = q_HK[h_idx]
                    k_h = k_HK[h_idx]
                    v_h = v_HV[h_idx]
                    h_state = state_HVK[h_idx]
                    g_val = g_H[h_idx]
                    beta_val = beta_H[h_idx]
                    old_state = g_val * h_state
                    old_v = k_h @ old_state
                    new_v = beta_val * v_h + (1 - beta_val) * old_v
                    state_remove = k_h.unsqueeze(1) @ old_v.unsqueeze(0)
                    state_update = k_h.unsqueeze(1) @ new_v.unsqueeze(0)
                    h_state = old_state - state_remove + state_update
                    output[b_idx, t, h_idx] = (scale * (q_h @ h_state)).to(torch.bfloat16)
                    state_HVK[h_idx] = h_state
                if cache_intermediate:
                    intermediate_states_buffer[state_idx, t] = state_HVK.transpose(-1, -2)
        final_state = initial_state.clone()
        return (output, final_state)

    def get_solve_signature(self):
        return {
            "q": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "k": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "v": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "initial_state": (ctypes.POINTER(ctypes.c_float), "in"),
            "initial_state_indices": (ctypes.POINTER(ctypes.c_int32), "in"),
            "A_log": (ctypes.POINTER(ctypes.c_float), "in"),
            "a": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "dt_bias": (ctypes.POINTER(ctypes.c_float), "in"),
            "b": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "scale": (ctypes.c_float, "in"),
            "output": (ctypes.POINTER(ctypes.c_uint16), "out"),
            "final_state": (ctypes.POINTER(ctypes.c_float), "out"),
            "batch_size": (ctypes.c_int32, "in"),
            "seq_len": (ctypes.c_int32, "in"),
            "num_q_heads": (ctypes.c_int32, "in"),
            "num_k_heads": (ctypes.c_int32, "in"),
            "num_v_heads": (ctypes.c_int32, "in"),
            "pool_size": (ctypes.c_int32, "in"),
        }

    def _input(self, shape, dtype, example):
        if example:
            return torch.zeros(shape, dtype=dtype, device=self.device)
        return RandnTensor(shape, dtype=str(dtype).removeprefix("torch."))

    def _dense_input(self, shape, dtype, example):
        if example:
            return torch.zeros(shape, dtype=dtype, device=self.device)
        return torch.randn(shape, dtype=dtype, device=self.device)

    def _make_case(
        self,
        batch_size,
        seq_len,
        num_q_heads,
        num_k_heads,
        num_v_heads,
        pool_size,
        scale,
        *,
        example=False
    ):
        device = self.device
        head_size = 128
        initial_state_indices = torch.arange(batch_size, device=device, dtype=torch.int32)
        initial_state_indices = (initial_state_indices + 1) % pool_size
        q = (
            self._dense_input(
                (batch_size, seq_len, num_q_heads, head_size), torch.float32, example
            ).mul_(head_size**-0.5)
        ).to(torch.bfloat16)
        k = (
            self._dense_input(
                (batch_size, seq_len, num_k_heads, head_size), torch.float32, example
            ).mul_(head_size**-0.5)
        ).to(torch.bfloat16)
        v = self._input((batch_size, seq_len, num_v_heads, head_size), torch.bfloat16, example)
        initial_state = self._input(
            (pool_size, num_v_heads, head_size, head_size), torch.float32, example
        )
        A_log = self._input((num_v_heads,), torch.float32, example)
        a = self._input((batch_size, seq_len, num_v_heads), torch.bfloat16, example)
        dt_bias = self._input((num_v_heads,), torch.float32, example)
        b = self._input((batch_size, seq_len, num_v_heads), torch.bfloat16, example)
        output = OutTensor((batch_size, seq_len, num_v_heads, head_size), dtype="bfloat16")
        final_state = OutTensor((pool_size, num_v_heads, head_size, head_size), dtype="float32")
        return {
            "q": q,
            "k": k,
            "v": v,
            "initial_state": initial_state,
            "initial_state_indices": initial_state_indices,
            "A_log": A_log,
            "a": a,
            "dt_bias": dt_bias,
            "b": b,
            "scale": scale,
            "output": output,
            "final_state": final_state,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "num_q_heads": num_q_heads,
            "num_k_heads": num_k_heads,
            "num_v_heads": num_v_heads,
            "pool_size": pool_size,
        }

    def generate_example_test(self):
        return self._make_case(1, 4, 16, 16, 32, 3, 0.08838834764831845, example=True)

    def generate_functional_test(self):
        return [
            self._make_case(1, 4, 16, 16, 32, 3, 0.08838834764831845),
            self._make_case(32, 4, 16, 16, 32, 65, 0.08838834764831845),
            self._make_case(2, 4, 16, 16, 32, 5, 0.08838834764831845),
            self._make_case(4, 4, 16, 16, 32, 9, 0.08838834764831845),
            self._make_case(8, 4, 16, 16, 32, 17, 0.08838834764831845),
            self._make_case(16, 4, 16, 16, 32, 33, 0.08838834764831845),
            self._make_case(1, 4, 4, 4, 8, 49, 0.08838834764831843),
            self._make_case(48, 4, 4, 4, 8, 49, 0.08838834764831843),
            self._make_case(4, 4, 4, 4, 8, 49, 0.08838834764831843),
            self._make_case(8, 4, 4, 4, 8, 49, 0.08838834764831843),
            self._make_case(11, 4, 4, 4, 8, 49, 0.08838834764831843),
            self._make_case(16, 4, 4, 4, 8, 49, 0.08838834764831843),
            self._make_case(32, 4, 4, 4, 8, 49, 0.08838834764831843),
            self._make_case(1, 4, 8, 8, 16, 49, 0.08838834764831843),
            self._make_case(48, 4, 8, 8, 16, 49, 0.08838834764831843),
            self._make_case(4, 4, 8, 8, 16, 49, 0.08838834764831843),
            self._make_case(8, 4, 8, 8, 16, 49, 0.08838834764831843),
            self._make_case(15, 4, 8, 8, 16, 49, 0.08838834764831843),
            self._make_case(22, 4, 8, 8, 16, 49, 0.08838834764831843),
            self._make_case(32, 4, 8, 8, 16, 49, 0.08838834764831843),
        ]

    def generate_performance_test(self):
        return self._make_case(32, 4, 16, 16, 32, 65, 0.08838834764831845)
