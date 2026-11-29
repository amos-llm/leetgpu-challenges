# Adapted from FlashInfer Trace (Apache-2.0).
import ctypes
import math

import torch
import torch.nn.functional as F
from core.challenge_base import ChallengeBase, OutTensor, RandnTensor


class Challenge(ChallengeBase):
    name = "Gated DeltaNet Ragged Prefill"
    atol = 2e-04
    rtol = 8e-03
    num_gpus = 1
    access_tier = "free"

    def reference_impl(
        self,
        q,
        k,
        v,
        state,
        A_log,
        a,
        dt_bias,
        b,
        cu_seqlens,
        scale,
        output,
        new_state,
        total_seq_len,
        num_q_heads,
        num_k_heads,
        num_v_heads,
        num_seqs,
        len_cu_seqlens,
    ):
        head_size = 128
        assert q.shape == (total_seq_len, num_q_heads, head_size)
        assert q.dtype == torch.bfloat16
        assert k.shape == (total_seq_len, num_k_heads, head_size)
        assert k.dtype == torch.bfloat16
        assert v.shape == (total_seq_len, num_v_heads, head_size)
        assert v.dtype == torch.bfloat16
        assert state.shape == (num_seqs, num_v_heads, head_size, head_size)
        assert state.dtype == torch.float32
        assert A_log.shape == (num_v_heads,)
        assert A_log.dtype == torch.float32
        assert a.shape == (total_seq_len, num_v_heads)
        assert a.dtype == torch.bfloat16
        assert dt_bias.shape == (num_v_heads,)
        assert dt_bias.dtype == torch.float32
        assert b.shape == (total_seq_len, num_v_heads)
        assert b.dtype == torch.bfloat16
        assert cu_seqlens.shape == (len_cu_seqlens,)
        assert cu_seqlens.dtype == torch.int64
        assert output.shape == (total_seq_len, num_v_heads, head_size)
        assert output.dtype == torch.bfloat16
        assert new_state.shape == (num_seqs, num_v_heads, head_size, head_size)
        assert new_state.dtype == torch.float32
        result = self._trace_reference(
            q=q,
            k=k,
            v=v,
            state=state,
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            b=b,
            cu_seqlens=cu_seqlens,
            scale=scale,
        )
        output.copy_(result[0])
        new_state.copy_(result[1])

    def _matmul(self, a: torch.Tensor, b: torch.Tensor):
        return a.float() @ b.float()

    @torch.no_grad()
    def _trace_reference(self, q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale):
        total_seq_len, num_q_heads, head_size = q.shape
        num_v_heads = v.shape[1]
        num_k_heads = k.shape[1]
        num_sab_heads = max(num_q_heads, num_v_heads)
        num_seqs = cu_seqlens.size(0) - 1
        device = q.device
        if scale is None or scale == 0.0:
            scale = 1.0 / math.sqrt(head_size)
        x = a.float() + dt_bias.float()
        g = torch.exp(-torch.exp(A_log.float()) * F.softplus(x))
        beta = torch.sigmoid(b.float())
        q_exp = q.repeat_interleave(num_v_heads // num_q_heads, dim=1)
        k_exp = k.repeat_interleave(num_v_heads // num_k_heads, dim=1)
        output = torch.zeros(
            (total_seq_len, num_sab_heads, head_size), dtype=torch.bfloat16, device=device
        )
        new_state = torch.zeros(
            (num_seqs, num_sab_heads, head_size, head_size), dtype=torch.float32, device=device
        )
        for seq_idx in range(num_seqs):
            seq_start = int(cu_seqlens[seq_idx].item())
            seq_end = int(cu_seqlens[seq_idx + 1].item())
            seq_len = seq_end - seq_start
            if seq_len <= 0:
                continue
            if state is not None:
                state_HKV = state[seq_idx].clone().float().transpose(-1, -2)
            else:
                state_HKV = torch.zeros(
                    (num_sab_heads, head_size, head_size), dtype=torch.float32, device=device
                )
            for i in range(seq_len):
                t = seq_start + i
                q_H1K = q_exp[t].unsqueeze(1).float()
                k_H1K = k_exp[t].unsqueeze(1).float()
                v_H1V = v[t].unsqueeze(1).float()
                g_H11 = g[t].unsqueeze(1).unsqueeze(2)
                beta_H11 = beta[t].unsqueeze(1).unsqueeze(2)
                old_state_HKV = g_H11 * state_HKV
                old_v_H1V = self._matmul(k_H1K, old_state_HKV)
                new_v_H1V = beta_H11 * v_H1V + (1 - beta_H11) * old_v_H1V
                state_remove = torch.einsum("hkl,hlv->hkv", k_H1K.transpose(-1, -2), old_v_H1V)
                state_update = torch.einsum("hkl,hlv->hkv", k_H1K.transpose(-1, -2), new_v_H1V)
                state_HKV = old_state_HKV - state_remove + state_update
                o_H1V = scale * self._matmul(q_H1K, state_HKV)
                output[t] = o_H1V.squeeze(1).to(torch.bfloat16)
            new_state[seq_idx] = state_HKV.transpose(-1, -2)
        return (output, new_state)

    def get_solve_signature(self):
        return {
            "q": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "k": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "v": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "state": (ctypes.POINTER(ctypes.c_float), "in"),
            "A_log": (ctypes.POINTER(ctypes.c_float), "in"),
            "a": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "dt_bias": (ctypes.POINTER(ctypes.c_float), "in"),
            "b": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "cu_seqlens": (ctypes.POINTER(ctypes.c_int64), "in"),
            "scale": (ctypes.c_float, "in"),
            "output": (ctypes.POINTER(ctypes.c_uint16), "out"),
            "new_state": (ctypes.POINTER(ctypes.c_float), "out"),
            "total_seq_len": (ctypes.c_int32, "in"),
            "num_q_heads": (ctypes.c_int32, "in"),
            "num_k_heads": (ctypes.c_int32, "in"),
            "num_v_heads": (ctypes.c_int32, "in"),
            "num_seqs": (ctypes.c_int32, "in"),
            "len_cu_seqlens": (ctypes.c_int32, "in"),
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
        total_seq_len,
        num_q_heads,
        num_k_heads,
        num_v_heads,
        num_seqs,
        len_cu_seqlens,
        scale,
        *,
        example=False
    ):
        device = self.device
        head_size = 128
        cu_seqlens = torch.arange(len_cu_seqlens, device=device, dtype=torch.int64)
        cu_seqlens = cu_seqlens * total_seq_len // num_seqs
        q = (
            self._dense_input((total_seq_len, num_q_heads, head_size), torch.float32, example).mul_(
                head_size**-0.5
            )
        ).to(torch.bfloat16)
        k = (
            self._dense_input((total_seq_len, num_k_heads, head_size), torch.float32, example).mul_(
                head_size**-0.5
            )
        ).to(torch.bfloat16)
        v = self._input((total_seq_len, num_v_heads, head_size), torch.bfloat16, example)
        state = self._input((num_seqs, num_v_heads, head_size, head_size), torch.float32, example)
        A_log = self._input((num_v_heads,), torch.float32, example)
        a = self._input((total_seq_len, num_v_heads), torch.bfloat16, example)
        dt_bias = self._input((num_v_heads,), torch.float32, example)
        b = self._input((total_seq_len, num_v_heads), torch.bfloat16, example)
        output = OutTensor((total_seq_len, num_v_heads, head_size), dtype="bfloat16")
        new_state = OutTensor((num_seqs, num_v_heads, head_size, head_size), dtype="float32")
        return {
            "q": q,
            "k": k,
            "v": v,
            "state": state,
            "A_log": A_log,
            "a": a,
            "dt_bias": dt_bias,
            "b": b,
            "cu_seqlens": cu_seqlens,
            "scale": scale,
            "output": output,
            "new_state": new_state,
            "total_seq_len": total_seq_len,
            "num_q_heads": num_q_heads,
            "num_k_heads": num_k_heads,
            "num_v_heads": num_v_heads,
            "num_seqs": num_seqs,
            "len_cu_seqlens": len_cu_seqlens,
        }

    def generate_example_test(self):
        return self._make_case(6, 4, 4, 8, 1, 2, 0.08838834764831843, example=True)

    def generate_functional_test(self):
        return [
            self._make_case(16, 16, 16, 32, 1, 2, 0.08838834764831845),
            self._make_case(1024, 16, 16, 32, 64, 65, 0.08838834764831845),
            self._make_case(32, 16, 16, 32, 2, 3, 0.08838834764831845),
            self._make_case(64, 16, 16, 32, 4, 5, 0.08838834764831845),
            self._make_case(128, 16, 16, 32, 8, 9, 0.08838834764831845),
            self._make_case(256, 16, 16, 32, 16, 17, 0.08838834764831845),
            self._make_case(512, 16, 16, 32, 32, 33, 0.08838834764831845),
            self._make_case(6, 4, 4, 8, 1, 2, 0.08838834764831843),
            self._make_case(983, 4, 4, 8, 2, 3, 0.08838834764831843),
            self._make_case(28, 4, 4, 8, 2, 3, 0.08838834764831843),
            self._make_case(48, 4, 4, 8, 1, 2, 0.08838834764831843),
            self._make_case(85, 4, 4, 8, 2, 3, 0.08838834764831843),
            self._make_case(134, 4, 4, 8, 1, 2, 0.08838834764831843),
            self._make_case(341, 4, 4, 8, 2, 3, 0.08838834764831843),
            self._make_case(6, 8, 8, 16, 1, 2, 0.08838834764831843),
            self._make_case(983, 8, 8, 16, 2, 3, 0.08838834764831843),
            self._make_case(30, 8, 8, 16, 1, 2, 0.08838834764831843),
            self._make_case(46, 8, 8, 16, 2, 3, 0.08838834764831843),
            self._make_case(82, 8, 8, 16, 3, 4, 0.08838834764831843),
            self._make_case(134, 8, 8, 16, 1, 2, 0.08838834764831843),
            self._make_case(341, 8, 8, 16, 2, 3, 0.08838834764831843),
        ]

    def generate_performance_test(self):
        return self._make_case(1024, 16, 16, 32, 64, 65, 0.08838834764831845)
