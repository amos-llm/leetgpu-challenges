# Adapted from FlashInfer Trace (Apache-2.0).
import ctypes
import math

import torch
from core.challenge_base import ChallengeBase, OutTensor, RandnTensor


class Challenge(ChallengeBase):
    name = "FP8 Per Tensor Scaled MoE with Llama Routing"
    atol = 2e-04
    rtol = 8e-03
    num_gpus = 1
    access_tier = "free"

    def reference_impl(
        self,
        routing_logits,
        hidden_states,
        gemm1_weights,
        output1_scales_scalar,
        output1_scales_gate_scalar,
        gemm2_weights,
        output2_scales_scalar,
        routing_bias,
        output,
        seq_len,
    ):
        num_experts = 16
        hidden_size = 5120
        gemm1_out_size = 16384
        intermediate_size = 8192
        assert routing_logits.shape == (seq_len, num_experts)
        assert routing_logits.dtype == torch.bfloat16
        assert hidden_states.shape == (seq_len, hidden_size)
        assert hidden_states.dtype == torch.float8_e4m3fn
        assert gemm1_weights.shape == (num_experts, gemm1_out_size, hidden_size)
        assert gemm1_weights.dtype == torch.float8_e4m3fn
        assert output1_scales_scalar.shape == (num_experts,)
        assert output1_scales_scalar.dtype == torch.float32
        assert output1_scales_gate_scalar.shape == (num_experts,)
        assert output1_scales_gate_scalar.dtype == torch.float32
        assert gemm2_weights.shape == (num_experts, hidden_size, intermediate_size)
        assert gemm2_weights.dtype == torch.float8_e4m3fn
        assert output2_scales_scalar.shape == (num_experts,)
        assert output2_scales_scalar.dtype == torch.float32
        assert routing_bias.shape == (num_experts,)
        assert routing_bias.dtype == torch.bfloat16
        assert output.shape == (seq_len, hidden_size)
        assert output.dtype == torch.bfloat16
        result = self._trace_reference(
            routing_logits=routing_logits,
            hidden_states=hidden_states,
            gemm1_weights=gemm1_weights,
            output1_scales_scalar=output1_scales_scalar,
            output1_scales_gate_scalar=output1_scales_gate_scalar,
            gemm2_weights=gemm2_weights,
            output2_scales_scalar=output2_scales_scalar,
            routing_bias=routing_bias,
        )
        output.copy_(result)

    @torch.no_grad()
    def _trace_reference(
        self,
        routing_logits: torch.Tensor,
        routing_bias: torch.Tensor,
        hidden_states: torch.Tensor,
        gemm1_weights: torch.Tensor,
        output1_scales_scalar: torch.Tensor,
        output1_scales_gate_scalar: torch.Tensor,
        gemm2_weights: torch.Tensor,
        output2_scales_scalar: torch.Tensor,
    ):
        E = 16
        H = 5120
        expert_intermediate_size = 8192
        TOP_K = 1
        T = routing_logits.shape[0]
        device = routing_logits.device
        scores = torch.sigmoid(routing_logits.to(torch.float32))
        topk_weights, topk_idx = torch.topk(scores, k=TOP_K, dim=-1)
        hs_f32 = hidden_states.to(torch.float32)
        output = torch.zeros(T, H, dtype=torch.float32, device=device)
        for e in range(E):
            for k in range(TOP_K):
                tok_mask = topk_idx[:, k] == e
                if not tok_mask.any():
                    continue
                tok_idx = torch.nonzero(tok_mask, as_tuple=False).squeeze(1)
                w = topk_weights[tok_idx, k].unsqueeze(1)
                A_e = hs_f32[tok_idx] * w
                g1 = A_e @ gemm1_weights[e].float().t()
                act = g1[:, :expert_intermediate_size] * output1_scales_scalar[e]
                gate = g1[:, expert_intermediate_size:] * output1_scales_gate_scalar[e]
                c = torch.nn.functional.silu(gate) * act
                o = c @ gemm2_weights[e].float().t() * output2_scales_scalar[e]
                output.index_add_(0, tok_idx, o)
        return output.to(torch.bfloat16)

    def get_solve_signature(self):
        return {
            "routing_logits": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "hidden_states": (ctypes.POINTER(ctypes.c_uint8), "in"),
            "gemm1_weights": (ctypes.POINTER(ctypes.c_uint8), "in"),
            "output1_scales_scalar": (ctypes.POINTER(ctypes.c_float), "in"),
            "output1_scales_gate_scalar": (ctypes.POINTER(ctypes.c_float), "in"),
            "gemm2_weights": (ctypes.POINTER(ctypes.c_uint8), "in"),
            "output2_scales_scalar": (ctypes.POINTER(ctypes.c_float), "in"),
            "routing_bias": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "output": (ctypes.POINTER(ctypes.c_uint16), "out"),
            "seq_len": (ctypes.c_int32, "in"),
        }

    def _input(self, shape, dtype, example):
        if example:
            return torch.zeros(shape, dtype=dtype, device=self.device)
        return RandnTensor(shape, dtype=str(dtype).removeprefix("torch."))

    def _dense_input(self, shape, dtype, example):
        if example:
            return torch.zeros(shape, dtype=dtype, device=self.device)
        return torch.randn(shape, dtype=dtype, device=self.device)

    def _expert_weights(self, name, shape, capacity):
        # The same model weights can be reused across requests. Keep one backing
        # allocation per weight tensor when the runner asks for all test suites.
        storage = self.__dict__.setdefault("_weight_storage", {})
        if name not in storage:
            weights = torch.empty(capacity, device=self.device, dtype=torch.float8_e4m3fn)
            for expert in weights.unbind(0):
                values = torch.randn(expert.shape, dtype=torch.float16, device=self.device)
                expert.copy_(values.clamp_(-2, 2))
            storage[name] = weights
        return storage[name].flatten()[: math.prod(shape)].view(shape)

    def _make_case(self, seq_len, *, example=False):
        device = self.device
        num_experts = 16
        hidden_size = 5120
        gemm1_out_size = 16384
        intermediate_size = 8192

        routing_logits = self._input((seq_len, num_experts), torch.bfloat16, example)
        hidden_states = (
            self._dense_input((seq_len, hidden_size), torch.float32, example)
            .clamp_(-2, 2)
            .to(torch.float8_e4m3fn)
        )
        gemm1_weights = self._expert_weights(
            "gemm1_weights", (num_experts, gemm1_out_size, hidden_size), (16, 16384, 5120)
        )
        output1_scales_scalar = torch.empty(
            (num_experts,), device=device, dtype=torch.float32
        ).uniform_(0.008, 0.024)
        output1_scales_gate_scalar = torch.empty(
            (num_experts,), device=device, dtype=torch.float32
        ).uniform_(0.008, 0.024)
        gemm2_weights = self._expert_weights(
            "gemm2_weights", (num_experts, hidden_size, intermediate_size), (16, 5120, 8192)
        )
        output2_scales_scalar = torch.empty(
            (num_experts,), device=device, dtype=torch.float32
        ).uniform_(0.008, 0.024)
        routing_bias = self._input((num_experts,), torch.bfloat16, example)
        output = OutTensor((seq_len, hidden_size), dtype="bfloat16")
        return {
            "routing_logits": routing_logits,
            "hidden_states": hidden_states,
            "gemm1_weights": gemm1_weights,
            "output1_scales_scalar": output1_scales_scalar,
            "output1_scales_gate_scalar": output1_scales_gate_scalar,
            "gemm2_weights": gemm2_weights,
            "output2_scales_scalar": output2_scales_scalar,
            "routing_bias": routing_bias,
            "output": output,
            "seq_len": seq_len,
        }

    def generate_example_test(self):
        return self._make_case(1, example=True)

    def generate_functional_test(self):
        return [
            self._make_case(64),
            self._make_case(1),
        ]

    def generate_performance_test(self):
        return self._make_case(64)
