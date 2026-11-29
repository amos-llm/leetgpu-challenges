# Adapted from FlashInfer Trace (Apache-2.0).
import ctypes
import math

import torch
from core.challenge_base import ChallengeBase, OutTensor, RandnTensor


class Challenge(ChallengeBase):
    name = "FP8 Block Scaled MoE with DeepSeek Routing"
    atol = 2e-04
    rtol = 8e-03
    num_gpus = 1
    access_tier = "free"

    def reference_impl(
        self,
        routing_logits,
        routing_bias,
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        local_expert_offset,
        routed_scaling_factor,
        output,
        seq_len,
        num_experts,
        num_local_experts,
        num_groups,
        groups_per_token,
    ):
        hidden_size = 7168
        num_hidden_blocks = 56
        gemm1_out_size = 4096
        num_gemm1_out_blocks = 32
        intermediate_size = 2048
        num_intermediate_blocks = 16
        top_k = 8
        assert routing_logits.shape == (seq_len, num_experts)
        assert routing_logits.dtype == torch.float32
        assert routing_bias.shape == (num_experts,)
        assert routing_bias.dtype == torch.bfloat16
        assert hidden_states.shape == (seq_len, hidden_size)
        assert hidden_states.dtype == torch.float8_e4m3fn
        assert hidden_states_scale.shape == (num_hidden_blocks, seq_len)
        assert hidden_states_scale.dtype == torch.float32
        assert gemm1_weights.shape == (num_local_experts, gemm1_out_size, hidden_size)
        assert gemm1_weights.dtype == torch.float8_e4m3fn
        assert gemm1_weights_scale.shape == (
            num_local_experts,
            num_gemm1_out_blocks,
            num_hidden_blocks,
        )
        assert gemm1_weights_scale.dtype == torch.float32
        assert gemm2_weights.shape == (num_local_experts, hidden_size, intermediate_size)
        assert gemm2_weights.dtype == torch.float8_e4m3fn
        assert gemm2_weights_scale.shape == (
            num_local_experts,
            num_hidden_blocks,
            num_intermediate_blocks,
        )
        assert gemm2_weights_scale.dtype == torch.float32
        assert output.shape == (seq_len, hidden_size)
        assert output.dtype == torch.bfloat16
        result = self._trace_reference(
            routing_logits=routing_logits,
            routing_bias=routing_bias,
            hidden_states=hidden_states,
            hidden_states_scale=hidden_states_scale,
            gemm1_weights=gemm1_weights,
            gemm1_weights_scale=gemm1_weights_scale,
            gemm2_weights=gemm2_weights,
            gemm2_weights_scale=gemm2_weights_scale,
            local_expert_offset=local_expert_offset,
            routed_scaling_factor=routed_scaling_factor,
            top_k=top_k,
            num_groups=num_groups,
            groups_per_token=groups_per_token,
        )
        output.copy_(result)

    @torch.no_grad()
    def _trace_reference(
        self,
        routing_logits,
        routing_bias,
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        local_expert_offset,
        routed_scaling_factor,
        top_k,
        num_groups,
        groups_per_token,
    ):
        seq_len, hidden_size = hidden_states.shape
        intermediate_size = gemm2_weights.shape[-1]
        tokens = hidden_states.float().view(seq_len, hidden_size // 128, 128)
        tokens = (tokens * hidden_states_scale.T.unsqueeze(-1)).reshape(seq_len, hidden_size)
        base = routing_logits.float().sigmoid()
        ranked = base + routing_bias.float()
        if num_groups > 1:
            per_group = ranked.reshape(seq_len, num_groups, -1)
            group_scores = per_group.topk(2, dim=-1).values.sum(-1)
            chosen_groups = group_scores.topk(groups_per_token, dim=-1).indices
            allowed = torch.zeros_like(group_scores, dtype=torch.bool)
            allowed.scatter_(1, chosen_groups, True)
            ranked = ranked.masked_fill(
                ~allowed[:, :, None].expand_as(per_group).reshape_as(ranked), -torch.inf
            )
        experts = ranked.topk(top_k, dim=-1).indices
        weights = base.gather(1, experts)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-20)
        weights = weights * routed_scaling_factor
        output = torch.zeros_like(tokens)
        for local in range(gemm1_weights.shape[0]):
            token_ids, ranks = torch.nonzero(experts == local + local_expert_offset, as_tuple=True)
            if token_ids.numel() == 0:
                continue
            up_gate = (
                tokens[token_ids]
                @ self._dequant_weights(gemm1_weights[local], gemm1_weights_scale[local]).T
            )
            up, gate = up_gate.split(intermediate_size, dim=-1)
            activated = up * torch.nn.functional.silu(gate)
            value = (
                activated
                @ self._dequant_weights(gemm2_weights[local], gemm2_weights_scale[local]).T
            )
            output.index_add_(0, token_ids, value * weights[token_ids, ranks, None])
        return output.to(torch.bfloat16)

    def _dequant_weights(self, weights, scales):
        rows, cols = weights.shape
        unpacked = weights.float().reshape(rows // 128, 128, cols // 128, 128)
        return unpacked.mul_(scales[:, None, :, None]).reshape(rows, cols)

    def get_solve_signature(self):
        return {
            "routing_logits": (ctypes.POINTER(ctypes.c_float), "in"),
            "routing_bias": (ctypes.POINTER(ctypes.c_uint16), "in"),
            "hidden_states": (ctypes.POINTER(ctypes.c_uint8), "in"),
            "hidden_states_scale": (ctypes.POINTER(ctypes.c_float), "in"),
            "gemm1_weights": (ctypes.POINTER(ctypes.c_uint8), "in"),
            "gemm1_weights_scale": (ctypes.POINTER(ctypes.c_float), "in"),
            "gemm2_weights": (ctypes.POINTER(ctypes.c_uint8), "in"),
            "gemm2_weights_scale": (ctypes.POINTER(ctypes.c_float), "in"),
            "local_expert_offset": (ctypes.c_int32, "in"),
            "routed_scaling_factor": (ctypes.c_float, "in"),
            "output": (ctypes.POINTER(ctypes.c_uint16), "out"),
            "seq_len": (ctypes.c_int32, "in"),
            "num_experts": (ctypes.c_int32, "in"),
            "num_local_experts": (ctypes.c_int32, "in"),
            "num_groups": (ctypes.c_int32, "in"),
            "groups_per_token": (ctypes.c_int32, "in"),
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

    def _make_case(
        self,
        seq_len,
        num_experts,
        num_local_experts,
        num_groups,
        groups_per_token,
        local_expert_offset,
        routed_scaling_factor,
        *,
        example=False
    ):
        device = self.device
        hidden_size = 7168
        num_hidden_blocks = 56
        gemm1_out_size = 4096
        num_gemm1_out_blocks = 32
        intermediate_size = 2048
        num_intermediate_blocks = 16

        routing_logits = self._input((seq_len, num_experts), torch.float32, example)
        routing_bias = self._input((num_experts,), torch.bfloat16, example)
        hidden_states = (
            self._dense_input((seq_len, hidden_size), torch.float32, example)
            .clamp_(-2, 2)
            .to(torch.float8_e4m3fn)
        )
        hidden_states_scale = torch.empty(
            (num_hidden_blocks, seq_len), device=device, dtype=torch.float32
        ).uniform_(0.008, 0.024)
        gemm1_weights = self._expert_weights(
            "gemm1_weights", (num_local_experts, gemm1_out_size, hidden_size), (48, 4096, 7168)
        )
        gemm1_weights_scale = torch.empty(
            (num_local_experts, num_gemm1_out_blocks, num_hidden_blocks),
            device=device,
            dtype=torch.float32,
        ).uniform_(0.008, 0.024)
        gemm2_weights = self._expert_weights(
            "gemm2_weights", (num_local_experts, hidden_size, intermediate_size), (48, 7168, 2048)
        )
        gemm2_weights_scale = torch.empty(
            (num_local_experts, num_hidden_blocks, num_intermediate_blocks),
            device=device,
            dtype=torch.float32,
        ).uniform_(0.008, 0.024)
        output = OutTensor((seq_len, hidden_size), dtype="bfloat16")
        return {
            "routing_logits": routing_logits,
            "routing_bias": routing_bias,
            "hidden_states": hidden_states,
            "hidden_states_scale": hidden_states_scale,
            "gemm1_weights": gemm1_weights,
            "gemm1_weights_scale": gemm1_weights_scale,
            "gemm2_weights": gemm2_weights,
            "gemm2_weights_scale": gemm2_weights_scale,
            "local_expert_offset": local_expert_offset,
            "routed_scaling_factor": routed_scaling_factor,
            "output": output,
            "seq_len": seq_len,
            "num_experts": num_experts,
            "num_local_experts": num_local_experts,
            "num_groups": num_groups,
            "groups_per_token": groups_per_token,
        }

    def generate_example_test(self):
        return self._make_case(1, 256, 32, 8, 4, 32, 2.5, example=True)

    def generate_functional_test(self):
        return [
            self._make_case(64, 384, 48, 1, 1, 0, 2.5),
            self._make_case(1, 384, 48, 1, 1, 0, 2.5),
            self._make_case(62, 256, 32, 8, 4, 96, 2.5),
            self._make_case(1, 256, 32, 8, 4, 32, 2.5),
        ]

    def generate_performance_test(self):
        return self._make_case(64, 384, 48, 1, 1, 0, 2.5)
