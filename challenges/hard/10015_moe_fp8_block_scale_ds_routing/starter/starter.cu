#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

// routing_logits, routing_bias, hidden_states, hidden_states_scale, gemm1_weights,
// gemm1_weights_scale, gemm2_weights, gemm2_weights_scale, output are device pointers
extern "C" void solve(const float* routing_logits, const __nv_bfloat16* routing_bias,
                      const __nv_fp8_e4m3* hidden_states, const float* hidden_states_scale,
                      const __nv_fp8_e4m3* gemm1_weights, const float* gemm1_weights_scale,
                      const __nv_fp8_e4m3* gemm2_weights, const float* gemm2_weights_scale,
                      int32_t local_expert_offset, float routed_scaling_factor,
                      __nv_bfloat16* output, int32_t seq_len, int32_t num_experts,
                      int32_t num_local_experts, int32_t num_groups, int32_t groups_per_token) {}
