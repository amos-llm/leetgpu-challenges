#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

// routing_logits, hidden_states, gemm1_weights, output1_scales_scalar, output1_scales_gate_scalar,
// gemm2_weights, output2_scales_scalar, routing_bias, output are device pointers
extern "C" void solve(const __nv_bfloat16* routing_logits, const __nv_fp8_e4m3* hidden_states,
                      const __nv_fp8_e4m3* gemm1_weights, const float* output1_scales_scalar,
                      const float* output1_scales_gate_scalar, const __nv_fp8_e4m3* gemm2_weights,
                      const float* output2_scales_scalar, const __nv_bfloat16* routing_bias,
                      __nv_bfloat16* output, int32_t seq_len) {}
