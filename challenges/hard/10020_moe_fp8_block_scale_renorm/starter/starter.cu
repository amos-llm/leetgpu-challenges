#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

// routing_logits, hidden_states, hidden_states_scale, gemm1_weights, gemm1_weights_scale,
// gemm2_weights, gemm2_weights_scale, output are device pointers
extern "C" void solve(const __nv_bfloat16* routing_logits, const __nv_fp8_e4m3* hidden_states,
                      const float* hidden_states_scale, const __nv_fp8_e4m3* gemm1_weights,
                      const float* gemm1_weights_scale, const __nv_fp8_e4m3* gemm2_weights,
                      const float* gemm2_weights_scale, __nv_bfloat16* output, int32_t seq_len,
                      int32_t hidden_size, int32_t num_hidden_blocks, int32_t gemm1_out_size,
                      int32_t num_gemm1_out_blocks, int32_t intermediate_size,
                      int32_t num_intermediate_blocks, int32_t top_k) {}
