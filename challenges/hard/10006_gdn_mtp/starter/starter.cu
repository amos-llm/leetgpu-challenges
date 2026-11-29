#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// q, k, v, initial_state, initial_state_indices, A_log, a, dt_bias, b, output, final_state are
// device pointers
extern "C" void solve(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                      const float* initial_state, const int32_t* initial_state_indices,
                      const float* A_log, const __nv_bfloat16* a, const float* dt_bias,
                      const __nv_bfloat16* b, float scale, __nv_bfloat16* output,
                      float* final_state, int32_t batch_size, int32_t seq_len, int32_t num_q_heads,
                      int32_t num_k_heads, int32_t num_v_heads, int32_t pool_size) {}
