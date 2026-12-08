#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// state, x, dt, A, B, C, D, dt_bias, state_batch_indices, output, new_state are device pointers
extern "C" void solve(const __nv_bfloat16* state, const __nv_bfloat16* x, const __nv_bfloat16* dt,
                      const float* A, const __nv_bfloat16* B, const __nv_bfloat16* C,
                      const __nv_bfloat16* D, const __nv_bfloat16* dt_bias,
                      const int32_t* state_batch_indices, __nv_bfloat16* output,
                      __nv_bfloat16* new_state, int32_t state_cache_size, int32_t nheads,
                      int32_t batch_size, int32_t ngroups) {}
