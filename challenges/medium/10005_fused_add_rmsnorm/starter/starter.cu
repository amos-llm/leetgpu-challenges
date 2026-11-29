#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// hidden_states, residual, weight, output are device pointers
extern "C" void solve(const __nv_bfloat16* hidden_states, const __nv_bfloat16* residual,
                      const __nv_bfloat16* weight, __nv_bfloat16* output, int32_t batch_size,
                      int32_t hidden_size) {}
