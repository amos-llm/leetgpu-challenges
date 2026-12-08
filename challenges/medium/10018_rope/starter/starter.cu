#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// q, k, cos_sin_cache, positions, q_out, k_out are device pointers
extern "C" void solve(const __nv_bfloat16* q, const __nv_bfloat16* k, const float* cos_sin_cache,
                      const int64_t* positions, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                      int32_t num_tokens, int32_t num_qo_heads, int32_t num_kv_heads,
                      int32_t max_seq_len) {}
