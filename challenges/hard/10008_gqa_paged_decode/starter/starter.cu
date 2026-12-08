#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// q, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len, output, lse are device pointers
extern "C" void solve(const __nv_bfloat16* q, const __nv_bfloat16* k_cache,
                      const __nv_bfloat16* v_cache, const int32_t* kv_indptr,
                      const int32_t* kv_indices, const int32_t* kv_last_page_len, float sm_scale,
                      __nv_bfloat16* output, float* lse, int32_t batch_size, int32_t num_qo_heads,
                      int32_t head_dim, int32_t num_pages, int32_t num_kv_heads, int32_t len_indptr,
                      int32_t num_kv_indices) {}
