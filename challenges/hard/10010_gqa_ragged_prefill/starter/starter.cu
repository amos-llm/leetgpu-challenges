#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// q, k, v, qo_indptr, kv_indptr, output, lse are device pointers
extern "C" void solve(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                      const int32_t* qo_indptr, const int32_t* kv_indptr, float sm_scale,
                      __nv_bfloat16* output, float* lse, int32_t total_q, int32_t num_qo_heads,
                      int32_t head_dim, int32_t total_kv, int32_t num_kv_heads, int32_t len_indptr,
                      int32_t max_seqlen_q, int32_t max_seqlen_k) {}
