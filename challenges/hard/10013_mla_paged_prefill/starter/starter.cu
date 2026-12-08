#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// q_nope, q_pe, ckv_cache, kpe_cache, qo_indptr, kv_indptr, kv_indices, kv_last_page_len, output,
// lse are device pointers
extern "C" void solve(const __nv_bfloat16* q_nope, const __nv_bfloat16* q_pe,
                      const __nv_bfloat16* ckv_cache, const __nv_bfloat16* kpe_cache,
                      const int32_t* qo_indptr, const int32_t* kv_indptr, const int32_t* kv_indices,
                      const int32_t* kv_last_page_len, float sm_scale, __nv_bfloat16* output,
                      float* lse, int32_t total_q, int32_t num_pages, int32_t len_indptr,
                      int32_t num_kv_indices, int32_t batch_size, int32_t max_seqlen_q,
                      int32_t max_seqlen_k) {}
