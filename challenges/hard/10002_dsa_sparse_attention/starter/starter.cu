#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, output, lse are device pointers
extern "C" void solve(const __nv_bfloat16* q_nope, const __nv_bfloat16* q_pe,
                      const __nv_bfloat16* ckv_cache, const __nv_bfloat16* kpe_cache,
                      const int32_t* sparse_indices, float sm_scale, __nv_bfloat16* output,
                      float* lse, int32_t num_tokens, int32_t num_pages, int32_t page_size) {}
