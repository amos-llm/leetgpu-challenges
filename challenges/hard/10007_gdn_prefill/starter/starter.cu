#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, output, new_state are device pointers
extern "C" void solve(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                      const float* state, const float* A_log, const __nv_bfloat16* a,
                      const float* dt_bias, const __nv_bfloat16* b, const int64_t* cu_seqlens,
                      float scale, __nv_bfloat16* output, float* new_state, int32_t total_seq_len,
                      int32_t num_q_heads, int32_t num_k_heads, int32_t num_v_heads,
                      int32_t num_seqs, int32_t len_cu_seqlens, int32_t max_seqlen) {}
