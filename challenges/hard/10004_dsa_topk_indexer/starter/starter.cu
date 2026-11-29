#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

// q_index_fp8, k_index_cache_fp8, weights, seq_lens, block_table, topk_indices are device pointers
extern "C" void solve(const __nv_fp8_e4m3* q_index_fp8, const int8_t* k_index_cache_fp8,
                      const float* weights, const int32_t* seq_lens, const int32_t* block_table,
                      int32_t* topk_indices, int32_t batch_size, int32_t num_pages,
                      int32_t max_num_pages) {}
