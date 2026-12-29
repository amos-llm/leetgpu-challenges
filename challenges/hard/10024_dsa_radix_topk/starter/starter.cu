#include <cuda_runtime.h>
#include <stdint.h>

// logits, seq_lens, block_table, topk_indices are device pointers
extern "C" void solve(const float* logits, const int32_t* seq_lens, const int32_t* block_table,
                      int32_t* topk_indices, int32_t batch_size, int32_t num_pages,
                      int32_t max_num_pages) {}
