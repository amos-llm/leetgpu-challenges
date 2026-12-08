#include <cuda_runtime.h>
#include <stdint.h>

// probs, top_k, uniform_samples, samples are device pointers
extern "C" void solve(const float* probs, const int32_t* top_k, const float* uniform_samples,
                      int64_t* samples, int32_t batch_size, int32_t vocab_size) {}
