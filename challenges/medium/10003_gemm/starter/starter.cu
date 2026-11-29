#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// A, B, C are device pointers
extern "C" void solve(const half* A, const half* B, half* C, int32_t M, int32_t K, int32_t N) {}
