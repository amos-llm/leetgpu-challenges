from std.memory import UnsafePointer


# probs, top_k, uniform_samples, samples are device pointers
@export
def solve(
    probs: UnsafePointer[Float32, MutAnyOrigin],
    top_k: UnsafePointer[Int32, MutAnyOrigin],
    uniform_samples: UnsafePointer[Float32, MutAnyOrigin],
    samples: UnsafePointer[Int64, MutAnyOrigin],
    batch_size: Int32,
    vocab_size: Int32,
) raises:
    pass
