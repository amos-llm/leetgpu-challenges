from std.memory import UnsafePointer


# A, B, C are device pointers
@export
def solve(
    A: UnsafePointer[Float16, MutAnyOrigin],
    B: UnsafePointer[Float16, MutAnyOrigin],
    C: UnsafePointer[Float16, MutAnyOrigin],
    M: Int32,
    K: Int32,
    N: Int32,
) raises:
    pass
