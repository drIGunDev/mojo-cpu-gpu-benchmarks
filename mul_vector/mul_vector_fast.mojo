from max.algorithm import parallelize
from std.sys import simd_width_of
from std.time import perf_counter_ns

comptime Float = Float64

def mul_vector(
    vector1: List[Float],
    vector2: List[Float],
    num_threads: Int,
) -> Int:
    var length = len(vector1)
    # Uninitialized buffer: it is written below, before the timing starts
    var result = List[Float](unsafe_uninit_length=length)

    var p1 = vector1.unsafe_ptr()
    var p2 = vector2.unsafe_ptr()
    var p_out = result.unsafe_ptr()

    # How many Float values fit into one SIMD register (2 on Apple Silicon)
    comptime width = simd_width_of[Float]()
    var chunk_size = (length + num_threads - 1) // num_threads

    # Write every element now, so page faults do not happen inside the timing
    for i in range(length):
        p_out[unsafe_offset=i] = 0.0

    print("Starting element-wise multiplication of ", length, " elements...")

    var start = perf_counter_ns()

    def worker(thread_id: Int) {imm}:
        var begin = thread_id * chunk_size
        var end = min(begin + chunk_size, length)
        if begin >= end:
            return

        # 1. Main SIMD loop (steps by hardware vector width)
        var i = begin
        while i + width <= end:
            var v1 = p1.unsafe_load[width=width](i)
            var v2 = p2.unsafe_load[width=width](i)
            p_out.unsafe_store(i, v1 * v2)
            i += width

        # 2. Scalar tail loop for any remaining elements
        while i < end:
            p_out.unsafe_store(i, p1.unsafe_load(i) * p2.unsafe_load(i))
            i += 1

    parallelize(worker, num_threads, num_threads)

    var elapsed = perf_counter_ns() - start

    print("Completed element-wise multiplication of ", len(result), " elements.")
    
    # Using the result keeps the compiler from removing the computation
    print("Last element of the result:", result[length - 1])
    return elapsed


def main():
    var n = 500_000_000
    var num_threads = 10

    var vector1: List[Float] = [Float(i) for i in range(n)]
    var vector2: List[Float] = [Float(i) for i in range(n)]

    var time_taken = mul_vector(vector1, vector2, num_threads)

    print("Element-wise multiplication of", n, "elements took time:", Float64(time_taken) / 1e9, "seconds.")