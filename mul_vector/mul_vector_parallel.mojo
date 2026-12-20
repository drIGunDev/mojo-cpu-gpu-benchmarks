from max.algorithm import parallelize
from std.time import perf_counter_ns

comptime Float = Float64

def mul_vector(vector1: List[Float], vector2: List[Float], num_threads: Int) -> Int:

    var length = len(vector1)
    var chunk_size = length // num_threads
    print("Vector length:", length)
    print("Number of threads:", num_threads)
    print("Chunk size:", chunk_size)
    var result = List[Float](length=length, fill=0.0)

    var pv1 = vector1.unsafe_ptr()
    var pv2 = vector2.unsafe_ptr()
    var pr = result.unsafe_ptr()

    print("Starting element-wise multiplication of ", length, " elements...")

    var start = perf_counter_ns()

    def mul_chunk(i: Int) {imm}:

        var start_index = i * chunk_size
        var end_index = (i + 1) * chunk_size if i < num_threads - 1 else length
        
        if start_index >= length:
            return  # No work for this thread

        #print("Thread ", i, " processing indices ", start_index, " to ", end_index - 1)

        for j in range(start_index, end_index):
            pr[unsafe_offset=j] = pv1[unsafe_offset=j] * pv2[unsafe_offset=j]

    parallelize(mul_chunk, num_threads, num_threads)

    var end = perf_counter_ns()

    print("Completed element-wise multiplication of ", len(result), " elements.")

    # Using the result keeps the compiler from removing the computation
    print("Last element of the result: ", result[length - 1])
    return end - start


def main():
    var n = 500_000_000
    var num_threads = 10

    var vector1: List[Float] = [Float(i) for i in range(n)]
    var vector2: List[Float] = [Float(i) for i in range(n)]

    var time_taken = mul_vector(vector1, vector2, num_threads)

    print("Element-wise multiplication of" , n, "elements took time: ", Float64(time_taken) / 1e9, " seconds.")