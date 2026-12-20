from max.algorithm import parallelize
from std.time import perf_counter_ns

comptime Float = Float64

# The n*n matrix is stored in a single flat buffer: element (i, j) = m[i * n + j]
def get_eye_matrix(n: Int) -> List[Float]:
    var matrix = List[Float](length=n * n, fill=0.0)
    for i in range(n):
        matrix[i * n + i] = 1.0
    return matrix^


def mul_matrix(
    a: List[Float], b: List[Float], n: Int, num_threads: Int
) -> List[Float]:
    var result = List[Float](length=n * n, fill=0.0)
    var pa = a.unsafe_ptr()
    var pb = b.unsafe_ptr()
    var pr = result.unsafe_ptr()

    # Each thread computes its own block of rows and writes only to those rows,
    # so the threads need no synchronization
    def mul_rows(t: Int) {imm}:
        # The row counts of the blocks differ by at most one
        var first_row = t * n // num_threads
        var last_row = (t + 1) * n // num_threads
        for i in range(first_row, last_row):
            var row = i * n
            # i-k-j order: the inner loop walks through memory sequentially
            for k in range(n):
                var aik = pa[unsafe_offset=row + k]
                var brow = k * n
                for j in range(n):
                    pr[unsafe_offset=row + j] += aik * pb[unsafe_offset=brow + j]

    parallelize(mul_rows, num_threads, num_threads)
    return result^


def main():
    var n: Int = 10000
    var num_threads: Int = 10
    var a = get_eye_matrix(n)
    var b = get_eye_matrix(n)
    print("start ...")
    var start = perf_counter_ns()
    var c = mul_matrix(a, b, n, num_threads)
    var end = perf_counter_ns()
    print("n =", n)
    print("threads =", num_threads)
    print("A*B in", Float64(end - start) / 1e9, "s.")
    # Using the result keeps the compiler from removing the computation
    print("check:", c[0], c[n * n - 1])
