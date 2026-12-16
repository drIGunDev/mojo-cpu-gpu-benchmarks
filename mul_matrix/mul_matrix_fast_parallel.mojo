from max.algorithm import parallelize
from std.sys import simd_width_of
from std.time import perf_counter_ns


# The n*n matrix is stored in a single flat buffer: element (i, j) = m[i * n + j]
def get_eye_matrix(n: Int) -> List[Float32]:
    var matrix = List[Float32](length=n * n, fill=0.0)
    for i in range(n):
        matrix[i * n + i] = 1.0
    return matrix^


def mul_matrix(
    a: List[Float32], b: List[Float32], n: Int, num_threads: Int
) -> List[Float32]:
    # How many Float32 values fit into one SIMD register
    comptime width = simd_width_of[Float32]()
    # 4 registers per step to keep the execution units busier
    comptime step = 4 * width

    var result = List[Float32](length=n * n, fill=0.0)
    var pa = a.unsafe_ptr()
    var pb = b.unsafe_ptr()
    var pr = result.unsafe_ptr()
    var vec_end = n - n % step

    # Each task computes one row of the result and writes only to that row,
    # so the threads need no synchronization
    def mul_row(i: Int) {imm}:
        var row = i * n
        # i-k-j order: the inner loop walks through memory sequentially
        for k in range(n):
            var aik = pa[unsafe_offset=row + k]
            var brow = k * n
            for j in range(0, vec_end, step):
                var x = pb.unsafe_load[width=step](brow + j)
                var y = pr.unsafe_load[width=step](row + j)
                pr.unsafe_store(row + j, x.fma(aik, y))
            # Remainder that is not a multiple of step
            for j in range(vec_end, n):
                pr[unsafe_offset=row + j] += aik * pb[unsafe_offset=brow + j]

    # n tasks (one per row) are shared among num_threads workers
    parallelize(mul_row, n, num_threads)
    return result^


def main():
    var n: Int = 10000
    var num_threads: Int = 1
    var a = get_eye_matrix(n)
    var b = get_eye_matrix(n)
    print("start ...")
    var start = perf_counter_ns()
    var c = mul_matrix(a, b, n, num_threads)
    var end = perf_counter_ns()
    print("n =", n)
    print("threads =", num_threads)
    print("A*B in", Float32(end - start) / 1e9, "s.")
    # Using the result keeps the compiler from removing the computation
    print("check:", c[0], c[n * n - 1])
