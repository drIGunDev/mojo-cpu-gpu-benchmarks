from max.algorithm import parallelize
from std.sys import simd_width_of, num_performance_cores
from std.time import perf_counter_ns

# Fast solution of A * X = B for a general (non-symmetric) square A.
# Gaussian elimination without pivot search and without row or column swaps:
# every leading pivot must be non-zero, which diagonal dominance guarantees.
# The n*n matrix is stored in a flat buffer: element (i, j) = A[i * n + j]

# Number of pivot rows processed per pass (a multiple of 4)
comptime BLOCK = 64
# With fewer rows, starting the threads costs more than the computation itself
comptime PARALLEL_MIN_ROWS = 128
comptime EPSILON = 1e-20

comptime Float = Float64

def base(i: Int, j: Int, n: Int) -> Float:
    var max_value = Float(n) * 10.0
    if j >= 0 and j < i:
        return Float(j) / Float(i) * max_value
    return Float(n - j) / Float(n - i) * max_value


# Each diagonal element is the sum of the other elements in its row times domination.
# With domination > 1 the matrix is symmetric and strictly diagonally dominant
def init_a(n: Int, domination: Float = 2.0) -> List[Float]:
    var a = List[Float](length=n * n, fill=0.0)
    for i in range(n):
        var s = Float(0.0)
        for j in range(n):
            a[i * n + j] = base(i, j, n) + base(j, i, n)
            if j != i:
                s += base(i, j, n) + base(j, i, n)
        a[i * n + i] = s * domination
    return a^


def init_x(n: Int) -> List[Float]:
    var x = List[Float](length=n, fill=0.0)
    for i in range(n):
        x[i] = Float(i)
    return x^


def init_b(a: List[Float], x: List[Float]) -> List[Float]:
    var n = len(x)
    var b = List[Float](length=n, fill=0.0)
    for i in range(n):
        var total = Float(0.0)
        for j in range(n):
            total += a[i * n + j] * x[j]
        b[i] = total
    return b^


# The contents of a and b are modified while solving
def solve(mut a: List[Float], mut b: List[Float]) raises -> List[Float]:
    # 2 SIMD registers per step
    comptime width = 2 * simd_width_of[Float]()

    var n = len(b)
    if len(a) != n * n:
        raise Error("matrix format error")
    var pa = a.unsafe_ptr()
    var pb = b.unsafe_ptr()
    var tasks = 4 * num_performance_cores()

    # forward elimination, in blocks of BLOCK pivot rows
    for k0 in range(0, n, BLOCK):
        var k1 = min(k0 + BLOCK, n)

        # 1. Rows inside the block are processed one after another
        for p in range(k0, k1):
            var pivot = pa[unsafe_offset=p * n + p]
            if not abs(pivot) > EPSILON:
                raise Error("zero pivot: elimination without row swaps fails")
            for i in range(p + 1, k1):
                var f = pa[unsafe_offset=i * n + p] / pivot
                var j = p + 1
                while j + width <= n:
                    var x = pa.unsafe_load[width=width](p * n + j)
                    var y = pa.unsafe_load[width=width](i * n + j)
                    pa.unsafe_store(i * n + j, x.fma(-f, y))
                    j += width
                while j < n:
                    pa[unsafe_offset=i * n + j] -= f * pa[unsafe_offset=p * n + j]
                    j += 1
                pb[unsafe_offset=i] -= f * pb[unsafe_offset=p]

        # 2. Rows below the block are independent of each other. Each one receives
        # the contribution of all pivot rows of the block at once, 4 per pass.
        # A partial block is always the last one, so there are no rows below it
        def update_row(i: Int) {imm}:
            var ri = i * n
            for p in range(k0, k1, 4):
                var r0 = p * n
                var r1 = r0 + n
                var r2 = r1 + n
                var r3 = r2 + n
                # each multiplier depends on the previous pivots of the group
                var f0 = pa[unsafe_offset=ri + p] / pa[unsafe_offset=r0 + p]
                var f1 = (
                    pa[unsafe_offset=ri + p + 1]
                    - f0 * pa[unsafe_offset=r0 + p + 1]
                ) / pa[unsafe_offset=r1 + p + 1]
                var f2 = (
                    pa[unsafe_offset=ri + p + 2]
                    - f0 * pa[unsafe_offset=r0 + p + 2]
                    - f1 * pa[unsafe_offset=r1 + p + 2]
                ) / pa[unsafe_offset=r2 + p + 2]
                var f3 = (
                    pa[unsafe_offset=ri + p + 3]
                    - f0 * pa[unsafe_offset=r0 + p + 3]
                    - f1 * pa[unsafe_offset=r1 + p + 3]
                    - f2 * pa[unsafe_offset=r2 + p + 3]
                ) / pa[unsafe_offset=r3 + p + 3]
                var j = p + 4
                while j + width <= n:
                    var y = pa.unsafe_load[width=width](ri + j)
                    y = pa.unsafe_load[width=width](r0 + j).fma(-f0, y)
                    y = pa.unsafe_load[width=width](r1 + j).fma(-f1, y)
                    y = pa.unsafe_load[width=width](r2 + j).fma(-f2, y)
                    y = pa.unsafe_load[width=width](r3 + j).fma(-f3, y)
                    pa.unsafe_store(ri + j, y)
                    j += width
                while j < n:
                    pa[unsafe_offset=ri + j] -= (
                        f0 * pa[unsafe_offset=r0 + j]
                        + f1 * pa[unsafe_offset=r1 + j]
                        + f2 * pa[unsafe_offset=r2 + j]
                        + f3 * pa[unsafe_offset=r3 + j]
                    )
                    j += 1
                pb[unsafe_offset=i] -= (
                    f0 * pb[unsafe_offset=p]
                    + f1 * pb[unsafe_offset=p + 1]
                    + f2 * pb[unsafe_offset=p + 2]
                    + f3 * pb[unsafe_offset=p + 3]
                )

        if n - k1 < PARALLEL_MIN_ROWS:
            for i in range(k1, n):
                update_row(i)
        else:
            def update_task(t: Int) {imm}:
                for i in range(k1 + t, n, tasks):
                    update_row(i)

            parallelize(update_task, tasks)

    # back substitution
    var x = List[Float](length=n, fill=0.0)
    for i in range(n - 1, -1, -1):
        var total = Float(0.0)
        for j in range(i + 1, n):
            total += a[i * n + j] * x[j]
        x[i] = (b[i] - total) / a[i * n + i]
    return x^


def max_error(x: List[Float], expected: List[Float]) -> Float:
    var result = Float(0.0) 
    for i in range(len(x)):
        result = max(result, abs(x[i] - expected[i]))
    return result


def main() raises:
    var n = 5000
    var x = init_x(n)
    var a = init_a(n)
    var b = init_b(a, x)

    print("start solving ...")
    var start = perf_counter_ns()
    var xx = solve(a, b)
    var end = perf_counter_ns()
    print("n=", n)
    print("duration -", Float64(end - start) / 1e6, "ms.")
    print("max error:", max_error(xx, x))
