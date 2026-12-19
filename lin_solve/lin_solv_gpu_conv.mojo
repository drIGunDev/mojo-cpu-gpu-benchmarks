from max.gpu import global_idx, thread_idx, block_idx, barrier
from max.gpu.host import DeviceContext, DeviceBuffer
from max.algorithm import parallelize
from std.memory import stack_allocation
from std.sys import simd_width_of
from std.time import perf_counter_ns

# Solves A * X = B for a general (non-symmetric) square A.
# No pivot search and no row or column swaps: every leading pivot must be
# non-zero, which diagonal dominance guarantees.
# The GPU factorizes the matrix (forward elimination), the CPU solves the triangular systems.
# Apple GPUs support only Float32. Float64 accuracy is restored by
# iterative refinement: the residual b - A * x is computed on the CPU in Float64,
# and the correction to x is found with the same factorization.

comptime TILE = 16
# Number of pivot rows processed per pass (a multiple of TILE)
comptime BLOCK = 64
comptime EPSILON = 1e-20
comptime MAX_ITERATIONS = 30


def base(i: Int, j: Int, n: Int) -> Float64:
    var max_value = Float64(n) * 10.0
    if j >= 0 and j < i:
        return Float64(j) / Float64(i) * max_value
    return Float64(n - j) / Float64(n - i) * max_value


# Each diagonal element is the sum of the other elements in its row times domination.
# With domination > 1 the matrix is symmetric and strictly diagonally dominant
def init_a(n: Int, domination: Float64 = 2.0) -> List[Float64]:
    var a = List[Float64](length=n * n, fill=0.0)
    for i in range(n):
        var s = 0.0
        for j in range(n):
            a[i * n + j] = base(i, j, n) + base(j, i, n)
            if j != i:
                s += base(i, j, n) + base(j, i, n)
        a[i * n + i] = s * domination
    return a^


def init_x(n: Int) -> List[Float64]:
    var x = List[Float64](length=n, fill=0.0)
    for i in range(n):
        x[i] = Float64(i)
    return x^


def init_b(a: List[Float64], x: List[Float64]) -> List[Float64]:
    var n = len(x)
    var b = List[Float64](length=n, fill=0.0)
    for i in range(n):
        var total = 0.0
        for j in range(n):
            total += a[i * n + j] * x[j]
        b[i] = total
    return b^


# Eliminates pivot row p from the rectangle: rows [first_row, last_row),
# columns [first_col, last_col), first_col > p. It only reads row p and column p and writes neither.
# The multipliers are not stored: column p keeps its value from before step p
def panel_kernel(
    a: Pointer[Float32, MutAnyOrigin],
    n32: Int32,
    p32: Int32,
    first32: Int32,
    first_col32: Int32,
    last_row32: Int32,
    last_col32: Int32,
):
    var n = Int(n32)
    var p = Int(p32)
    var i = Int(first32) + Int(global_idx.y)
    var j = Int(first_col32) + Int(global_idx.x)
    if i < Int(last_row32) and j < Int(last_col32):
        var f = a[unsafe_offset=i * n + p] / a[unsafe_offset=p * n + p]
        a[unsafe_offset=i * n + j] -= f * a[unsafe_offset=p * n + j]


# Updates the trailing submatrix: A[i][j] -= sum over p in the block of
# a[i][p] / a[p][p] * a[p][j]. In essence this is a tiled matrix multiplication
def trailing_kernel(
    a: Pointer[Float32, MutAnyOrigin], n32: Int32, k032: Int32, k132: Int32
):
    var n = Int(n32)
    var k0 = Int(k032)
    var k1 = Int(k132)
    var tw = stack_allocation[TILE * TILE, Float32, address_space=AddressSpace.shared]()
    var tu = stack_allocation[TILE * TILE, Float32, address_space=AddressSpace.shared]()

    var lx = Int(thread_idx.x)
    var ly = Int(thread_idx.y)
    var i = k1 + Int(global_idx.y)
    var j = k1 + Int(global_idx.x)
    var local = ly * TILE + lx
    var acc: Float32 = 0.0

    for t0 in range(k0, k1, TILE):
        var w: Float32 = 0.0
        var u: Float32 = 0.0
        if i < n:
            var p = t0 + lx
            w = a[unsafe_offset=i * n + p] / a[unsafe_offset=p * n + p]
        if j < n:
            u = a[unsafe_offset=(t0 + ly) * n + j]
        tw[unsafe_offset=local] = w
        tu[unsafe_offset=local] = u
        barrier()

        for t in range(TILE):
            acc += tw[unsafe_offset=ly * TILE + t] * tu[unsafe_offset=t * TILE + lx]
        barrier()

    if i < n and j < n:
        a[unsafe_offset=i * n + j] -= acc


# Factorizes the matrix on the GPU, in place in buffer a
def factorize(
    ctx: DeviceContext, a: DeviceBuffer[DType.float32], n: Int, block: Int
) raises:
    for k0 in range(0, n, block):
        var k1 = min(k0 + block, n)
        for p in range(k0, k1):
            # panel columns (p, k1) for all rows below the pivot
            var rows = n - p - 1
            var cols = k1 - p - 1
            if rows > 0 and cols > 0:
                ctx.enqueue_function[panel_kernel](
                    a, Int32(n), Int32(p), Int32(p + 1), Int32(p + 1), Int32(n), Int32(k1),
                    grid_dim=((cols + 31) // 32, rows), block_dim=(32, 1),
                )
            # the rest of the pivot rows of the block: columns [k1, n)
            rows = k1 - p - 1
            cols = n - k1
            if rows > 0 and cols > 0:
                ctx.enqueue_function[panel_kernel](
                    a, Int32(n), Int32(p), Int32(p + 1), Int32(k1), Int32(k1), Int32(n),
                    grid_dim=((cols + 31) // 32, rows), block_dim=(32, 1),
                )
        if k1 < n:
            var groups = (n - k1 + TILE - 1) // TILE
            ctx.enqueue_function[trailing_kernel](
                a, Int32(n), Int32(k0), Int32(k1),
                grid_dim=(groups, groups), block_dim=(TILE, TILE),
            )


# Solves the two triangular systems using the factorization (on the CPU, Float64).
# L[i][p] = u[i][p] / u[p][p], the upper triangle of u is U
def solve_factored(u: List[Float32], b: List[Float64]) raises -> List[Float64]:
    comptime width = 4 * simd_width_of[Float64]()
    var n = len(b)
    var z = List[Float64](length=n, fill=0.0)
    var x = List[Float64](length=n, fill=0.0)
    var pu = u.unsafe_ptr()
    var pz = z.unsafe_ptr()
    var px = x.unsafe_ptr()

    # forward pass: z[i] = y[i] / u[i][i], so every row is a contiguous dot product
    for i in range(n):
        var pivot = Float64(u[i * n + i])
        # a GPU kernel cannot raise an exception, so the check is done here
        if not abs(pivot) > EPSILON:
            raise Error("zero pivot: elimination without row swaps fails")
        var sums = SIMD[DType.float64, width](0.0)
        var j = 0
        while j + width <= i:
            var row = pu.unsafe_load[width=width](i * n + j).cast[DType.float64]()
            sums = row.fma(pz.unsafe_load[width=width](j), sums)
            j += width
        var total = sums.reduce_add()
        while j < i:
            total += Float64(u[i * n + j]) * z[j]
            j += 1
        z[i] = (b[i] - total) / pivot

    # back substitution: x[i] = z[i] - sum / u[i][i]
    for i in range(n - 1, -1, -1):
        var sums = SIMD[DType.float64, width](0.0)
        var j = i + 1
        while j + width <= n:
            var row = pu.unsafe_load[width=width](i * n + j).cast[DType.float64]()
            sums = row.fma(px.unsafe_load[width=width](j), sums)
            j += width
        var total = sums.reduce_add()
        while j < n:
            total += Float64(u[i * n + j]) * x[j]
            j += 1
        x[i] = z[i] - total / Float64(u[i * n + i])
    return x^


# Residual r = b - A * x in Float64, rows are computed in parallel
def residual(a: List[Float64], x: List[Float64], b: List[Float64]) -> List[Float64]:
    comptime width = 4 * simd_width_of[Float64]()
    var n = len(b)
    var r = List[Float64](length=n, fill=0.0)
    var pa = a.unsafe_ptr()
    var px = x.unsafe_ptr()
    var pb = b.unsafe_ptr()
    var pr = r.unsafe_ptr()

    def row_residual(i: Int) {imm}:
        var sums = SIMD[DType.float64, width](0.0)
        var j = 0
        while j + width <= n:
            sums = pa.unsafe_load[width=width](i * n + j).fma(
                px.unsafe_load[width=width](j), sums
            )
            j += width
        var total = sums.reduce_add()
        while j < n:
            total += pa[unsafe_offset=i * n + j] * px[unsafe_offset=j]
            j += 1
        pr[unsafe_offset=i] = pb[unsafe_offset=i] - total

    parallelize(row_residual, n)
    return r^


def max_abs(v: List[Float64]) -> Float64:
    var result = 0.0
    for i in range(len(v)):
        result = max(result, abs(v[i]))
    return result


# Refines x while the corrections keep shrinking noticeably. Returns the iteration count
def refine(
    a: List[Float64], u: List[Float32], b: List[Float64], mut x: List[Float64]
) raises -> Int:
    var previous = max_abs(x)
    for iteration in range(1, MAX_ITERATIONS + 1):
        var dx = solve_factored(u, residual(a, x, b))
        var size = max_abs(dx)
        if not size < 0.5 * previous:
            # the correction stopped shrinking. If it is already small, the accuracy limit
            # has been reached, otherwise the factorization is too inaccurate
            if size <= 1e-5 * max_abs(x):
                return iteration
            raise Error("iterative refinement did not converge")
        for i in range(len(x)):
            x[i] += dx[i]
        # the correction is already at Float64 rounding level
        if size <= 1e-15 * max_abs(x):
            return iteration
        previous = size
    raise Error("iterative refinement did not converge")


def to_float32(a: List[Float64]) -> List[Float32]:
    var result = List[Float32](length=len(a), fill=0.0)
    for i in range(len(a)):
        result[i] = Float32(a[i])
    return result^


def max_error(x: List[Float64], expected: List[Float64]) -> Float64:
    var result = 0.0
    for i in range(len(x)):
        result = max(result, abs(x[i] - expected[i]))
    return result


def main() raises:
    var n = 5000
    var x = init_x(n)
    var a = init_a(n)
    var b = init_b(a, x)
    var a32 = to_float32(a)

    var ctx = DeviceContext()
    print("device:", ctx.device().get_name())
    var buffer = ctx.enqueue_create_buffer[DType.float32](n * n)
    ctx.synchronize()

    print("start solving ...")
    var start = perf_counter_ns()
    buffer.enqueue_copy_from(a32.unsafe_ptr())
    factorize(ctx, buffer, n, BLOCK)
    buffer.enqueue_copy_to(a32.unsafe_ptr())
    ctx.synchronize()
    var xx = solve_factored(a32, b)
    var first_error = max_error(xx, x)
    var iterations = refine(a, a32, b, xx)
    var end = perf_counter_ns()
    print("n=", n)
    print("duration -", Float64(end - start) / 1e6, "ms.")
    print("max error before refinement:", first_error)
    print("max error:", max_error(xx, x), "after", iterations, "iterations")
