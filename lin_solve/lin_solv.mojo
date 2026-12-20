from std.time import perf_counter_ns

# Solves the linear system A * X = B by Gaussian elimination.
# Mojo port of lin_solv.py and data_provider.py.
# The n*n matrix is stored in a flat buffer: element (i, j) = A[i * n + j]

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


# Note: the contents of a and b are modified while solving
def solve(mut a: List[Float], mut b: List[Float]) raises -> List[Float]:
    var n = len(b)
    if len(a) != n * n:
        raise Error("matrix format error")

    # forward elimination
    for pivot_i in range(n):
        # normalize all remaining rows by their pivot column element
        for i in range(pivot_i, n):
            var pivot_a = a[i * n + pivot_i]
            if abs(pivot_a) > EPSILON:
                for j in range(pivot_i, n):
                    a[i * n + j] /= pivot_a
                b[i] /= pivot_a
            else:
                if i == pivot_i:
                    raise Error("singular matrix")
                a[i * n + pivot_i] = 0.0

        # subtract the pivot row from the rows below
        for i in range(pivot_i + 1, n):
            if abs(a[i * n + pivot_i]) > EPSILON:
                for j in range(pivot_i, n):
                    a[i * n + j] -= a[pivot_i * n + j]
                b[i] -= b[pivot_i]

    # back substitution
    var x = List[Float](length=n, fill=0.0)
    for i in range(n - 1, -1, -1):
        var total = Float(0.0)
        for j in range(i + 1, n):
            total += a[i * n + j] * x[j]
        x[i] = b[i] - total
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
