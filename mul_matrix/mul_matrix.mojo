from std.python import Python

comptime Float = Float64

def get_zero_matrix(n: Int) -> List[List[Float]]:
    var matrix: List[List[Float]] = [[Float(0.0) for _ in range(n)] for _ in range(n)]
    return matrix^


def get_eye_matrix(n: Int) -> List[List[Float]]:
    var matrix: List[List[Float]] = [[Float(1.0) if i == j else 0.0 for i in range(n)] for j in range(n)]
    return matrix^


def mul_matrix(a: List[List[Float]], b: List[List[Float]]) ->List[List[Float]]:
    var n: Int = len(a)
    var result: List[List[Float]] = get_zero_matrix(n)
    for i in range(n):
        for j in range(n):
            var z: Float = Float(0.0)
            for k in range(n):
                z += a[i][k] * b[k][j]
            result[i][j] = z
    return result^

def main() raises:
    var time = Python.import_module("time")
    var n: Int = 1000
    var a: List[List[Float]] = get_eye_matrix(n)
    var b: List[List[Float]] = get_eye_matrix(n)
    var start: Float64 = Float64(py=time.time())
    print("start ...")
    _ = mul_matrix(a, b)
    var end: Float64 = Float64(py=time.time())
    var diff: Float64 = end - start
    print("n =", n)
    print("A*B in", diff, "s.")