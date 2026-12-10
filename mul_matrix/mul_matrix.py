import time


def get_zero_matrix(n: int) -> list[list[float]]:
    matrix: list[list[float]] = [[0.0 for _ in range(n)] for _ in range(n)]
    return matrix


def get_eye_matrix(n: int) -> list[list[float]]:
    matrix: list[list[float]] = [[1.0 if i == j else 0.0 for i in range(n)] for j in range(n)]
    return matrix


def mul_matrix(a, b) -> list[list[float]]:
    n: int = len(a)
    result: list[list[float]] = get_zero_matrix(n)
    for i in range(n):
        for j in range(n):
            z: float = 0.0
            for k in range(n):
                z += a[i][k] * b[k][j]
            result[i][j] = z
    return result


if __name__ == "__main__":
    n: int = 1000
    a: list[list[float]] = get_eye_matrix(n)
    b: list[list[float]] = get_eye_matrix(n)
    start: float = time.time()
    print("start ...")
    _ = mul_matrix(a, b)
    end = time.time()
    print("n =", n)
    print(f"A*B in {(end - start):.2f} s.")
