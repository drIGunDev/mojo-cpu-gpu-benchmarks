import numpy as np
from data_provider import DataProvider

class Timer:
    def __init__(self):
        self.start_time = None

    def start(self):
        import datetime
        self.start_time = datetime.datetime.now()

    def duration(self):
        import datetime
        return (datetime.datetime.now() - self.start_time).total_seconds() * 1000

    def reset(self):
        self.start_time = None


def solve(A, B):
    import math
    n, m = A.shape
    p = B.shape[0]
    if n != m and n != p:
        raise Exception(f"matrix format error: A = {A.shape}, B = {B.shape}")

    # direct trace
    pivot_i = 0
    EPSILON = 1e-20
    while pivot_i < n:
        for i in range(pivot_i, n):
            pivot_a = A[i, pivot_i]
            if math.fabs(pivot_a) > EPSILON:
                for j in range(pivot_i, n):
                    A[i, j] /= pivot_a
                B[i] /= pivot_a
            else:
                if i == pivot_i:
                    raise Exception("singular matrix")
                A[i, pivot_i] = 0.0

        for i in range(pivot_i + 1, n):
            pivot_a = A[i, pivot_i]
            for j in range(pivot_i, n):
                if math.fabs(pivot_a) > EPSILON:
                    A[i, j] -= A[pivot_i, j]
            if math.fabs(pivot_a) > EPSILON:
                B[i] -= B[pivot_i]

        pivot_i += 1

    # back trace
    X = np.zeros((n,), dtype=float)
    for i in range(n - 1, -1, -1):
        summ = 0.0
        for j in range(i + 1, n):
            summ += A[i, j] * X[j]
        X[i] = B[i] - summ
    return X


if __name__ == '__main__':
    n = 5000
    data = DataProvider(n, domination = 2)

    A = data.init_A()
    X = data.init_X()
    B = DataProvider.init_B(A, X)

    DataProvider.pretty_print("A", A)
    DataProvider.pretty_print("X", X)
    DataProvider.pretty_print("B", B)

    t = Timer()
    print("start solving ...")
    t.start()
    XX = solve(A, B)
    print(f"duration - {t.duration(): 0.0f} ms.")
    DataProvider.pretty_print("solved X", XX)
