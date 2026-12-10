import numpy as np

IS_DEBUG_ON = False

class DataProvider:
    def __init__(self, n, domination = 5):
        self.n = n
        self.domination = domination

    def init_A(self):
        def base(i, j, n):
            MAX = n * 10.
            if 0 <= j < i:
                return j / i * MAX
            else:
                return (n - j) / (n - i) * MAX

        A = np.zeros((self.n, self.n), dtype=float)
        for i in range(0, self.n):
            s = 0
            for j in range(0, self.n):
                A[i, j] = base(i, j, self.n) + base(j, i, self.n)
                if j != i:
                    s += base(i, j, self.n) + base(j, i, self.n)
            A[i, i] = s * self.domination
        return A

    def init_X(self):
        return np.array([i for i in range(0, self.n)], dtype=float)

    @staticmethod
    def init_B(A, X):
        return A @ X

    @staticmethod
    def pretty_print(message, A):
        if not IS_DEBUG_ON:
            return
        print(message)
        dim = np.ndim(A)
        value_format = "6.2f"
        if dim == 1:
            n = A.shape[0]
            print("[", end='')
            for i in range(0, n):
                print(f"{A[i]:{value_format}} ", end='')
            print("]")
        elif dim == 2:
            n, m = A.shape
            print("[", end='')
            for i in range(0, n):
                for j in range(0, m):
                    print(f"{A[i, j]:{value_format}} ", end='')
                print("")
            print("]")
