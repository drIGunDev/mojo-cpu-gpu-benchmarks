import time

import numpy as np


def get_eye_matrix(n: int) -> np.ndarray:
    return np.eye(n, dtype=np.float32)


def mul_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b


if __name__ == "__main__":
    n: int = 10000
    a = get_eye_matrix(n)
    b = get_eye_matrix(n)
    print("start ...")
    start = time.perf_counter()
    c = mul_matrix(a, b)
    end = time.perf_counter()
    print("n =", n)
    print(f"A*B in {end - start:.6f} s.")
    print("check:", c[0, 0], c[-1, -1])
