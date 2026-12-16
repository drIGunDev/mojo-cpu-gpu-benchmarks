import time
import numpy as np

def mul_vector(vector1, vector2, result):

    print(f"Starting element-wise multiplication of {len(vector1)} elements...")

    start = time.perf_counter()

    np.multiply(vector1, vector2, out=result)

    end = time.perf_counter()

    print("Last element of the result: ", result[-1])
    print(f"Completed element-wise multiplication of {len(result)} elements.")

    return end - start


if __name__ == "__main__":
    n = 500_000_000
    vector1 = np.arange(n, dtype=np.float64)
    vector2 = np.arange(n, dtype=np.float64)
    # np.full writes every element, so the memory is mapped before the timing starts
    result = np.full(n, 0.0)

    time_taken = mul_vector(vector1, vector2, result)

    print(f"Element-wise multiplication of {n} elements took time: {time_taken:.4f} seconds")
