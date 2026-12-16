import time

def mul_vector(vector1, vector2, result):
    length = len(vector1)

    print(f"Starting element-wise multiplication of {length} elements...")

    start = time.time()

    for i in range(length):
        result[i] = vector1[i] * vector2[i]
        
    end = time.time()

    print(f"Completed element-wise multiplication of {length} elements.")

    return end - start


if __name__ == "__main__":
    n = 500_000_000
    vector1 = [i*1.0 for i in range(n)]
    vector2 = [i*1.0 for i in range(n)]
    result = [0.0 for _ in range(n)]

    time_taken = mul_vector(vector1, vector2, result)

    print(f"Element-wise multiplication of {n} elements took time: {time_taken:.2f} seconds")