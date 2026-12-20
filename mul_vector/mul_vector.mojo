from std.time import perf_counter_ns

comptime Float = Float64

def mul_vector(vector1: List[Float], vector2: List[Float]) -> Int:

    var length = len(vector1)
    var result: List[Float] = [Float(0.0) for _ in range(length)]

    print("Starting element-wise multiplication of ", length, " elements...")

    var start = perf_counter_ns()

    for i in range(length):
        result[i] = vector1[i] * vector2[i]
        
    var end = perf_counter_ns()
    
    # somehow the compiler optimizes away the computation if we don't use the result, so let's print the last element to prevent that
    print("Last element of the result: ", result[length - 1])
    print("Completed element-wise multiplication of ", len(result), " elements.")

    return end - start


def main():
    var n = 500_000_000
    var vector1: List[Float] = [Float(i) for i in range(n)]
    var vector2: List[Float] = [Float(i) for i in range(n)]

    var time_taken = mul_vector(vector1, vector2)

    print("Element-wise multiplication of" , n, "elements took time: ", Float64(time_taken) / 1e9, " seconds.")