# Performance Test: Mojo vs. Python vs. NumPy

A speed comparison of numerical computations on CPU and GPU, using three tasks:

1. **Solving a linear system** `A·x = b` by Gaussian elimination, n = 5000.
2. **Matrix multiplication** `A·B`, n = 1000 and n = 10,000.
3. **Element-wise vector multiplication** `c[i] = a[i]·b[i]`, n = 500,000,000.

## Test environment

| | |
|---|---|
| Processor | Apple M4 Pro, 10 performance + 4 efficiency cores |
| Memory | 48 GB |
| Mojo / MAX | 1.2.0 / 26.7.0 |
| Python / NumPy | 3.14.10 / 2.5.5 |
| Platform | `osx-arm64` |

The linear system and matrix results are taken from [`stat/stat_lin_solve.xlsx`](stat/stat_lin_solve.xlsx) and [`stat/stat_mul_matrix.xlsx`](stat/stat_mul_matrix.xlsx). The vector results were measured separately.

## Summary

- **The same algorithm** runs faster in Mojo than in pure Python: about **105 times** for the linear system and **17 times** for matrix multiplication.
- **Optimizing the algorithm** (SIMD, blocking, threads) adds another one to two orders of magnitude.
- **NumPy remains a very strong competitor**: on the general linear system and on matrix multiplication it is faster than the best Mojo versions, on both CPU and GPU.
- **Element-wise vector multiplication** is where parallel Mojo beats NumPy (about **3 times**), but memory speed limits the gain from threads.
- **The GPU** computes in `Float32` only. When solving the linear system, `Float64` accuracy is restored by iterative refinement.

## 1. Solving a linear system, n = 5000

The matrix is square and diagonally dominant. The exact solution is known in advance: `x[i] = i`. "Error" is the maximum deviation from it.

### Non-symmetric algorithms (general case)

| `pixi` task | Device | Time | Speedup vs. Python | Speedup vs. `solve_mojo` | Error |
|---|---|---:|---:|---:|---:|
| `solve_python` | CPU, 1 thread | 9229 s (≈ 2 h 34 min) | 1× | — | 2.4e-10 |
| `solve_mojo` | CPU, 1 thread | 88.1 s | 105× | 1× | 2.3e-10 |
| `solve_mojo_parallel` | CPU, threads + SIMD | 547 ms | 16,900× | 161× | 2.4e-10 |
| `solve_mojo_gpu` | GPU | 368 ms | 25,100× | 239× | 1.2e-2 |
| `solve_mojo_gpu_conv` | GPU + refinement | 419 ms | 22,000× | 210× | 2.2e-10 |
| `solve_python_numpy` ¹ | CPU | **278 ms** | 33,200× | 317× | — |

### Symmetric algorithms

These exploit the symmetry of the matrix and compute only half of the elements, so they **cannot be compared directly** with the versions above.

| `pixi` task | Device | Time | Speedup vs. Python | Speedup vs. `solve_mojo` | Error |
|---|---|---:|---:|---:|---:|
| `solve_mojo_parallel_sym` | CPU, threads + SIMD | 318 ms | 29,100× | 277× | 2.4e-10 |
| `solve_mojo_gpu_sym` | GPU | **218 ms** | 42,400× | 405× | 1.2e-2 |
| `solve_mojo_gpu_sym_conv` | GPU + refinement | 232 ms | 39,900× | 381× | 2.2e-10 |

¹ `lin_solv_numpy.py` builds the matrix with `domination = 5` (the default value), while the other programs use `domination = 2`. This does not affect the amount of computation, but the matrix is different.

### What each version does

| File in `lin_solve/` | Algorithm |
|---|---|
| `lin_solv.py` | Gaussian elimination in pure Python loops |
| `lin_solv.mojo` | The same algorithm ported to Mojo |
| `lin_solv_parallel*.mojo` | Blocked elimination, SIMD, rows processed in parallel |
| `lin_solv_gpu*.mojo` | Matrix factorization on the GPU in `Float32`, triangular systems solved on the CPU |
| `lin_solv_gpu*_conv.mojo` | The same plus iterative refinement: the residual is computed in `Float64` (4 iterations) |
| `lin_solv_numpy.py` | `np.linalg.solve` (LAPACK, with pivoting) |

The Mojo `parallel` and `gpu` versions **do no pivot search and no row swaps**. This is valid only because diagonal dominance guarantees non-zero pivots. The symmetric versions require a symmetric positive definite matrix.

## 2. Matrix multiplication

The inputs are identity matrices. This does not affect the running time of a dense algorithm.

### n = 1000

| `pixi` task | Description | Type | Time | Speedup vs. Python |
|---|---|---|---:|---:|
| `mul_matrix_python` | Triple loop, nested lists | `Float64` | 30.53 s | 1× |
| `mul_matrix_mojo` | The same algorithm in Mojo | `Float64` | 1.79 s | 17× |
| `mul_matrix_mojo_fast` | Flat buffer, i-k-j order, SIMD | `Float32` | **0.060 s** | 510× |

### n = 10,000

| `pixi` task | Description | Device | Time | Speedup vs. `mul_matrix_mojo_fast` |
|---|---|---|---:|---:|
| `mul_matrix_mojo_fast` | SIMD | CPU, 1 thread | 61.69 s | 1× |
| `mul_matrix_mojo_parallel` ² | Threads, no explicit SIMD | CPU, 10 threads | 38.6 s | 1.6× |
| `mul_matrix_mojo_fast_parallel` | SIMD + threads | CPU | 8.70 s | 7.1× |
| `mul_matrix_mojo_gpu` | 16×16 tiles | GPU | 2.79 s | 22× |
| `mul_matrix_python_numpy` | `a @ b` | CPU | **1.93 s** | 32× |

All versions at n = 10,000 compute in `Float32`.

² Measured separately from the other rows, in a single run. In the same session `mul_matrix_mojo_fast_parallel` took 11.6 s, so SIMD made it about 3.3 times faster.

### Thread scaling, `mul_matrix_mojo_parallel`, n = 10,000

The number of threads is set by `num_threads` in `main()`. Each thread gets an equal block of rows.

| Threads | Time | Speedup vs. 1 thread |
|---:|---:|---:|
| 1 | 250.3 s | 1× |
| 4 | 92.5 s | 2.7× |
| 10 | 38.6 s | 6.5× |
| 14 | 59.4 s | 4.2× |

14 threads are slower than 10, probably because the blocks are equal and all threads have to wait for those running on the slower efficiency cores.

### Thread scaling, `mul_matrix_mojo_fast_parallel` (SIMD), n = 10,000

Each time is the average of 2 runs. These runs were made separately from the main table, which explains why 10 threads take 10.4 s here and 8.70 s there.

| Threads | Time | Speedup vs. 1 thread |
|---:|---:|---:|
| 1 | 65.2 s | 1× |
| 2 | 33.2 s | 2.0× |
| 4 | 17.8 s | 3.7× |
| 6 | 13.8 s | 4.7× |
| 8 | 11.6 s | 5.6× |
| 10 | **10.4 s** | **6.3×** |
| 12 | 14.5 s | 4.5× |
| 14 | 12.6 s | 5.2× |

The best result is with 10 threads, the number of performance cores. Above that, the slower efficiency cores take part and the total time grows.

## 3. Element-wise vector multiplication, n = 500,000,000

All versions compute in `Float64`. The times are medians of 5 runs.

| `pixi` task | Description | Threads | Time | Speedup vs. `mul_vector_mojo` |
|---|---|---:|---:|---:|
| `mul_vector_mojo` | Plain loop over `List` | 1 | 0.784 s | 1× |
| `mul_vector_python_numpy` | `np.multiply` into a preallocated array | 1 | 0.245 s | 3.2× |
| `mul_vector_mojo_parallel` | Loop over pointers, threads | 10 | **0.084 s** | 9.3× |
| `mul_vector_mojo_fast` | Explicit SIMD, threads | 10 | 0.088 s | 8.9× |

With `num_threads = 1`, `mul_vector_mojo_parallel` takes about 0.21–0.28 s, so 10 threads are only about 3 times faster than one. This is expected: each element needs very little computation, and the speed of memory becomes the limit.

For the same reason `mul_vector_mojo_fast`, with explicit SIMD, is no faster than `mul_vector_mojo_parallel` at 10 threads: the difference between them is within the spread between runs.

The pure Python version (`mul_vector_python`) was not measured: its three lists of 500 million elements need about as much memory as the machine has, or more.

## How to run

You need [pixi](https://pixi.sh) and a Mac with Apple Silicon. The GPU versions also need the Metal Toolchain:

```bash
xcodebuild -downloadComponent MetalToolchain
```

Install the dependencies and run:

```bash
pixi install
pixi run solve_mojo_parallel
pixi run mul_matrix_mojo_gpu
```

The full list of tasks is in [`pixi.toml`](pixi.toml). The problem size `n` is set in the code of each program. Currently `mul_matrix_python`, `mul_matrix_mojo` and `mul_matrix_mojo_fast` are set to n = 1000, and the other multiplication tasks to n = 10,000.

> **Warning:** `solve_python` takes about two and a half hours at n = 5000.

## How to read the results

- These are measurements from a single machine. Ratios will differ on other hardware.
- Solve and multiplication times do not include data preparation. GPU times include copying data to the GPU and back.
- The speedup of `parallel` and `gpu` over `solve_mojo` and Python comes not only from the language and the device, but also from a different algorithm.
