# Performance Test: Mojo vs. Python vs. NumPy

A speed comparison of numerical computations on CPU and GPU, using two tasks:

1. **Solving a linear system** `A·x = b` by Gaussian elimination, n = 5000.
2. **Matrix multiplication** `A·B`, n = 1000 and n = 10,000.

## Test environment

| | |
|---|---|
| Processor | Apple M4 Pro, 10 performance + 4 efficiency cores |
| Memory | 48 GB |
| Mojo / MAX | 1.2.0 / 26.7.0 |
| Python / NumPy | 3.14.10 / 2.5.5 |
| Platform | `osx-arm64` |

The results are taken from [`stat/stat_lin_solve.xlsx`](stat/stat_lin_solve.xlsx) and [`stat/stat_mul_matrix.xlsx`](stat/stat_mul_matrix.xlsx).

## Summary

- **The same algorithm** runs faster in Mojo than in pure Python: about **105 times** for the linear system and **17 times** for matrix multiplication.
- **Optimizing the algorithm** (SIMD, blocking, threads) adds another one to two orders of magnitude.
- **NumPy remains a very strong competitor**: on general problems it is faster than the best Mojo versions, on both CPU and GPU.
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
| `mul_python` | Triple loop, nested lists | `Float64` | 30.53 s | 1× |
| `mul_mojo` | The same algorithm in Mojo | `Float64` | 1.79 s | 17× |
| `mul_mojo_fast` | Flat buffer, i-k-j order, SIMD | `Float32` | **0.060 s** | 510× |

### n = 10,000

| `pixi` task | Description | Device | Time | Speedup vs. `mul_mojo_fast` |
|---|---|---|---:|---:|
| `mul_mojo_fast` | SIMD | CPU, 1 thread | 61.69 s | 1× |
| `mul_mojo_parallel` | SIMD + threads | CPU | 8.70 s | 7.1× |
| `mul_mojo_gpu` | 16×16 tiles | GPU | 2.79 s | 22× |
| `mul_python_numpy` | `a @ b` | CPU | **1.93 s** | 32× |

All versions at n = 10,000 compute in `Float32`.

## How to run

You need [pixi](https://pixi.sh) and a Mac with Apple Silicon. The GPU versions also need the Metal Toolchain:

```bash
xcodebuild -downloadComponent MetalToolchain
```

Install the dependencies and run:

```bash
pixi install
pixi run solve_mojo_parallel
pixi run mul_mojo_gpu
```

The full list of tasks is in [`pixi.toml`](pixi.toml). The problem size `n` is set in the code of each program. Currently `mul_python`, `mul_mojo` and `mul_mojo_fast` are set to n = 1000, and the other multiplication tasks to n = 10,000.

> **Warning:** `solve_python` takes about two and a half hours at n = 5000.

## How to read the results

- These are measurements from a single machine. Ratios will differ on other hardware.
- Solve and multiplication times do not include data preparation. GPU times include copying data to the GPU and back.
- The speedup of `parallel` and `gpu` over `solve_mojo` and Python comes not only from the language and the device, but also from a different algorithm.
