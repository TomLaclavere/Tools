# Python performance benchmarks

Comparison of execution time for the same computation written with:

- pure Python (loops)
- NumPy (vectorised)
- Numba (`@njit`)
- JAX on CPU and GPU, with and without `jax.jit`

| Benchmark | Notebook(s) | Results |
|---|---|---|
| Sum of squares | `sum_of_squares/benchmark_sum_of_squares*.ipynb` | ![](sum_of_squares/sum_of_squares_benchmark_cpu_only.png) |
| Sine of an array | `sinus/benchmark_sinus*.ipynb` | ![](sinus/sinus_benchmark_CPU_only.png) |
| Matrix multiplication | `matrix_multiplication/benchmark_matrix_multiplication*.ipynb` | ![](matrix_multiplication/matrix_product_benchmark_CPU_only.png) |
| Linear regression (10^4 to 10^7 points) | `linear_regression/benchmark_reg_lin.ipynb` | ![](linear_regression/lin_reg_benchmark_10000000points.png) |

`*_CPU_only.ipynb` notebooks run without a GPU; the others need a CUDA-enabled JAX.
Notebook outputs are not stored in git: results are saved as PNG and interactive HTML (open the `.html` files in a browser).
PNG export uses `kaleido`, which needs Chrome: if `write_image` fails, run `plotly_get_chrome` once.

**Status of the results:** the CPU-only results were regenerated with the corrected notebooks.
The GPU results (`*_perso`, `*_GPU_only`, `lin_reg_*`) still come from the previous, buggy version of the notebooks
and must be regenerated on a machine with a GPU.

## Hardware

CPU-only results:
- CPU: Intel Core Ultra 5 325 (8 threads), 30 GB RAM
- Versions: Python 3.14, NumPy 2.5, Numba 0.68, JAX 0.12 (CPU)

GPU results:
<!-- TODO: fill in when the GPU notebooks are re-run -->
- GPU:
- Versions:

## Conclusions

From the CPU-only results (median times, float64 everywhere):

| Benchmark | Python | NumPy | Numba | JAX | JAX JIT |
|---|---|---|---|---|---|
| Sum of squares, 10^7 elements | 0.39 s | 12.6 ms | 5.8 ms | 14 ms | 0.84 ms |
| Sine, 10^8 elements | 7.8 s | 1.44 s | 1.60 s | 0.14 s | 0.14 s |
| Matrix product, 1000 x 1000 | 57 s | 9.0 ms | 0.58 s | 9.2 ms | 9.2 ms |

- Pure Python loops are 5x (sine) to 6000x (matrix product) slower than NumPy: never loop over large arrays in Python.
- Numba is the simplest speed-up for an explicit loop: on the sum of squares it is 2x faster than NumPy, because it does not
  allocate the temporary array `x ** 2`. On a simple element-wise function (sine) it is only as fast as NumPy.
- Do not rewrite with loops what a library already does: the naive Numba matrix product is 65x slower than `np.dot`,
  which calls an optimized BLAS.
- JAX on CPU is the fastest here: 10x faster than NumPy on the sine and 15x on the sum of squares with JIT
  (multithreaded, vectorized code; JIT also fuses `x ** 2` and the sum into one pass). JIT matters when the function
  chains several operations: for a single operation (sine) JAX with and without JIT are equal.
- For the matrix product NumPy and JAX are equal: both call an optimized BLAS.
- Compilation cost: the first Numba call takes 0.2 to 0.9 s, a few ms for JAX JIT. It only pays off if the function is
  called many times or on large data.
- Warning: never time the **first** call of a Numba / JAX-jitted function: it includes compilation. Warm up first.
- GPU: <!-- TODO: fill in when the GPU notebooks are re-run --> to be completed with the corrected GPU notebooks.

## Timing helpers

- [`benchmark_utils.py`](benchmark_utils.py): used by all notebooks. `benchmark` times the first call (includes compilation) separately from the median of repeated calls and waits for JAX results; `check_results` verifies that all implementations agree; `plot_results` saves the bar chart.
- [`minimal_time_decorator.py`](minimal_time_decorator.py): `@measure_time` prints and returns the execution time of a function.
- [`profile_decorator.py`](profile_decorator.py): `@profile` / `@profile("tag")` accumulates call counts and total time per tag; `get_profiling_stats()` returns the summary.

```python
from profile_decorator import profile, get_profiling_stats

@profile
def f(x): ...

f(1); f(2)
print(get_profiling_stats())
```
