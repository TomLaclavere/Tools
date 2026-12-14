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

## Hardware

<!-- TODO: fill in -->
- CPU:
- GPU:
- Versions: Python 3.10, NumPy 2.1, Numba 0.61, JAX 0.5

## Conclusions

<!-- TODO: summarise what you learned, e.g. -->
- Pure Python is ...x slower than NumPy for ...
- Numba wins when ...
- JAX GPU only pays off above ~... elements; JIT is mandatory.
- Warning: never time the **first** call of a Numba / JAX-jitted function: it includes compilation. Warm up first.

## Timing helpers

- [`minimal_time_decorator.py`](minimal_time_decorator.py): `@measure_time` prints and returns the execution time of a function.
- [`profile_decorator.py`](profile_decorator.py): `@profile` / `@profile("tag")` accumulates call counts and total time per tag; `get_profiling_stats()` returns the summary.

```python
from profile_decorator import profile, get_profiling_stats

@profile
def f(x): ...

f(1); f(2)
print(get_profiling_stats())
```
