# Python performance benchmarks

Comparison of execution time for the same computation written with:

- pure Python (loops)
- NumPy (vectorised)
- Numba (`@njit`)
- JAX on CPU and GPU, with and without `jax.jit`

How each framework works and how they compare: [Docs/frameworks.md](Docs/frameworks.md).

| Benchmark | Notebook(s) | Results |
|---|---|---|
| Sum of squares | `sum_of_squares/benchmark_sum_of_squares*.ipynb` | ![](sum_of_squares/Intel_Core_i7-13700F/sum_of_squares_benchmark_cpu_only.png) |
| Sine of an array | `sinus/benchmark_sinus*.ipynb` | ![](sinus/Intel_Core_i7-13700F/sinus_benchmark_CPU_only.png) |
| Matrix multiplication | `matrix_multiplication/benchmark_matrix_multiplication*.ipynb` | ![](matrix_multiplication/Intel_Core_i7-13700F/matrix_product_benchmark_CPU_only.png) |
| Linear regression (10^4 to 10^7 points) | `linear_regression/benchmark_reg_lin.ipynb` | ![](linear_regression/Intel_Core_i7-13700F/lin_reg_benchmark_10000000points.png) |

`*_CPU_only.ipynb` notebooks run without a GPU; the others need a CUDA-enabled JAX.
Notebook outputs are not stored in git: results are saved as PNG, interactive HTML (open the `.html` files in a browser)
and JSON (the times), in a folder named after the machine: `<benchmark>/<machine>/`. The machine name is `$MACHINE`,
by default the CPU model, e.g. `Intel_Core_i7-13700F` (to choose it, set it before starting Jupyter:
`MACHINE=my-laptop jupyter lab`); the results in git are in `Intel_Core_i7-13700F/`.
PNG export uses `kaleido`, which needs Chrome: if `write_image` fails, run `plotly_get_chrome` once.

All results below were regenerated on the same machine with the corrected notebooks (December 2026).

### Comparing machines

Run the notebooks on each machine (each gets its own folder; on a machine without a GPU, only the
`*_CPU_only.ipynb` ones), gather the `<benchmark>/<machine>/` folders in one repository, then run
`python compare_machines.py`. For each figure measured on two machines or more, it writes
`<benchmark>/<figure>_comparison.html/.png`: the median times side by side, one color per machine.

## Hardware

- CPU: Intel Core i7-13700F (16 cores / 24 threads), 32 GB RAM
- GPU: NVIDIA GeForce RTX 4070 Ti (12 GB), driver 620.85, CUDA 12
- Versions: Python 3.11, NumPy 2.4, Numba 0.68, JAX 0.10 (`jax[cuda12]`)

Second machine (CPU-only notebooks): Intel Core Ultra 5 325 laptop (4 P-cores + 4 low-power E-cores, 8 threads),
32 GB RAM, no NVIDIA GPU; Python 3.11, NumPy 2.4, Numba 0.68, JAX 0.10 (CPU).

## Results

Median times of the repeated calls, float64 everywhere. Pure Python is timed once.

CPU only (`*_CPU_only.ipynb`):

| Benchmark | Python | NumPy | Numba | JAX | JAX JIT |
|---|---|---|---|---|---|
| Sum of squares, 10^7 elements | 0.39 s | 11.7 ms | 4.8 ms | 5.3 ms | 0.90 ms |
| Sine, 10^8 elements | 8.0 s | 1.11 s | 1.15 s | 0.23 s | 0.23 s |
| Matrix product, 1000 x 1000 | 52 s | 4.5 ms | 0.48 s | 3.8 ms | 3.8 ms |

GPU (`benchmark_sum_of_squares.ipynb`, `benchmark_sinus.ipynb`, `benchmark_matrix_multiplication.ipynb`):

| Benchmark | NumPy | JAX CPU JIT | JAX GPU | JAX GPU JIT |
|---|---|---|---|---|
| Sum of squares, 10^7 elements | 11.5 ms | 0.92 ms | 0.75 ms | 0.26 ms |
| Sine, 10^7 elements | 110 ms | 24 ms | 0.84 ms | 1.0 ms |
| Matrix product, 1000 x 1000 | 4.4 ms | 3.8 ms (CPU-only run) | 3.8 ms | 3.8 ms |

Linear regression, gradient descent with 100 iterations (`benchmark_reg_lin.ipynb`, run with `N` = 10^4, 10^6, 10^7):

| Points | Python | NumPy | Numba | Numba parallel | JAX CPU | JAX GPU | JAX GPU JIT |
|---|---|---|---|---|---|---|---|
| 10^4 | 58 ms | 1.5 ms | 0.40 ms | 6.5 ms | 0.26 s | 0.32 s | 2.3 ms |
| 10^6 | 5.8 s | 0.25 s | 39 ms | 13 ms | 0.42 s | 0.31 s | 5.9 ms |
| 10^7 | 59 s | 3.4 s | 0.61 s | 0.20 s | 4.6 s | 0.44 s | 37 ms |

CPU only on the second machine, Intel Core Ultra 5 325 (December 15, 2026):

| Benchmark | Python | NumPy | Numba | JAX | JAX JIT |
|---|---|---|---|---|---|
| Sum of squares, 10^7 elements | 0.40 s | 11.3 ms | 5.5 ms | 14.0 ms | 0.99 ms |
| Sine, 10^8 elements | 8.3 s | 1.65 s | 2.20 s | 0.84 s | 0.84 s |
| Matrix product, 1000 x 1000 | 57 s | 17 ms | 0.78 s | 15 ms | 15 ms |

Compared with the i7-13700F ([`compare_machines.py`](compare_machines.py), median times side by side):

![](sum_of_squares/sum_of_squares_benchmark_cpu_only_comparison.png)
![](sinus/sinus_benchmark_CPU_only_comparison.png)
![](matrix_multiplication/matrix_product_benchmark_CPU_only_comparison.png)

- Code that runs on one core (pure Python, NumPy element-wise, Numba) is as fast to 1.9x slower on
  the laptop: the speed of one core and of the memory are close on both machines.
- Code that uses every core on compute-heavy work (JAX on the sine, the BLAS matrix product of NumPy
  and JAX) is 3.5x to 4x slower: 8 threads against 24.
- JAX JIT on the sum of squares is only 1.1x slower: this reduction reads 80 MB once, its speed is set
  by the memory bandwidth, which is close on both machines (as in the C++ benchmark).
- On the sine, Numba is slower than NumPy on the laptop (2.2 s against 1.65 s) while both are equal
  on the i7.

## Conclusions

- Pure Python loops are 7x (sine) to 10000x (matrix product) slower than NumPy: never loop over large arrays in Python.
- Numba is the simplest speed-up for an explicit loop: on the sum of squares it is 2.4x faster than NumPy, and 6x on the
  linear regression, because it does not allocate temporary arrays. On a simple element-wise function (sine) it is only
  as fast as NumPy.
- Do not rewrite with loops what a library already does: the naive Numba matrix product is 100x slower than `np.dot`,
  which calls an optimized BLAS.
- Numba `parallel=True` only pays off on large data: 3x faster than serial Numba at 10^6 and 10^7 points, but 16x slower
  at 10^4 points (thread start-up cost).
- JAX on CPU beats NumPy on element-wise work: 5x on the sine and 13x on the sum of squares with JIT (multithreaded,
  vectorized code; JIT also fuses `x ** 2` and the sum into one pass). For a single operation (sine) JIT changes nothing.
- On the GPU, JAX is 45x (sum of squares) to 130x (sine) faster than NumPy, and 90x on the linear regression at 10^7
  points with JIT.
- Without JIT, JAX pays a dispatch cost for every operation: the 100-iteration regression takes ~0.3 s on GPU whatever
  the size, slower than NumPy below 10^6 points. With `jit` + `fori_loop` the whole loop runs as one compiled kernel.
- The GPU does not help the matrix product here: in float64, the RTX 4070 Ti (a consumer GPU, FP64 at 1/64 of the FP32
  rate) is as fast as the CPU BLAS. Use float32 or a datacenter GPU for this kind of work.
- On small data (10^4 points) the GPU is slower than Numba on CPU: transfer and launch costs dominate.
- Compilation cost: the first Numba call takes 0.25 to 2 s, the first JAX JIT call 10 to 160 ms. It only pays off if
  the function is called many times or on large data.
- Warning: never time the **first** call of a Numba / JAX-jitted function: it includes compilation. Warm up first.

## Timing helpers

- [`benchmark_utils.py`](benchmark_utils.py): used by all notebooks. `benchmark` times the first call (includes compilation) separately from the median of repeated calls and waits for JAX results; `check_results` verifies that all implementations agree; `plot_results` saves the bar chart and the times in `<machine>/`.
- [`minimal_time_decorator.py`](minimal_time_decorator.py): `@measure_time` prints and returns the execution time of a function.
- [`profile_decorator.py`](profile_decorator.py): `@profile` / `@profile("tag")` accumulates call counts and total time per tag; `get_profiling_stats()` returns the summary.

```python
from profile_decorator import profile, get_profiling_stats

@profile
def f(x): ...

f(1); f(2)
print(get_profiling_stats())
```
