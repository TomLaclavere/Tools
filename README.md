# Tools

Personal sandbox where I keep **tests, benchmarks and reusable snippets** developed along my work in physics / cosmology, or for personal projects.

> This is not a maintained library: code here is experimental, APIs may change without notice, and some scripts depend on data or hardware (GPU) that are not provided.

**Documentation:** https://tomlaclavere.github.io/Tools/

## Contents

| Folder | Description |
|---|---|
| [`src/python_tools/`](src/python_tools/) | Reusable snippets: 3D vector angles & rotations (`vector_tools.py`), Plotly/Matplotlib/GetDist plotting helpers (`plot_tools.py`), nested dicts and arrays to HDF5 (`hdf5dict.py`) |
| [`src/Benchmark/Benchmark_Python/`](src/Benchmark/Benchmark_Python/) | Speed comparisons of pure Python, NumPy, Numba and JAX (CPU / GPU, with and without JIT), plus timing & profiling decorators |
| [`src/Benchmark/Benchmark_Cpp/`](src/Benchmark/Benchmark_Cpp/) | Hadamard product in C++ with Google Benchmark: compiler optimisation levels, OpenMP, TBB, SYCL, StarPU and CUDA, compared with NumPy |
| [`src/Centrale/CMB/`](src/Centrale/CMB/) | CMB practical work for the Centrale-Supélec cosmology course: power spectra with CAMB/HEALPix and an MCMC fit (`emcee`) of the TT spectrum |
| [`sphinx_documentation/`](sphinx_documentation/) | Template showing how to build a Sphinx API documentation and deploy it automatically on GitHub Pages (example package: `mycosmo`) |

## Installation

```bash
git clone https://github.com/TomLaclavere/Tools.git
cd Tools
conda env create -f environment.yml
conda activate tools
```

The environment holds only the core packages. Folders that need more have a `requirements.txt`,
to install when needed:

```bash
pip install -r src/Benchmark/Benchmark_Python/requirements.txt  # Numba, JAX
pip install -r src/Centrale/CMB/requirements.txt                # HEALPix, CAMB, emcee...
pip install -r sphinx_documentation/requirements.txt            # Sphinx
pip install getdist                                             # only for plot_tools.triangle_plot
```

GPU benchmarks additionally require a CUDA-enabled JAX, see the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html):

```bash
pip install -U "jax[cuda12]"
```

## Usage

Snippets are meant to be copied or imported directly, e.g.:

```python
import sys
sys.path.append("src/python_tools")

from vector_tools import compute_angle

compute_angle([1, 0, 0], [0, 1, 0])  # -> pi / 2
```

Run a script:

```bash
cd src/Centrale/CMB && python cmb_fit.py   # figures are saved in the current folder
```

## Tests

```bash
python -m pytest src/python_tools/tests
cd sphinx_documentation && python -m pytest mycosmo/tests
```

## License

Released under the [MIT License](LICENSE).
