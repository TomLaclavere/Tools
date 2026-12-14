# CMB practical work (Centrale-Supélec, cosmology course)

| File | Description |
|---|---|
| `TD3.ipynb` / `TD3.py` | TD3 statement and solutions: theoretical $C_\ell$ with CAMB, effect of $\Omega_k$, $H_0$, $\Omega_b h^2$; HEALPix maps, beam & pixel window, Monte-Carlo noise bias and sample variance |
| `cmb_fit.py` | Simulate a noisy HEALPix TT map, bin its power spectrum and fit `omch2`, `ombh2`, `H0`, `As` with an `emcee` MCMC |
| `cmb_analysis.png`, `cmb_corner.png`, `cmb_walkers.png` | Outputs of `cmb_fit.py` (spectrum fit, posterior corner plot, walker chains) |

## Run

```bash
conda activate tools
python cmb_fit.py
```

Main settings (`NSIDE`, noise level, binning) are constants at the top of `cmb_fit.py`.

![Fit](cmb_analysis.png)
![Corner plot](cmb_corner.png)

> The TD statement is course material from the Centrale-Supélec ST4 cosmology course and belongs to its authors.
