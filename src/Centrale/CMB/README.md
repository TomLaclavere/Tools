# CMB practical work (Centrale-Supélec, cosmology course)

| File | Description |
|---|---|
| `cmb_fit.py` | Simulate a noisy HEALPix TT map, bin its power spectrum and fit `omch2`, `ombh2`, `H0`, `As` with an `emcee` MCMC |
| `cmb_analysis.png`, `cmb_corner.png`, `cmb_walkers.png` | Outputs of `cmb_fit.py` (spectrum fit, posterior corner plot, walker chains) |

## Run

```bash
conda activate tools
pip install -r requirements.txt
python cmb_fit.py
```

Main settings (`NSIDE`, noise level, binning) are constants at the top of `cmb_fit.py`.

![Fit](cmb_analysis.png)
![Corner plot](cmb_corner.png)
