# Epigenetic-metabolic axis in the temporal scaling of cortical neurogenesis: model code

Code for the mathematical model and simulation figures in Wu, Manser et al. (2025),
"Epigenetic-metabolic axis in the temporal scaling of mammalian cortical neurogenesis across species" (bioRxiv).

## The model

Three genes, F (Foxp1), B (Brn2) and Z (Zbtb20), with protein levels p_i:

    dp_i/dt = b_i (w_i * pi_i - p_i),    w_i = prod_j 1 / (1 + (G_ij p_j)^n)

- F and B repress each other, F and Z repress each other, and Z represses B.
- Methylation pi_i is either fixed at 1 (`static`) or follows `dpi/dt = gamma * pi * (1 - pi)` (`dynamic`).
- A third option, `feedback`, is in the code but is not used for any figure.
- Hill coefficient n = 2. Initial protein levels are (0.5, 0, 0). For dynamic runs, pi starts at (1, 0.1, 0.1).

**Genetic program duration** is the time from the F peak to the time Z first reaches 90% of its maximum.
Species values (Foxp1 peak to final pseudotime point): mouse 2.7, ferret 13.0, human 36.1 days.

## Files

| File | What it does |
|---|---|
| `sims_and_peaks.py` | The ODE model, simulation runners and peak extraction (`run_simulation`, `extract_peaks`, `run_all_simulations`, `process_all_peaks`). |
| `fig_1a.ipynb` | Fig 1A. |
| `fig2_b_c.ipynb` | Example simulation of F, B and Z, and duration against protein half-life (static methylation; panels b and c of the model figure, Fig 1E and 1F in the supplementary). |
| `FigE.ipynb` | Duration over protein half-life and methylation timescale, with the species measurements (panel e, Fig 1H). |
| `swarm.ipynb` | Duration against methylation timescale for Latin hypercube parameter sets, coloured by mean G (panel f, Fig 1I). |
| `supp_c.ipynb` | Fit of the methylation rate gamma to the ChIP data, R0 fixed at 0.8 (Fig S3C). |
| `chip_summary.csv` | Mean, SD, lower and upper ChIP signal per species and timepoint, used by `supp_c.ipynb`. |

The notebooks import `sims_and_peaks`, so keep `sims_and_peaks.py` in the same folder or add its folder to `sys.path`.

## Requirements

Python 3 with `numpy`, `scipy`, `pandas`, `matplotlib`, `seaborn` and `jupyter`.

    pip install numpy scipy pandas matplotlib seaborn jupyter

## Reproducing the figures

1. `fig2_b_c.ipynb` needs no input data.
2. `FigE.ipynb` and `swarm.ipynb` run on sweep folders (`parameters.csv`, `shared_parameters.csv`, `peak_df.csv`).
   Generate a folder with `run_all_simulations` then `process_all_peaks` in `sims_and_peaks.py`.
   The sweep folders are not stored in this repository because of their size.
   The sweep used for the revisions is `sims_sweep_notebook_extended`.
3. `supp_c.ipynb` runs from `chip_summary.csv`, which is in this repository.

Figures are written to `plots/`.

## Units and definitions

- Rates in `sims_and_peaks.py` runs are per hour for the sweeps, per day in `fig1E_F_cell.py`.
- Protein half-life is ln2 / b_F.
- Methylation timescale is ln2 / gamma in Fig 1H and Fig S3C. In `fig1I_swarm_cell.py` it is 1 / gamma.

## Citation

If you use this code, please cite the paper above.
