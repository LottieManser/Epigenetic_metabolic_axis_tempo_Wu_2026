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
Species values (Foxp1 peak to final pseudotime point, from the reference trajectories in minutes of pseudotime: mouse 5300 - 1400, ferret 23000 - 4250, human 66000 - 14000): mouse 2.7, ferret 13.0, human 36.1 days.

## Files

| File | What it does |
|---|---|
| `scripts/sims_and_peaks.py` | The ODE model, simulation runners and peak extraction (`run_simulation`, `extract_peaks`, `run_all_simulations`, `process_all_peaks`). |
| `fig_1a.py` | Fig 1a-c: pseudotime expression profiles of FOXP1, BRN2 and ZBTB20 and the reference expression trajectories. Needs the three files in `single_cell_data/`. |
| `fig2_b_c.py` | Fig 2b,c: example simulation of F, B and Z, and duration against protein half-life (static methylation). |
| `FigE.py` | Fig 2e: duration over protein half-life and methylation timescale (ln2/gamma), with the species measurements. Reads `sweep_data/`. |
| `swarm_F.py` | Fig 2f: duration against methylation timescale for Latin hypercube parameter sets, coloured by mean G. Simulates its own runs (fixed seed) and saves the parameter and output table and a settings file. |
| `supp_c.py` | Fig S3c: fit of the methylation rate gamma to the ChIP data (R0 fixed at 0.8). Reads `chip_data/` and writes `chip_summary.csv`. |
| `chip_data/` | H3K27me3 ChIP signal per library and peak for mouse, ferret and human. |
| `sweep_data/` | Parameters and peak times of the sweep behind Fig 2e. |
| `single_cell_data/` | Progenitor pseudotime expression tables (`mouse_progenitor_expression.txt`, `Ferret_progenitor_expression.txt`, `human_progenitor_expression.txt`). |

The scripts import `sims_and_peaks` from `scripts/`; run them from the repository root, for example `python swarm_F.py`.

## Requirements

Python 3 with `numpy`, `scipy`, `pandas`, `matplotlib` and `seaborn`.

    pip install numpy scipy pandas matplotlib seaborn

## Reproducing the figures

Run each script from the repository root. Figures are written to `plots/`, except `fig2_b_c.py` and `swarm_F.py`, which write to the repository root.

1. `fig2_b_c.py` needs no input data.
2. `swarm_F.py` needs no input data. It uses a fixed random seed and writes `fig1I_parameters_outputs.csv` and `fig1I_run_settings.json` (Source Data for Fig 2f).
3. `FigE.py` reads `sims_sweep_notebook_extended/`.
4. `supp_c.py` reads `chip_data/` and `single_cell_data/`.
5. `fig_1a.py` reads `single_cell_data/`.

## Units and definitions

- Rates in the sweeps are per hour; in `fig2_b_c.py` they are per day.
- Protein half-life is ln2 / b_F.
- Methylation timescale is ln2 / gamma everywhere (the half-life of the linearised decay).
- Ranges on the measured methylation timescales are +/- 1 SE of gamma, transformed to ln2 / gamma. They are not 95% limits.

## Citation

If you use this code, please cite the paper above.
