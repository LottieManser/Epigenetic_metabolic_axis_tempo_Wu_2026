import sys
sys.path.insert(0, 'scripts')   # folder containing sims_and_peaks.py
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator
import sims_and_peaks as sp

# ================= settings =================
files = {"Mouse":  "chip_data/mouse_chip_down.txt",
         "Ferret": "chip_data/ferret_chip_down.txt",
         "Human":  "chip_data/human_chip_down.txt"}
time_points = {"Mouse": [11, 12, 14], "Ferret": [25, 29, 34, 40], "Human": [28, 38, 45, 59]}   # days
LIB_COL = None          # name of the library/replicate column in the chip files (None = try to detect)
R0 = 0.8                # fixed, as in the paper
n_boot, n_draws, seed = 2000, 20000, 0
lit_half_life_h = {"Mouse": (7.8, 1.6), "Human": (19.3, 5.2)}          # mean, SD (hours), Rayon et al.
ref_lag_days = {"Mouse": 2.708, "Ferret": 13.021, "Human": 36.111}      # F-Z lags from the expression trajectories
G = {'G_0_1': 3, 'G_0_2': 2, 'G_1_0': 1, 'G_1_2': 3, 'G_2_0': 2}        # Fig 1H parameter table
rng = np.random.default_rng(seed)

# ================= 1. library-level data =================
def load_libraries(species):
    df = pd.read_csv(files[species], sep="\t")
    lib = LIB_COL
    if lib is None:
        cands = [c for c in df.columns if c.lower() in ('library', 'lib', 'sample', 'sample_id', 'replicate', 'rep', 'name')]
        if not cands:
            raise ValueError(f"Set LIB_COL: columns in {files[species]} are {list(df.columns)}")
        lib = cands[0]
    times = sorted(df["time"].unique())
    # for each timepoint: a list of arrays, one array of peak values per library
    return [[g["value"].to_numpy() for _, g in df[df["time"] == t].groupby(lib)] for t in times]

def model(t, g, R0=R0):
    return R0 / (R0 + (1 - R0) * np.exp(g * t))

def pooled_stats(libs_per_time):
    """Same summary as the paper's fit: mean and SD over all peak values at each timepoint."""
    vals = [np.concatenate(l) for l in libs_per_time]
    return np.array([v.mean() for v in vals]), np.array([v.std(ddof=1) for v in vals])

def fit_gamma(t, means, sds):
    scale = means[0] + sds[0]                      # normalise by first-stage mean + SD
    R, s = means / scale, np.maximum(sds / scale, 1e-6)
    f = lambda tt, g: model(tt, g)
    p, c = curve_fit(f, t - t[0], R, p0=[0.1], sigma=s, absolute_sigma=True, bounds=([0], [np.inf]), maxfev=5000)
    return p[0], np.sqrt(c[0, 0])

# ================= 2. bootstrap over libraries =================
rows, boot_halflife = [], {}
for sp_name in files:
    libs = load_libraries(sp_name)
    t = np.array(time_points[sp_name], float)
    ns = [len(l) for l in libs]
    g_obs, g_se = fit_gamma(t, *pooled_stats(libs))            # reproduces the paper's single fit
    gs = []
    for _ in range(n_boot):
        res = [[l[i] for i in rng.integers(0, len(l), len(l))] for l in libs]   # resample libraries within each timepoint
        try:
            gs.append(fit_gamma(t, *pooled_stats(res))[0])     # whole pipeline re-run on the resampled libraries
        except RuntimeError:
            pass
    gs = np.array(gs)
    hl = np.log(2) / gs[gs > 0]
    boot_halflife[sp_name] = hl
    lo, med, hi = np.percentile(hl, [2.5, 50, 97.5])
    rows.append({"Species": sp_name, "libraries per timepoint": ns, "gamma (paper fit)": g_obs, "gamma SE": g_se,
                 "ln2/gamma (fit)": np.log(2) / g_obs, "boot median": med, "boot 2.5%": lo, "boot 97.5%": hi,
                 "n boot ok": len(gs)})
chip = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(chip.round(3).to_string(index=False))
chip.to_csv("chip_bootstrap_summary.csv", index=False)
pd.DataFrame({k: pd.Series(v) for k, v in boot_halflife.items()}).to_csv("chip_bootstrap_halflives.csv", index=False)

# ================= 3. duration grid from the model (dynamic, Fig 1H parameters) =================
tend, npts = 8000, 8000                       # hours
hl_grid   = np.logspace(np.log10(0.1), np.log10(2.5), 35)     # protein half-life, days
meth_grid = np.logspace(np.log10(0.1), np.log10(12), 35)      # ln2/gamma, days

def duration_days(hl, meth):
    d1 = np.log(2) / (hl * 24)
    P = {**G, 'n': 2, 'd_1': d1, 'd_2': d1, 'd_3': d1, 'gamma': np.log(2) / (meth * 24)}
    tt = np.linspace(0, tend, npts)
    s = solve_ivp(sp.corticogenesis_protein_normed, (0, tend), [1, .1, .1, .5, 0, 0], t_eval=tt, method='LSODA', args=(P, 'dynamic'))
    df = pd.DataFrame({'time': tt, 'F': s.y[3], 'B': s.y[4], 'Z': s.y[5]})
    pk = sp.extract_peaks(df)
    if not (pk['F_peak_time'] < pk['B_peak_time'] < pk['Z_peak_time']) or pk['Z_peak_time'] > 0.9 * tend:
        return np.nan
    return (pk['Z_peak_time'] - pk['F_peak_time']) / 24

Zgrid = np.array([[duration_days(h, m) for m in meth_grid] for h in hl_grid])
interp = RegularGridInterpolator((np.log(hl_grid), np.log(meth_grid)), np.log(Zgrid), bounds_error=False, fill_value=np.nan)

# ================= 4. propagate: literature half-life x bootstrap methylation half-life =================
out = []
sims = {}
for sp_name, (mu, sd) in lit_half_life_h.items():
    hl_d = rng.normal(mu, sd, n_draws) / 24
    hl_d = np.where(hl_d > 0.02, hl_d, np.nan)                                 # keep positive half-lives
    meth = rng.choice(boot_halflife[sp_name], n_draws, replace=True)
    z = np.exp(interp(np.column_stack([np.log(hl_d), np.log(meth)])))
    sims[sp_name] = z
    ok = np.isfinite(z)
    lo, med, hi = np.nanpercentile(z, [2.5, 50, 97.5])
    out.append({"Species": sp_name, "median F-Z (days)": med, "2.5%": lo, "97.5%": hi,
                "reference F-Z (days)": ref_lag_days[sp_name],
                "reference inside 95% range": bool(lo <= ref_lag_days[sp_name] <= hi),
                "share of draws above reference": float(np.mean(z[ok] > ref_lag_days[sp_name])),
                "draws outside grid": int((~ok).sum())})
pred = pd.DataFrame(out)
print(pred.round(3).to_string(index=False))
pred.to_csv("model_vs_observed_bootstrap.csv", index=False)

m, h = sims["Mouse"], sims["Human"]
ok = np.isfinite(m) & np.isfinite(h)
print("Human/mouse predicted F-Z ratio: median %.1f (95%% range %.1f to %.1f); reference %.1f"
      % (*np.percentile(h[ok] / m[ok], [50, 2.5, 97.5]), ref_lag_days["Human"] / ref_lag_days["Mouse"]))
hm = boot_halflife
n = min(len(hm["Mouse"]), len(hm["Ferret"]), len(hm["Human"]))
order = (hm["Mouse"][:n] < hm["Ferret"][:n]) & (hm["Ferret"][:n] < hm["Human"][:n])
print("Probability mouse < ferret < human in the bootstrap (timescales): %.3f" % order.mean())

# ================= 5. figure =================
fig, ax = plt.subplots(1, 2, figsize=(9, 3.5), dpi=150)
for i, sp_name in enumerate(["Mouse", "Ferret", "Human"]):
    v = boot_halflife[sp_name]
    ax[0].violinplot(v, positions=[i], showextrema=False)
    lo, med, hi = np.percentile(v, [2.5, 50, 97.5])
    ax[0].errorbar(i, med, yerr=[[med - lo], [hi - med]], fmt='ok', capsize=4)
ax[0].set_xticks(range(3)); ax[0].set_xticklabels(["Mouse", "Ferret", "Human"])
ax[0].set_ylabel("Methylation timescale ln2/γ (days)"); ax[0].set_yscale("log")
ax[0].set_title("Library bootstrap (median, 95% range)")
for i, sp_name in enumerate(["Mouse", "Human"]):
    z = sims[sp_name][np.isfinite(sims[sp_name])]
    ax[1].violinplot(z, positions=[i], showextrema=False)
    lo, med, hi = np.percentile(z, [2.5, 50, 97.5])
    ax[1].errorbar(i, med, yerr=[[med - lo], [hi - med]], fmt='ok', capsize=4)
    ax[1].hlines(ref_lag_days[sp_name], i - 0.3, i + 0.3, color='tab:red', lw=2)
ax[1].set_xticks(range(2)); ax[1].set_xticklabels(["Mouse", "Human"])
ax[1].set_ylabel("Predicted F-Z interval (days)"); ax[1].set_yscale("log")
ax[1].set_title("Propagated (red = reference)")
plt.tight_layout(); fig.savefig("chip_bootstrap_uncertainty.png"); plt.show()
