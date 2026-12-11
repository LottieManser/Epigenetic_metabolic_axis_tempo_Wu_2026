# %%
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

os.makedirs('plots', exist_ok=True)

# ---------------- 1. summarise the ChIP replicates (your code) ----------------
files = {
    "Mouse":  "chip_data/mouse_chip_down.txt",
    "Ferret": "chip_data/ferret_chip_down.txt",
    "Human":  "chip_data/human_chip_down.txt",
}
time_points = {"Mouse": [11, 12, 14], "Ferret": [25, 29, 34, 40], "Human": [28, 38, 45, 59]}   # days

rows = []
for species, filename in files.items():
    df = pd.read_csv(filename, sep="\t")
    s = df.groupby("time")["value"].agg(mean="mean", std="std").reset_index()
    s["Time"] = time_points[species]
    s["Lower"] = s["mean"] - s["std"]
    s["Upper"] = s["mean"] + s["std"]
    s = s.rename(columns={"mean": "Mean"})
    s = s.melt(id_vars="Time", value_vars=["Mean", "Lower", "Upper", "std"],
               var_name="Metric", value_name="Reads")
    s["Species"] = species
    rows.append(s)
methylation_df = pd.concat(rows, ignore_index=True)[["Metric", "Species", "Time", "Reads"]]
methylation_df.to_csv("chip_summary.csv", index=False)

# ---------------- 2. fit gamma with R0 fixed (used for the paper) ----------------
def model_analytic(t, gamma, R0):
    return R0 / (R0 + (1 - R0) * np.exp(gamma * t))

R0_fixed = 0.8
species_order = ["Mouse", "Ferret", "Human"]
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
results = []

for ax, species in zip(axes, species_order):
    df = methylation_df[methylation_df["Species"] == species]
    mean  = df[df["Metric"] == "Mean"].sort_values("Time")
    lower = df[df["Metric"] == "Lower"].sort_values("Time")
    upper = df[df["Metric"] == "Upper"].sort_values("Time")
    sd    = df[df["Metric"] == "std"].sort_values("Time")

    t = mean["Time"].values
    t_shifted = t - t[0]
    scale = upper["Reads"].iloc[0]          # normalise by (first mean + first SD)
    R = mean["Reads"].values / scale
    sd_vals = sd["Reads"].values / scale

    f = lambda tt, g: model_analytic(tt, g, R0_fixed)
    popt, pcov = curve_fit(f, t_shifted, R, p0=[0.1], sigma=sd_vals,
                           absolute_sigma=True, bounds=([0], [np.inf]), maxfev=5000)
    gamma_fit, gamma_err = popt[0], np.sqrt(pcov[0, 0])
    results.append({"Species": species, "gamma": gamma_fit, "gamma_err": gamma_err, "R0": R0_fixed})

    gamma_low, gamma_high = max(gamma_fit - gamma_err, 1e-9), gamma_fit + gamma_err
    t_fine = np.linspace(t_shifted.min(), t_shifted.max(), 200)
    ax.plot(t_fine + t[0], f(t_fine, gamma_fit) * scale, '-', color='darkgrey', lw=2,
            label=f'γ={gamma_fit:.3f}±{gamma_err:.3f} R0={R0_fixed:.3f}')
    ax.fill_between(t_fine + t[0], f(t_fine, gamma_low) * scale, f(t_fine, gamma_high) * scale,
                    color='grey', alpha=0.3, label=f'γ range [{gamma_low:.3f}, {gamma_high:.3f}]')
    ax.errorbar(mean["Time"], mean["Reads"],
                yerr=[mean["Reads"].values - lower["Reads"].values,
                      upper["Reads"].values - mean["Reads"].values],
                fmt='o', color='black', capsize=3)
    ax.set_title(species); ax.set_xlabel('Time (days)'); ax.set_ylabel('Reads')
    ax.legend(fontsize=8)

plt.tight_layout()
fig.savefig("./plots/methylation_fit_range.pdf", format="pdf", transparent=True)
plt.show()

# ---------------- 3. methylation half-life table (ln2 / gamma) ----------------
gamma_df = pd.DataFrame(results)
gamma_df["half-life"]    = np.log(2) / gamma_df["gamma"]
gamma_df["half-life lo"] = np.log(2) / (gamma_df["gamma"] + gamma_df["gamma_err"])
gamma_df["half-life hi"] = np.log(2) / (gamma_df["gamma"] - gamma_df["gamma_err"]).clip(lower=1e-9)
print(gamma_df.round(3))


