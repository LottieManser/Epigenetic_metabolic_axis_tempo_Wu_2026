# %%
import sys
sys.path.insert(0, 'scripts')   # folder containing sims_and_peaks.py
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import sims_and_peaks as sp

# ---------------- parameters (static methylation, rates per day) ----------------
n_hill, p0 = 2, 0.5
G = {'G_0_1': 2.2, 'G_0_2': 1.8, 'G_1_0': 0.26, 'G_1_2': 2.3, 'G_2_0': 3.1}
b = {'d_1': 3.5, 'd_2': 1.1, 'd_3': 1.3}          # F half-life = ln2/3.5 = 0.2 days
tend_b = 4.0                                       # days shown in panel b
half_lives = np.linspace(0.1, 3.0, 15)             # panel c x values (days)
# F-Z lags (days): Foxp1 peak to final pseudotime point
species = {"Mouse": (5300-1400)/1440, "Ferret": (23000-4250)/1440, "Human": (66000-14000)/1440}

def simulate(rates, tend, num_points=20000):
    P = {**G, 'n': n_hill, **rates}
    t = np.linspace(0, tend, num_points)
    s = solve_ivp(sp.corticogenesis_protein_normed, (0, tend), [1, 1, 1, p0, 0, 0],
                  t_eval=t, method='LSODA', args=(P, 'static'))
    return pd.DataFrame({'time': t, 'F': s.y[3], 'B': s.y[4], 'Z': s.y[5]})

# ---------------- panel b ----------------
sim_b = simulate(b, tend_b)

# ---------------- panel c: scale all rates together to change the half-life ----------------
hl_base = np.log(2) / b['d_1']
durations = []
for hl in half_lives:
    scale = hl_base / hl
    sim = simulate({k: v * scale for k, v in b.items()}, tend=60 * hl)
    pk = sp.extract_peaks(sim)
    durations.append(pk['Z_peak_time'] - pk['F_peak_time'])   # F peak to Z 90% of max
durations = np.array(durations)
print(f"slope: {np.polyfit(half_lives, durations, 1)[0]:.1f} days per day of half-life")

# ---------------- plot ----------------
fig, (ax_b, ax_c) = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150)
for gene, col in zip(['F', 'B', 'Z'], ['tab:blue', 'tab:orange', 'tab:green']):
    ax_b.plot(sim_b['time'], sim_b[gene], color=col, lw=2.5, label=gene)
ax_b.set_ylim(0, 0.8); ax_b.set_xlim(0, tend_b)
ax_b.set_xlabel('Time (days)'); ax_b.set_ylabel('Protein level (normalised)')
ax_b.set_title('Simulation from a'); ax_b.legend(frameon=False)

ax_c.plot(half_lives, durations, color='tab:purple', lw=3)
for name, d in species.items():
    ax_c.axhline(d, ls='--', color='grey', lw=1.2)
    ax_c.text(3.0, d + 0.8, name, ha='right', va='bottom')
ax_c.set_xlim(0, 3.1); ax_c.set_ylim(0, 45)
ax_c.set_xlabel('Protein half-life (days)'); ax_c.set_ylabel('Genetic program duration (days)')
for ax in (ax_b, ax_c):
    ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
fig.savefig('fig1E_F.pdf')
plt.show()

# %%


# %%



