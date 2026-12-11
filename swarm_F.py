# %%
import sys, time
sys.path.insert(0, 'scripts')   # folder containing sims_and_peaks.py
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from scipy.integrate import solve_ivp
from scipy.stats import qmc
import sims_and_peaks as sp

# ---------------- settings ----------------
n_sets        = 333                      # parameter sets (333 x 9 timescales = 2,997 runs; change to match the text)
half_life_days = 0.2                     # fixed F protein half-life
meth_days     = np.arange(0.5, 21, 2.5)  # methylation timescale ln2/gamma in days: 0.5, 3, ..., 20.5
G_range, b_rel_range = (0.1, 10), (0.3, 3)
tend, num_points = 6000, 6000            # hours
n_hill, p0 = 2, 0.5
# F-Z lags (days), from pseudotime minutes: Foxp1 peak to final point
species = {"Mouse": (5300-1400)/1440, "Ferret": (23000-4250)/1440, "Human": (66000-14000)/1440}
rng_seed = 0

# ---------------- parameter table ----------------
G_names = ['G_0_1', 'G_0_2', 'G_1_0', 'G_1_2', 'G_2_0']
lhs = qmc.LatinHypercube(d=7, seed=rng_seed).random(n_sets)
lo = [G_range[0]]*5 + [b_rel_range[0]]*2
hi = [G_range[1]]*5 + [b_rel_range[1]]*2
sets = qmc.scale(lhs, lo, hi)
d1 = np.log(2) / (half_life_days * 24)   # per hour

rows = []
for s, v in enumerate(sets):
    for T in meth_days:
        rows.append({'set_id': s, 'meth_days': T, 'gamma': np.log(2)/(T*24),
                     **dict(zip(G_names, v[:5])),
                     'd_1': d1, 'd_2': d1*v[5], 'd_3': d1*v[6]})
params_df = pd.DataFrame(rows)

# ---------------- run (uses sp's ODE and sp.extract_peaks) ----------------
def run_one(row):
    P = {**row, 'n': n_hill}
    t_eval = np.linspace(0, tend, num_points)
    sol = solve_ivp(sp.corticogenesis_protein_normed, (0, tend),
                    [1, 0.1, 0.1, p0, 0, 0], t_eval=t_eval,
                    method='LSODA', args=(P, 'dynamic'))
    df = pd.DataFrame({'time': t_eval, 'F': sol.y[3], 'B': sol.y[4], 'Z': sol.y[5]})
    pk = sp.extract_peaks(df)
    return {k: pk[k] for k in ['F_peak_time', 'B_peak_time', 'Z_peak_time']}

t0 = time.time()
res = [run_one(r) for r in params_df.to_dict('records')]
print(f"{len(params_df)} sims in {time.time()-t0:.0f} s")

out = pd.concat([params_df, pd.DataFrame(res)], axis=1)
out['duration_days'] = (out['Z_peak_time'] - out['F_peak_time']) / 24
ordered = (out['F_peak_time'] < out['B_peak_time']) & (out['B_peak_time'] < out['Z_peak_time'])
within  = (out['Z_peak_time'] - out['F_peak_time']) < tend * 0.75
out['accepted'] = ordered & within
out['G_mean'] = out[G_names].mean(axis=1)
acc = out[out['accepted']].copy()

# ---------------- save the parameter/output table and run settings (for the code deposit) ----------------
import json, platform, scipy
out['seed'] = rng_seed
out.to_csv('fig1I_parameters_outputs.csv', index=False)      # every run: parameters, peak times, duration, accepted flag
with open('fig1I_run_settings.json', 'w') as fh:
    json.dump({'rng_seed': rng_seed, 'n_sets': n_sets, 'n_runs': len(out), 'n_accepted': int(out['accepted'].sum()),
               'half_life_days': half_life_days, 'meth_days': list(map(float, meth_days)),
               'G_range': G_range, 'b_rel_range': b_rel_range, 'tend_hours': tend, 'num_points': num_points,
               'hill_n': n_hill, 'p0': p0, 'species_lags_days': species,
               'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__}, fh, indent=2)
print(f"accepted {len(acc)} of {len(out)}")

# ---------------- plot (F) ----------------
order = sorted(acc['meth_days'].unique())
acc['meth_str'] = acc['meth_days'].astype(str)
order_str = [str(x) for x in order]

fig, ax = plt.subplots(figsize=(5, 7), dpi=150)
sns.swarmplot(data=acc, x='meth_str', y='duration_days', order=order_str,
              hue='G_mean', palette='mako', size=4, legend=False, ax=ax)
ax.set_xticks(range(len(order)))
ax.set_xticklabels([f'{x:g}' if i % 2 == 0 else '' for i, x in enumerate(order)])
for i, (name, d) in enumerate(species.items()):
    ax.axhline(d, ls='--', color='grey', lw=1.5)
    ax.text(ax.get_xlim()[0] if name == 'Human' else ax.get_xlim()[1], d + 2,
            f'{name} Tempo', va='center', ha='left' if name == 'Human' else 'right', fontsize=12)
sm = plt.cm.ScalarMappable(cmap='mako', norm=plt.Normalize(acc['G_mean'].min(), acc['G_mean'].max()))
fig.colorbar(sm, ax=ax).set_label('TF binding affinity (mean G)', fontsize=14)
ax.set_xlabel('Methylation timescale (days)', fontsize=16)
ax.set_ylabel('Program duration (days)', fontsize=16)
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
fig.savefig('swarm_F.png')


