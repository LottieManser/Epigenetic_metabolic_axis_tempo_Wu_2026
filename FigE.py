# %%
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from matplotlib.ticker import MultipleLocator

# Fig 2e: genetic program duration over protein half-life and methylation timescale.
# Run from the repository root:  python FigE.py   (writes plots/contour_with_targets_REVISIONS.pdf)

# ---------------- data: the sweep behind Fig 2e (parameters.csv, peak_df.csv, shared_parameters.csv) ----------------
sims_folder = 'sims_sweep'
os.makedirs('plots', exist_ok=True)

# Species durations: Foxp1 peak to final available pseudotime point, in minutes of pseudotime, converted to days.
# (mouse 5300-1400, ferret 23000-4250, human 66000-14000; these are the F-Z lags of the reference trajectories)
mouse_time_days  = (5300 - 1400) / (60 * 24)
ferret_time_days = (23000 - 4250) / (60 * 24)
human_time_days  = (66000 - 14000) / (60 * 24)

# Measured values. Protein half-lives: literature (mean +/- SD, hours, converted to days); ferret has none.
# Methylation timescale = ln2/gamma from the S3C ChIP fit (supp_c.py), as (lower, estimate, upper).
# The lower and upper values are +/- 1 SE of gamma transformed to ln2/gamma, not 95% limits.
targets = {
    'Mouse':  {'protein_half_life_days': ((7.8-1.6)/24, 7.8/24, (7.8+1.6)/24),
               'meth_ci_days': (0.236, 0.349, 0.675)},
    'Ferret': {'protein_half_life_days': None,
               'meth_ci_days': (1.195, 1.612, 2.477)},
    'Human':  {'protein_half_life_days': ((19.3-5.2)/24, 19.3/24, (19.3+5.2)/24),
               'meth_ci_days': (3.603, 4.501, 5.995)},
}

parameters_df = pd.read_csv(os.path.join(sims_folder, 'parameters.csv'))
peak_df       = pd.read_csv(os.path.join(sims_folder, 'peak_df.csv'))
shared_params = pd.read_csv(os.path.join(sims_folder, 'shared_parameters.csv')).iloc[0].to_dict()
print('Shared parameters:', shared_params)

merged_df = pd.concat([parameters_df, peak_df], axis=1).reset_index(drop=True)
merged_df['sim_index'] = merged_df.index

merged_df['time_to_finish_hours'] = np.where(
    merged_df['Z_peak_time'] < merged_df['tend'] * 0.9,
    merged_df['Z_peak_time'] - merged_df['F_peak_time'],     # lag from F peak
    0
)
merged_df['time_to_finish_days'] = merged_df['time_to_finish_hours'] / 24
merged_df['time_to_finish_days_log'] = np.where(
    merged_df['time_to_finish_days'] > 0, np.log10(merged_df['time_to_finish_days']), 0)

merged_df['protein_half_life_days']    = np.log(2) / merged_df['d_1'] / 24
merged_df['methylation_timescale_days'] = np.log(2) / merged_df['gamma'] / 24

# quick look at what is in the sweep
dyn = merged_df[merged_df['ODE_model'] == 'dynamic']
print('dynamic sims:', len(dyn), '| parameter sets:', dyn['set_id_base_params'].nunique()
      if 'set_id_base_params' in dyn else 'n/a')
print(dyn[['d_1', 'gamma']].nunique().to_dict(), '| rejected (lag = 0):', int((dyn['time_to_finish_days'] == 0).sum()))

# ---------------- contour ----------------
species_markers = {'Mouse': 'D', 'Human': 'x'}
log_times = {np.log10(mouse_time_days): 'Mouse',
             np.log10(ferret_time_days): 'Ferret',
             np.log10(human_time_days): 'Human'}

temp_df = merged_df[merged_df['ODE_model'] == 'dynamic']
x = temp_df['protein_half_life_days']
y = temp_df['methylation_timescale_days']
z = temp_df['time_to_finish_days_log']
mask = (~x.isna()) & (~y.isna()) & (~z.isna())
x, y, z = x[mask], y[mask], z[mask]
print(x.min(), x.max(), y.min(), y.max())

xi, yi = np.meshgrid(np.linspace(x.min(), x.max(), 100), np.linspace(y.min(), y.max(), 100))
zi = griddata((x, y), z, (xi, yi), method='cubic')

fig, ax = plt.subplots(figsize=(5, 4), dpi=200)
cs = ax.contourf(xi, yi, zi, cmap='viridis', levels=50)

for species, info in targets.items():
    hl_info = info['protein_half_life_days']
    if hl_info is None:
        continue
    hl_lo, hl_ctr, hl_hi = hl_info
    lo, ctr, hi = info['meth_ci_days']
    ax.errorbar(hl_ctr, ctr, xerr=[[hl_ctr - hl_lo], [hl_hi - hl_ctr]], yerr=[[ctr - lo], [hi - ctr]],
                fmt='none', ecolor='black', elinewidth=1.5, capsize=3, zorder=10)
    ax.plot(hl_ctr, ctr, marker=species_markers.get(species, 'o'), linestyle='None', markersize=10,
            markeredgecolor='black', markeredgewidth=2, color='black', zorder=11, label=species)

contours = ax.contour(xi, yi, zi, levels=list(log_times.keys()), colors='black', linewidths=2)
try:
    path_list = [c.get_paths()[0] for c in contours.collections if c.get_paths()]
except AttributeError:   # matplotlib >= 3.10
    path_list = [p for p in contours.get_paths() if len(p.vertices)]
manual_positions = []
for path in path_list:
    v = path.vertices
    inside = v[(v[:, 0] <= x.max()) & (v[:, 1] <= y.max())]
    v = inside if len(inside) else v
    manual_positions.append(tuple(v[int(len(v) * 0.7)]))
ax.clabel(contours, inline=False, fontsize=10, fmt=log_times, manual=manual_positions)

ax.set_xlabel('Protein half-life (days)')
ax.set_ylabel('Methylation timescale (days)')
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlim(left=x.min(), right=x.max()); ax.set_ylim(bottom=y.min(), top=y.max())
cbar = plt.colorbar(cs, ax=ax)
cbar.set_label('Genetic program duration (days, log10)')
cbar.locator = MultipleLocator(0.5); cbar.update_ticks()
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles=handles, title='Experimental measurement', fontsize=8)
plt.tight_layout()
fig.savefig('./plots/contour_with_targets_REVISIONS.pdf', format='pdf', transparent=True)
plt.show()
