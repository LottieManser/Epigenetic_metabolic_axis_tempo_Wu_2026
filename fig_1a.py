# %%
import numpy as np
import pandas as pd
import os
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib import cm
import seaborn as sns
from sklearn.linear_model import Ridge 
from sklearn.preprocessing import PolynomialFeatures 
from sklearn.pipeline import make_pipeline
from scipy.signal import savgol_filter



# Savitzky-Golay filter parameters
window_length = 71
poly_order = 2


# Rolling average parameters
num_points = 200


species_names = ['mouse', 'ferret', 'human']


data_folder = 'single_cell_data'


mouse_df  = pd.read_csv(data_folder+'/mouse_progenitor_expression.txt', delimiter='\t', usecols=['Foxp1', 'Pou3f2', 'Zbtb20', 'Mouse_pseudotime'])
human_df  = pd.read_csv(data_folder+'/human_progenitor_expression.txt', delimiter='\t', usecols=['FOXP1', 'POU3F2', 'ZBTB20',  'human_pseudotime'])
ferret_df = pd.read_csv(data_folder+'/Ferret_progenitor_expression.txt', delimiter='\t', usecols=['FOXP1', 'POU3F2','ZBTB20',  'Ferret_pseudotime'])

mouse_df = mouse_df.rename(columns={"Foxp1": "F", "Pou3f2": "B", "Zbtb20": "Z", "Mouse_pseudotime": "time"})
human_df = human_df.rename(columns={"FOXP1": "F", "POU3F2": "B", "ZBTB20": "Z", "human_pseudotime": "time"})
ferret_df = ferret_df.rename(columns={"FOXP1": "F", "POU3F2": "B", "ZBTB20": "Z", "Ferret_pseudotime": "time"})
mouse_df['species']='mouse'
human_df['species']='human'
ferret_df['species']='ferret'


# %%

# --- Load & rename raw data ---
def load_and_rename(path, colmap, timecol, species_name):
    df = pd.read_csv(path, delimiter='\t', usecols=list(colmap.keys()) + [timecol])
    df = df.rename(columns={k: v for k, v in colmap.items()})
    df = df.rename(columns={timecol: "time"})
    df["species"] = species_name
    return df

data_folder = "single_cell_data"

mouse_df  = load_and_rename(data_folder + "/mouse_progenitor_expression.txt",
                            {'Foxp1':'F', 'Pou3f2':'B', 'Zbtb20':'Z'}, 
                            'Mouse_pseudotime', 'mouse')

ferret_df = load_and_rename(data_folder + "/Ferret_progenitor_expression.txt",
                            {'FOXP1':'F', 'POU3F2':'B', 'ZBTB20':'Z'}, 
                            'Ferret_pseudotime', 'ferret')

human_df  = load_and_rename(data_folder + "/human_progenitor_expression.txt",
                            {'FOXP1':'F', 'POU3F2':'B', 'ZBTB20':'Z'}, 
                            'human_pseudotime', 'human')

# --- Melt to long format ---
def melt_species(df):
    return df.melt(
        id_vars=["time", "species"],
        value_vars=["F", "B", "Z"],
        var_name="gene",
        value_name="expression"
    )

long_df = pd.concat([melt_species(mouse_df),
                     melt_species(ferret_df),
                     melt_species(human_df)], ignore_index=True)

# %%
# --- Equal-cell binning per species ---
manual_bins = {
    "mouse": 30,    # number of bins
    "ferret": 30,
    "human": 30
}
species_titles = {"mouse": "Mouse", "ferret": "Ferret", "human": "Human"}

binned_list = []
for species, sub in long_df.groupby("species"):
    n_bins = manual_bins[species]
    sub = sub.copy()
    sub["time_bin"] = pd.qcut(
        sub["time"],
        q=n_bins,
        labels=False,
        duplicates="drop"  # in case there are fewer unique times than bins
    )
    binned_list.append(sub)

long_df_binned = pd.concat(binned_list, ignore_index=True)

# --- Aggregate binned stats ---
agg_df = (
    long_df_binned.groupby(["species", "gene", "time_bin"])
    .agg(
        time=("time", "mean"),
        mean_expr=("expression", "mean"),
        std_expr=("expression", "std"),
        n=("expression", "size")
    )
    .reset_index()
)

agg_df["sem_expr"] = agg_df["std_expr"] / np.sqrt(agg_df["n"])

# --- Normalise binned averages per species × gene ---
norm_list = []
for (species, gene), sub in agg_df.groupby(["species", "gene"]):
    sub = sub.copy()
    max_val = sub["mean_expr"].max() if sub["mean_expr"].max() != 0 else 1.0
    sub["mean_norm"] = sub["mean_expr"] / max_val
    sub["sem_norm"]  = sub["sem_expr"] / max_val
    norm_list.append(sub)

agg_norm = pd.concat(norm_list, ignore_index=True)

# --- Smooth binned curves using rolling mean ---
window_size = 1  # increase for smoother curves
smoothed_list = []
for (species, gene), sub in agg_norm.groupby(["species", "gene"]):
    sub = sub.sort_values("time").copy()
    sub["mean_smooth"] = sub["mean_norm"].rolling(window=window_size, min_periods=1, center=True).mean()
    sub["err_smooth"]  = sub["sem_norm"].rolling(window=window_size, min_periods=1, center=True).mean()
    smoothed_list.append(sub)

agg_smooth = pd.concat(smoothed_list, ignore_index=True)

# --- Plot with enforced gene order ---
fig, axs = plt.subplots(3, 1, figsize=(5, 8), sharey=True, dpi=500)
gene_labels = {"F": "Foxp1", "B": "Brn2", "Z": "Zbtb20"}
gene_order  = ["F", "B", "Z"]

for ax, species in zip(axs, species_titles.keys()):
    ax.set_ylim(0, 1.05)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    sub = agg_smooth[agg_smooth["species"] == species]

    for gene in gene_order:
        g = sub[sub["gene"] == gene]
        if g.empty:
            continue
        line, = ax.plot(
            g["time"], g["mean_smooth"], label=gene_labels[gene]
        )
        ax.fill_between(
            g["time"],
            g["mean_smooth"] - g["err_smooth"],
            g["mean_smooth"] + g["err_smooth"],
            alpha=0.2,
            color=line.get_color()
        )
    ax.set_title(species_titles[species])
    ax.set_xlabel("Pseudotime")

axs[1].set_ylabel("Relative expression level (normalised)")
axs[-1].legend(title="Gene", loc="upper right")

fig.tight_layout()
fig.savefig(
    os.path.join("plots/", "Wu_2025_species_trajectories.pdf"),
    format="pdf"
)
plt.show()



