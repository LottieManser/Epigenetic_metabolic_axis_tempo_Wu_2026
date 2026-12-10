import numpy as np
from scipy.integrate import solve_ivp
import pandas as pd
import os
from multiprocessing import Pool, cpu_count
from scipy.spatial.distance import directed_hausdorff


def make_output_folders(sims_folder) -> None:
    """Ensure that both simulation output folders exist."""
    os.makedirs(f'{sims_folder}', exist_ok=True)
    os.makedirs(f'{sims_folder}/sims', exist_ok=True)


def load_params(sims_folder):
    """
    Load shared parameters and simulation parameters from CSV.
    The parameters CSV should contain an 'ODE_model' column with values
    'dynamic' or 'feedback'.
    """
    shared_params = pd.read_csv(f"{sims_folder}/shared_parameters.csv").iloc[0].to_dict()
    parameters_df = pd.read_csv(f"{sims_folder}/parameters.csv")
    return parameters_df, shared_params


def corticogenesis_protein_normed(t, X, all_params, model_type="static"):
    n = int(all_params['n'])
    d = np.array([all_params['d_1'], all_params['d_2'], all_params['d_3']])

    G = np.array([
        [0, all_params['G_0_1'], all_params['G_0_2']],
        [all_params['G_1_0'], 0, all_params['G_1_2']],
        [all_params['G_2_0'], 0, 0],
    ])

    pi = np.array(X[0:3])
    p = np.array(X[3:6])

    omega = np.prod(1 / (1 + (G * p) ** n), axis=1)

    # dpi/dt depends on model type
    if model_type == "static":
        dpidt = np.zeros(3)

    elif model_type == "dynamic":
        gamma = all_params['gamma']
        dpidt = gamma * pi * (1 - pi)

    elif model_type == "feedback":
        gamma = all_params['gamma']
        H = np.array([
            [0, 0, 0],
            [all_params['H_1_0'], 0, 0],
            [0, all_params['H_2_1'], 0]
        ])
        tau = 1 - np.prod((1 - ((H * p) ** n / (1 + (H * p) ** n))), axis=1)
        dpidt = gamma * (1 + tau) * pi * (1 - pi)

    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    dpdt = d * (pi * omega - p)

    return np.concatenate([dpidt, dpdt])


def run_simulation(params_index_tuple, model_type):
    index, params, sims_folder = params_index_tuple
    if model_type=='static':
        init_conds = [
            1,
            1,
            1,
            params['protein_initial'], 0, 0
        ]
    else:
        init_conds = [
            params['pi_initial_1'],
            params['pi_initial_2'],
            params['pi_initial_3'],
            params['protein_initial'], 0, 0
        ]
    t_span = (0, params["tend"])
    t_eval = np.linspace(0, params["tend"], int(params["num_points"]))
    solution = solve_ivp(
        corticogenesis_protein_normed,
        t_span,
        y0=init_conds,
        t_eval=t_eval,
        method='LSODA',
        args=(params, model_type)
    )

    # Save to appropriate folder (dynamic or feedback)
    results_df = pd.DataFrame(solution.y.T, columns=['pi1', 'pi2', 'pi3', 'p1', 'p2', 'p3'])
    results_df.insert(0, 'time', t_eval)
    results_df.to_csv(os.path.join(sims_folder, 'sims', f'sim_{index}.csv'), index=False)

def run_simulation_wrapper(index, params, sims_folder):
    model_type = params.get('ODE_model')  # must be 'dynamic' or 'feedback' in your CSV
    if model_type not in ("dynamic", "feedback", "static"):
        raise ValueError(f"Unknown ODE_model: {model_type}")
    run_simulation((index, params, sims_folder), model_type)


def run_all_simulations(sims_folder='sims', core_number=4):
    """
    Load the parameter file and run simulations in parallel.
    The parameter file should specify the model via the 'ODE_model' field.
    """
    parameters_df, shared_params = load_params(sims_folder)
    make_output_folders(sims_folder)
    num_cores = min(cpu_count(), core_number)

    params_list = []
    for index in range(len(parameters_df)):
        params = {**shared_params, **parameters_df.iloc[index].to_dict()}
        params_list.append((index, params, sims_folder))

    with Pool(num_cores) as pool:
        pool.starmap(run_simulation_wrapper, params_list)


def extract_peaks(sim_df): #CHANGED SINCE PREPRINT!!!!!
    """
    Extract peak information for genes F, B, and Z.
    For F and B: use maximum value.
    For Z: use the time when it first reaches 90% of its maximum value.
    """
    peaks = {}

    for gene in ['F', 'B', 'Z']:
        if gene in sim_df.columns and not sim_df[gene].isna().all():
            max_idx = sim_df[gene].idxmax()
            max_val = sim_df[gene].iloc[max_idx]

            if gene in ['F', 'B']:
                peaks[f"{gene}_peak_index"] = max_idx
                peaks[f"{gene}_peak_time"] = sim_df['time'].iloc[max_idx]
                peaks[f"{gene}_peak_value"] = max_val

            elif gene == 'Z':                                    # <-- this whole block...
                threshold = 0.9 * max_val
                # first index where Z >= 90% of maximum
                thresh_idx = sim_df[sim_df[gene] >= threshold].index[0]

                peaks[f"{gene}_peak_index"] = thresh_idx
                peaks[f"{gene}_peak_time"] = sim_df['time'].iloc[thresh_idx]
                peaks[f"{gene}_peak_value"] = max_val  # still report true max

                # Inflection point: where Z's rate of increase is at its maximum,
                # i.e. the point of maximum slope. For a curve that accelerates
                # then decelerates, this is mathematically the same point as the
                # first zero-crossing of d2Z/dt2 - but computed with a single
                # differentiation instead of two, so it doesn't amplify numerical
                # noise near the boundary the way a sign-change search on the
                # (much noisier) second derivative does.
                values = sim_df[gene].to_numpy()
                times = sim_df['time'].to_numpy()
                dZ = np.gradient(values, times)
                inflection_idx = int(np.argmax(dZ))

                # if the steepest point falls at (or right next to) the last
                # simulated time point, Z was still accelerating when the
                # simulation ended - no deceleration has been observed yet
                peaks["Z_inflected"] = inflection_idx < len(values) - 2

                peaks["Z_inflection_index"] = inflection_idx
                peaks["Z_inflection_time"] = times[inflection_idx]
                peaks["Z_inflection_value"] = values[inflection_idx]
                                                                    # <-- ...replaces your current 'elif gene == 'Z':' block
        else:
            peaks[f"{gene}_peak_index"] = None
            peaks[f"{gene}_peak_time"] = None
            peaks[f"{gene}_peak_value"] = None
            if gene == 'Z':
                peaks["Z_inflection_index"] = None
                peaks["Z_inflection_time"] = None
                peaks["Z_inflection_value"] = None
                peaks["Z_inflected"] = None

    return peaks



def process_single_simulation_peaks(index, sims_folder):
    sim_file = os.path.join(sims_folder, 'sims', f'sim_{index}.csv')

    sim_df = pd.read_csv(sim_file)
    sim_df = sim_df.rename(columns={"p1": "F", "p2": "B", "p3": "Z"})
    sim_df = sim_df.drop(columns=['pi1', 'pi2', 'pi3'], errors='ignore')

    peaks = extract_peaks(sim_df)
    return peaks


def process_all_peaks(sims_folder, num_cores):
    """
    Process the simulation output for all parameter rows in parallel,
    producing a single consolidated DataFrame.
    """
    parameters_df, shared_params = load_params(sims_folder)
    num_cores = min(cpu_count(), num_cores)
    with Pool(num_cores) as pool:
        results = pool.starmap(
            process_single_simulation_peaks,
            ((index, sims_folder)
             for index in range(len(parameters_df)))
        )
    peak_df = pd.DataFrame(results)
    peak_df.to_csv(f'{sims_folder}/peak_df.csv', index=False)
    return peak_df


# def process_param_group(base_row_dict, indices, shared_params, sims_folder, fast_gamma):
#     params = {**shared_params, **base_row_dict}

#     # Make fast params
#     params_fast = params.copy()
#     params_fast['gamma'] = fast_gamma

#     # Simulate fast params
#     init_conds = [
#         params['pi_initial_1'],
#         params['pi_initial_2'],
#         params['pi_initial_3'],
#         params['protein_initial'], 0, 0
#     ]
#     t_span = (0, params["tend"])
#     t_eval = np.linspace(0, params["tend"], int(params["num_points"]))

#     sol_fast = solve_ivp(
#         corticogenesis_protein_normed,
#         t_span,
#         y0=init_conds,
#         t_eval=t_eval,
#         method='LSODA',
#         args=(params_fast, params['ODE_model'])
#     )

#     # Fast trajectory as (timepoints x variables) array
#     trajectory_fast = sol_fast.y.T[:, 3:]#  # Only protein variables (F, B, Z)


#     results = []
#     for idx in indices:
#         sim_file = os.path.join(sims_folder, 'sims', f'sim_{idx}.csv')
#         sim_df = pd.read_csv(sim_file)
#         sim_df = sim_df.rename(columns={"p1": "F", "p2": "B", "p3": "Z"})
#         trajectory = sim_df.drop(columns=['pi1', 'pi2', 'pi3','time'], errors='ignore')

#         # Make sure shapes & variable order match fast trajectory
#         traj_arr = trajectory.to_numpy(dtype=float)

#         od = max(
#             directed_hausdorff(traj_arr, trajectory_fast)[0],
#             directed_hausdorff(trajectory_fast, traj_arr)[0]
#         )

#         results.append({'index': idx, 'orbital_distance': od})

#     return results


# def calculate_all_orbital_distance(sims_folder, num_cores, fast_gamma=10):
#     parameters_df, shared_params = load_params(sims_folder)

#     # Group by ODE_model + all parameters except gamma
#     group_cols = [col for col in parameters_df.columns
#                   if col not in ['gamma', 'set_id', 'index']]  # exclude gamma + non-parameter cols
#     groups = parameters_df.groupby(['ODE_model'] + group_cols)

#     num_cores = min(cpu_count(), num_cores)
#     with Pool(num_cores) as pool:
#         results = pool.starmap(
#             process_param_group,
#             ((group_df.iloc[0].to_dict(), group_df.index.tolist(), shared_params, sims_folder, fast_gamma)
#              for _, group_df in groups)
#         )

#     # Flatten the list of results from each group
#     od_df = pd.DataFrame([r for group_results in results for r in group_results])
#     od_df.to_csv(f'{sims_folder}/od_df.csv', index=False)
#     return od_df


if __name__ == "__main__":
    run_all_simulations('sims', core_number=4)
    process_all_peaks('sims', num_cores=4)
