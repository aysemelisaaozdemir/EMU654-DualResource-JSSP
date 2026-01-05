
import os
import ast
import time
import numpy as np
import pandas as pd


BASE_SEED = 42
POP_SIZE = 15
GMAX = 10

ALPHA = 1
BETA = 100

NUM_OPERATORS = 2
NUM_LASERS = 1

RHO = 0.90
T_MIN = 20


W0_NONPRIORITY = 2


N_RUNS = 3


K_LIST  = [3, 5]
PC_LIST = [0.7, 0.9]
PM_LIST = [0.05, 0.10, 0.20]
E_LIST  = [1, 2]


INIT_FILE = "InitialSolutions_FINAL_WithMetrics.xlsx"
DATA_FILE = "82_Instances_Problem_Data.xlsx"

DETAILS_OUT = "GA_Tuning_Details_First3Instances_WithW0.xlsx"
SUMMARY_OUT = "GA_Tuning_Summary_First3Instances_WithW0.xlsx"


if not os.path.exists(INIT_FILE):
    raise FileNotFoundError(f"ERROR: '{INIT_FILE}' not found.")
if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(f"ERROR: '{DATA_FILE}' not found.")


df_init = pd.read_excel(INIT_FILE, engine="openpyxl")
df_data = pd.read_excel(DATA_FILE, engine="openpyxl")


all_instances = sorted(df_init["InstanceName"].unique().tolist())
tuning_instances = all_instances[:3]
print("Tuning subset (first 3 instances):", tuning_instances)



def build_maps(inst_df):
    # This code builds job parameter maps for a single instance.
    job_ids = [int(x) for x in inst_df["Job_ID"].unique()]
    p_map = {int(r["Job_ID"]): int(r["p_j"]) for _, r in inst_df.iterrows()}
    l_map = {int(r["Job_ID"]): int(r["L_j"]) for _, r in inst_df.iterrows()}
    w_map = {int(r["Job_ID"]): float(r["w_j"]) for _, r in inst_df.iterrows()}
    return job_ids, p_map, l_map, w_map

def compute_horizon(p_map):
    # This code computes the same finite horizon definition used in the GA decoder.
    total_work = sum(p_map[j] for j in p_map)
    T = max(T_MIN, int(RHO * total_work / NUM_OPERATORS))
    return int(T)

def decode_instance(permutation, p_map, l_map, w_map):
    # This code decodes a permutation using a greedy earliest-feasible-start policy.
    T = compute_horizon(p_map)

    op_usage = {}
    laser_usage = {}
    schedule = {}

    for job in permutation:
        pj = p_map[job]
        lj = l_map[job]

        latest_start = T - pj + 1
        if latest_start < 1:
            continue

        for t in range(1, latest_start + 1):
            interval = range(t, t + pj)

            # This code checks operator feasibility.
            if not all(op_usage.get(tt, 0) < NUM_OPERATORS for tt in interval):
                continue

            # This code checks laser feasibility when required.
            if lj == 1 and not all(laser_usage.get(tt, 0) < NUM_LASERS for tt in interval):
                continue

            # This code reserves resources across the scheduled interval.
            for tt in interval:
                op_usage[tt] = op_usage.get(tt, 0) + 1
                if lj == 1:
                    laser_usage[tt] = laser_usage.get(tt, 0) + 1

            schedule[job] = t
            break

    cmax = max((schedule[j] + p_map[j] - 1) for j in schedule) if schedule else 0
    unscheduled = set(p_map.keys()) - set(schedule.keys())

    # This code computes the updated penalty with W0 for non-priority jobs.
    penalty_sum = 0.0
    for j in unscheduled:
        w_eff = w_map[j] if w_map[j] > 0 else W0_NONPRIORITY
        penalty_sum += w_eff

    fitness = ALPHA * cmax + BETA * penalty_sum
    return float(fitness), int(cmax), float(penalty_sum), int(T), int(len(unscheduled))

def load_initial_population(instance_name):
    # This code loads N=15 initial chromosomes for one instance from the Excel file.
    sub = df_init[df_init["InstanceName"] == instance_name].copy()
    sub = sub.iloc[:POP_SIZE]

    population = []
    for _, r in sub.iterrows():
        perm = ast.literal_eval(r["Permutation"])
        population.append({"Permutation": perm})
    return population

def tournament_selection(pop, k, rng):
    # This code performs tournament selection for minimization.
    idxs = rng.integers(0, len(pop), size=k)
    candidates = [pop[int(i)] for i in idxs]
    return min(candidates, key=lambda x: x["Fitness"])

def one_point_crossover(p1, p2, rng):
    # This code applies one-point crossover to create two raw children.
    n = len(p1)
    cut = int(rng.integers(1, n))
    c1_raw = p1[:cut] + p2[cut:]
    c2_raw = p2[:cut] + p1[cut:]
    return c1_raw, c2_raw

def repair_permutation(child, all_jobs):
    # This code repairs a child so it becomes a valid permutation (each job exactly once).
    seen = set()
    repaired = []

    for gene in child:
        if gene in all_jobs and gene not in seen:
            repaired.append(gene)
            seen.add(gene)

    missing = [j for j in all_jobs if j not in seen]
    repaired.extend(missing)
    return repaired

def swap_mutation(perm, rng):
    # This code applies swap mutation by swapping two random positions.
    n = len(perm)
    i = int(rng.integers(0, n))
    j = int(rng.integers(0, n))
    if i != j:
        perm[i], perm[j] = perm[j], perm[i]
    return perm

def run_ga_for_instance(instance_name, params, run_seed):
    # This code runs Algorithm 3 GA for a single instance and a single run (seed).
    k = params["k"]
    pc = params["pc"]
    pm = params["pm"]
    E = params["E"]

    rng = np.random.default_rng(run_seed)

    inst_df = df_data[df_data["InstanceName"] == instance_name].copy()
    job_ids, p_map, l_map, w_map = build_maps(inst_df)

    # This code initializes the population from precomputed initial solutions.
    P = load_initial_population(instance_name)

    # This code evaluates the initial population with the current decoder (W0 included).
    for ind in P:
        fit, cmax, ps, T, nu = decode_instance(ind["Permutation"], p_map, l_map, w_map)
        ind["Fitness"], ind["Cmax"], ind["PenaltySum"], ind["HorizonT"], ind["NumUnscheduled"] = fit, cmax, ps, T, nu

    best_global = min(P, key=lambda x: x["Fitness"])

    for _gen in range(1, GMAX + 1):
        Offspring = []

        while len(Offspring) < POP_SIZE:
            p1 = tournament_selection(P, k, rng)
            p2 = tournament_selection(P, k, rng)

            # This code applies crossover with probability pc.
            if rng.random() < pc:
                c1_raw, c2_raw = one_point_crossover(p1["Permutation"], p2["Permutation"], rng)
                c1 = repair_permutation(c1_raw, job_ids)
                c2 = repair_permutation(c2_raw, job_ids)
            else:
                c1 = p1["Permutation"][:]
                c2 = p2["Permutation"][:]

            # This code applies mutation with probability pm.
            if rng.random() < pm:
                c1 = swap_mutation(c1, rng)
            if rng.random() < pm:
                c2 = swap_mutation(c2, rng)

            fit1, cmax1, ps1, T1, nu1 = decode_instance(c1, p_map, l_map, w_map)
            fit2, cmax2, ps2, T2, nu2 = decode_instance(c2, p_map, l_map, w_map)

            Offspring.append({"Permutation": c1, "Fitness": fit1, "Cmax": cmax1, "PenaltySum": ps1, "HorizonT": T1, "NumUnscheduled": nu1})
            if len(Offspring) < POP_SIZE:
                Offspring.append({"Permutation": c2, "Fitness": fit2, "Cmax": cmax2, "PenaltySum": ps2, "HorizonT": T2, "NumUnscheduled": nu2})

        # This code applies elitism by inserting the best E parents into the offspring (replacing worst E children).
        elites = sorted(P, key=lambda x: x["Fitness"])[:E]
        Offspring_sorted = sorted(Offspring, key=lambda x: x["Fitness"], reverse=True)
        for e_idx in range(E):
            Offspring_sorted[e_idx] = {
                "Permutation": elites[e_idx]["Permutation"][:],
                "Fitness": elites[e_idx]["Fitness"],
                "Cmax": elites[e_idx]["Cmax"],
                "PenaltySum": elites[e_idx]["PenaltySum"],
                "HorizonT": elites[e_idx]["HorizonT"],
                "NumUnscheduled": elites[e_idx]["NumUnscheduled"],
            }

        P = sorted(Offspring_sorted, key=lambda x: x["Fitness"])

        if P[0]["Fitness"] < best_global["Fitness"]:
            best_global = P[0]

    return best_global


detail_rows = []
summary_rows = []
param_set_id = 0

for k in K_LIST:
    for pc in PC_LIST:
        for pm in PM_LIST:
            for E in E_LIST:

                param_set_id += 1
                params = {"k": k, "pc": pc, "pm": pm, "E": E}
                print(f"\nParamSet#{param_set_id}: k={k}, pc={pc}, pm={pm}, E={E}")

                all_instance_means = []
                all_instance_stds = []
                total_runtime = 0.0

                for inst in tuning_instances:
                    run_fitness = []
                    t0_inst = time.perf_counter()

                    for run in range(N_RUNS):
                        run_seed = (BASE_SEED
                                    + 10_000 * param_set_id
                                    + 1_000 * (all_instances.index(inst) + 1)
                                    + run)

                        best_sol = run_ga_for_instance(inst, params, run_seed)
                        run_fitness.append(best_sol["Fitness"])

                    inst_runtime = time.perf_counter() - t0_inst
                    total_runtime += inst_runtime

                    inst_mean = float(np.mean(run_fitness))
                    inst_std = float(np.std(run_fitness, ddof=1)) if len(run_fitness) > 1 else 0.0

                    all_instance_means.append(inst_mean)
                    all_instance_stds.append(inst_std)

                    detail_rows.append({
                        "ParamSetID": param_set_id,
                        "k": k, "pc": pc, "pm": pm, "E": E,
                        "InstanceName": inst,
                        "Runs": N_RUNS,
                        "MeanBestFitness_Instance": inst_mean,
                        "StdBestFitness_Instance": inst_std,
                        "RuntimeSeconds_Instance": inst_runtime,
                        "Gmax": GMAX,
                        "Alpha": ALPHA,
                        "Beta": BETA,
                        "Rho": RHO,
                        "W0_NonPriority": W0_NONPRIORITY
                    })

                avg_best_fitness = float(np.mean(all_instance_means))
                std_across_instances = float(np.std(all_instance_means, ddof=1)) if len(all_instance_means) > 1 else 0.0
                avg_within_instance_std = float(np.mean(all_instance_stds))

                summary_rows.append({
                    "ParamSetID": param_set_id,
                    "k": k, "pc": pc, "pm": pm, "E": E,
                    "AvgBestFitness_TuningSet": avg_best_fitness,
                    "StdBestFitness_AcrossInstances": std_across_instances,
                    "AvgStdWithinInstance": avg_within_instance_std,
                    "TotalRuntimeSeconds_TuningSet": total_runtime,
                    "RunsPerInstance": N_RUNS,
                    "Gmax": GMAX,
                    "Alpha": ALPHA,
                    "Beta": BETA,
                    "Rho": RHO,
                    "W0_NonPriority": W0_NONPRIORITY
                })

                print(
                    f"Summary: AvgBestFitness={avg_best_fitness:.2f} | "
                    f"StdAcrossInstances={std_across_instances:.2f} | "
                    f"AvgStdWithinInstance={avg_within_instance_std:.2f} | "
                    f"TotalTime={total_runtime:.1f}s"
                )

df_details = pd.DataFrame(detail_rows)
df_summary = pd.DataFrame(summary_rows)

df_summary = df_summary.sort_values(
    by=["AvgBestFitness_TuningSet", "StdBestFitness_AcrossInstances", "AvgStdWithinInstance"],
    ascending=[True, True, True]
)

df_details.to_excel(DETAILS_OUT, index=False)
df_summary.to_excel(SUMMARY_OUT, index=False)

best = df_summary.iloc[0]
print("\n--- RECOMMENDED PARAMETER SET (WITH W0) ---")
print(f"ParamSetID={int(best['ParamSetID'])} | k={best['k']} | pc={best['pc']} | pm={best['pm']} | E={best['E']}")
print(f"AvgBestFitness={best['AvgBestFitness_TuningSet']:.2f} | StdAcrossInstances={best['StdBestFitness_AcrossInstances']:.2f}")
print(f"Saved details to: {DETAILS_OUT}")
print(f"Saved summary  to: {SUMMARY_OUT}")
print("DONE.")