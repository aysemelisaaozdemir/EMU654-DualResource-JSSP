
import os
import ast
import time
import numpy as np
import pandas as pd


INIT_FILE = "InitialSolutions_FINAL_WithMetrics.xlsx"
DATA_FILE = "82_Instances_Problem_Data.xlsx"


OUT_INSTANCE = "GA_Final_ParamSet12_TestSet_InstanceResults.xlsx"
OUT_SUMMARY  = "GA_Final_ParamSet12_TestSet_Summary.xlsx"


# This code checks that required input files exist before running experiments.
if not os.path.exists(INIT_FILE):
    raise FileNotFoundError(f"ERROR: '{INIT_FILE}' not found.")
if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(f"ERROR: '{DATA_FILE}' not found.")


# This code loads initial population (Generation 0) and the job dataset.
df_init = pd.read_excel(INIT_FILE, engine="openpyxl")
df_data = pd.read_excel(DATA_FILE, engine="openpyxl")


NUM_OPERATORS = 2
NUM_LASERS = 1
ALPHA = 1
BETA  = 100

RHO = 0.90
T_MIN = 20


W0_NONPRIORITY = 2


POP_SIZE = 15
K_TOUR = 3
PC = 0.90
PM = 0.20
ELITISM_E = 2

GMAX = 30
NO_IMPROVE_LIMIT = 10

BASE_SEED = 42
N_RUNS_FINAL = 3


USE_TIME_BUDGET = True
TIME_BUDGET_SECONDS_PER_RUN = 3.0
# This code enforces a wall-clock limit per (instance, run) to keep runtime controlled.


# This code splits instances into tuning (first 3) and test (remaining) to avoid overfitting.
all_instances = sorted(df_init["InstanceName"].unique().tolist())
tuning_instances = all_instances[:3]
test_instances = all_instances[3:]

print("Tuning instances (excluded):", tuning_instances)
print(f"Running FINAL GA on TEST SET: {len(test_instances)} instances.")



def build_maps(inst_df):
    # This function builds lookup maps for each job in the instance.
    job_ids = [int(x) for x in inst_df["Job_ID"].unique()]
    p_map = {int(r["Job_ID"]): int(r["p_j"]) for _, r in inst_df.iterrows()}
    l_map = {int(r["Job_ID"]): int(r["L_j"]) for _, r in inst_df.iterrows()}
    w_map = {int(r["Job_ID"]): float(r["w_j"]) for _, r in inst_df.iterrows()}
    return job_ids, p_map, l_map, w_map

def compute_horizon(p_map):
    # This function computes the finite horizon T using rho and total workload.
    total_work = sum(p_map[j] for j in p_map)
    T = max(T_MIN, int(RHO * total_work / NUM_OPERATORS))
    return int(T)

def decode_left_shift_fast_numpy(permutation, p_map, l_map, w_map, job_ids):
    # This decoder builds a schedule using earliest-feasible-start policy.
    # This implementation uses numpy arrays for resource usage (faster than dict+all checks).

    T = compute_horizon(p_map)

    # This code stores resource usage per time unit (1..T) in numpy arrays.
    op_usage = np.zeros(T + 2, dtype=np.int16)
    laser_usage = np.zeros(T + 2, dtype=np.int16)

    schedule = {}  # schedule[j] = start time

    for job in permutation:
        pj = p_map[job]
        lj = l_map[job]

        latest_start = T - pj + 1
        if latest_start < 1:
            continue

        for t in range(1, latest_start + 1):
            seg = slice(t, t + pj)

            if op_usage[seg].max(initial=0) >= NUM_OPERATORS:
                continue

            if lj == 1 and laser_usage[seg].max(initial=0) >= NUM_LASERS:
                continue

            op_usage[seg] += 1
            if lj == 1:
                laser_usage[seg] += 1

            schedule[job] = t
            break

    if schedule:
        cmax = max(schedule[j] + p_map[j] - 1 for j in schedule)
    else:
        cmax = 0

    scheduled_set = set(schedule.keys())
    all_set = set(job_ids)
    unscheduled = all_set - scheduled_set
    num_unscheduled = len(unscheduled)

    # This code computes the same PenaltySum definition used in OR-Tools:
    # PenaltySum = sum_j w'_j for all unscheduled jobs, where w'_j = w_j if w_j>0 else W0.
    penalty_sum = 0.0
    for j in unscheduled:
        wj = float(w_map[j])
        penalty_sum += (wj if wj > 0.0 else float(W0_NONPRIORITY))

    fitness = ALPHA * float(cmax) + BETA * float(penalty_sum)

    return {
        "Fitness": float(fitness),
        "Cmax": int(cmax),
        "PenaltySum": float(penalty_sum),
        "NumUnscheduled": int(num_unscheduled),
        "HorizonT": int(T),
        "Schedule": schedule
    }

def load_initial_population(instance_name):
    # This function loads the N=15 initial chromosomes for one instance from Excel.
    sub = df_init[df_init["InstanceName"] == instance_name].copy()
    sub = sub.iloc[:POP_SIZE]

    pop = []
    for _, r in sub.iterrows():
        perm = ast.literal_eval(r["Permutation"])
        pop.append({"Permutation": perm})
    return pop

def tournament_selection(pop, k, rng):
    # This function selects one parent by tournament selection (minimization).
    idxs = rng.integers(0, len(pop), size=k)
    candidates = [pop[int(i)] for i in idxs]
    return min(candidates, key=lambda x: x["Fitness"])

def one_point_crossover_order_fill(p1, p2, rng):
    # This function applies order-preserving one-point crossover for permutations.
    n = len(p1)
    cut = int(rng.integers(1, n))

    child1 = p1[:cut]
    used1 = set(child1)
    for gene in p2:
        if gene not in used1:
            child1.append(gene)
            used1.add(gene)

    child2 = p2[:cut]
    used2 = set(child2)
    for gene in p1:
        if gene not in used2:
            child2.append(gene)
            used2.add(gene)

    return child1, child2

def swap_mutation(perm, rng):
    # This function performs swap mutation by swapping two random positions.
    n = len(perm)
    i = int(rng.integers(0, n))
    j = int(rng.integers(0, n))
    if i != j:
        perm[i], perm[j] = perm[j], perm[i]
    return perm

def run_ga_single_instance(instance_name, run_seed):
    # This function executes Algorithm 3 GA for one instance and one independent run.
    rng = np.random.default_rng(run_seed)

    inst_df = df_data[df_data["InstanceName"] == instance_name].copy()
    job_ids, p_map, l_map, w_map = build_maps(inst_df)

    P = load_initial_population(instance_name)

    decode_cache = {}

    def evaluate_perm(perm):
        # This function evaluates a permutation using cache to save time.
        key = tuple(perm)
        if key in decode_cache:
            return decode_cache[key]
        res = decode_left_shift_fast_numpy(perm, p_map, l_map, w_map, job_ids)
        decode_cache[key] = res
        return res

    for ind in P:
        res = evaluate_perm(ind["Permutation"])
        ind.update(res)

    best = min(P, key=lambda x: x["Fitness"])
    no_improve = 0

    t_run_start = time.perf_counter()

    for _gen in range(1, GMAX + 1):

        if USE_TIME_BUDGET:
            if (time.perf_counter() - t_run_start) >= TIME_BUDGET_SECONDS_PER_RUN:
                break

        Offspring = []

        while len(Offspring) < POP_SIZE:

            if USE_TIME_BUDGET:
                if (time.perf_counter() - t_run_start) >= TIME_BUDGET_SECONDS_PER_RUN:
                    break

            p1 = tournament_selection(P, K_TOUR, rng)
            p2 = tournament_selection(P, K_TOUR, rng)

            if rng.random() < PC:
                c1, c2 = one_point_crossover_order_fill(p1["Permutation"], p2["Permutation"], rng)
            else:
                c1, c2 = p1["Permutation"][:], p2["Permutation"][:]

            if rng.random() < PM:
                c1 = swap_mutation(c1, rng)
            if rng.random() < PM:
                c2 = swap_mutation(c2, rng)

            res1 = evaluate_perm(c1)
            Offspring.append({"Permutation": c1, **res1})

            if len(Offspring) < POP_SIZE:
                res2 = evaluate_perm(c2)
                Offspring.append({"Permutation": c2, **res2})

        if len(Offspring) < POP_SIZE:
            fill_needed = POP_SIZE - len(Offspring)
            P_sorted = sorted(P, key=lambda x: x["Fitness"])
            for i in range(fill_needed):
                clone_perm = P_sorted[i % len(P_sorted)]["Permutation"][:]
                res = evaluate_perm(clone_perm)
                Offspring.append({"Permutation": clone_perm, **res})

        elites = sorted(P, key=lambda x: x["Fitness"])[:ELITISM_E]
        Offspring_sorted = sorted(Offspring, key=lambda x: x["Fitness"], reverse=True)

        for e_idx in range(ELITISM_E):
            Offspring_sorted[e_idx] = {
                "Permutation": elites[e_idx]["Permutation"][:],
                "Fitness": elites[e_idx]["Fitness"],
                "Cmax": elites[e_idx]["Cmax"],
                "PenaltySum": elites[e_idx]["PenaltySum"],
                "NumUnscheduled": elites[e_idx]["NumUnscheduled"],
                "HorizonT": elites[e_idx]["HorizonT"],
                "Schedule": elites[e_idx]["Schedule"],
            }

        P = sorted(Offspring_sorted, key=lambda x: x["Fitness"])

        gen_best = P[0]
        if gen_best["Fitness"] < best["Fitness"]:
            best = gen_best
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= NO_IMPROVE_LIMIT:
            break

    return best


instance_rows = []
summary_rows = []

t0_all = time.perf_counter()

for inst_idx, inst in enumerate(test_instances, start=1):
    print(f"[{inst_idx}/{len(test_instances)}] Running TEST instance: {inst}")

    fits, runtimes, best_solutions = [], [], []

    for r in range(N_RUNS_FINAL):
        seed = BASE_SEED + 100_000 * inst_idx + r
        t0 = time.perf_counter()
        best = run_ga_single_instance(inst, seed)
        rt = time.perf_counter() - t0

        fits.append(best["Fitness"])
        runtimes.append(rt)
        best_solutions.append(best)

    best_idx = int(np.argmin(fits))
    best_pick = best_solutions[best_idx]

    instance_rows.append({
        "InstanceName": inst,
        "BestFitness": float(best_pick["Fitness"]),
        "BestCmax": int(best_pick["Cmax"]),
        "BestPenaltySum": float(best_pick["PenaltySum"]),
        "BestNumUnscheduled": int(best_pick["NumUnscheduled"]),
        "HorizonT": int(best_pick["HorizonT"]),
        "Permutation": str(best_pick["Permutation"]),
        "AvgFitness_overRuns": float(np.mean(fits)),
        "StdFitness_overRuns": float(np.std(fits, ddof=1)) if len(fits) > 1 else 0.0,
        "AvgRuntimeSec_overRuns": float(np.mean(runtimes)),
        "Runs": N_RUNS_FINAL,
        "W0_NonPriority": int(W0_NONPRIORITY),
        "UsedTimeBudget": bool(USE_TIME_BUDGET),
        "TimeBudgetSecPerRun": float(TIME_BUDGET_SECONDS_PER_RUN) if USE_TIME_BUDGET else 0.0
    })

df_inst = pd.DataFrame(instance_rows)

summary_rows.append({
    "NumInstances_TestSet": len(test_instances),
    "RunsPerInstance": N_RUNS_FINAL,
    "Gmax": GMAX,
    "NoImproveLimit": NO_IMPROVE_LIMIT,
    "k": K_TOUR,
    "pc": PC,
    "pm": PM,
    "E": ELITISM_E,
    "Alpha": ALPHA,
    "Beta": BETA,
    "Rho": RHO,
    "W0_NonPriority": int(W0_NONPRIORITY),
    "UseTimeBudget": bool(USE_TIME_BUDGET),
    "TimeBudgetSecPerRun": float(TIME_BUDGET_SECONDS_PER_RUN) if USE_TIME_BUDGET else 0.0,
    "AvgBestFitness_TestSet": float(df_inst["BestFitness"].mean()),
    "StdBestFitness_TestSet": float(df_inst["BestFitness"].std(ddof=1)) if len(df_inst) > 1 else 0.0,
    "AvgBestCmax_TestSet": float(df_inst["BestCmax"].mean()),
    "AvgBestPenalty_TestSet": float(df_inst["BestPenaltySum"].mean()),
    "AvgRuntimePerInstanceSec": float(df_inst["AvgRuntimeSec_overRuns"].mean()),
    "TotalWallTimeSec_AllInstances": float(time.perf_counter() - t0_all)
})

df_sum = pd.DataFrame(summary_rows)

df_inst.to_excel(OUT_INSTANCE, index=False)
df_sum.to_excel(OUT_SUMMARY, index=False)

print("\nSaved instance-level results to:", OUT_INSTANCE)
print("Saved summary results to:", OUT_SUMMARY)
print("DONE.")