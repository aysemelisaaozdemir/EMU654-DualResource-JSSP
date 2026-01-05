import os
import time
import numpy as np
import pandas as pd
from ortools.sat.python import cp_model

DATA_FILE = "82_Instances_Problem_Data.xlsx"
OUT_INSTANCE = "ORTOOLS_TestSet_InstanceResults.xlsx"
OUT_SUMMARY  = "ORTOOLS_TestSet_Summary.xlsx"

ALPHA = 1
BETA  = 100

NUM_OPERATORS = 2   # K
NUM_LASERS    = 1   # R

RHO   = 0.90
T_MIN = 20


W0_NONPRIORITY = 2  


TIME_LIMIT_SEC = 30  # per instance
NUM_WORKERS = 8      # parallelism


if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(f"ERROR: '{DATA_FILE}' not found.")

df_data = pd.read_excel(DATA_FILE, engine="openpyxl")


all_instances = sorted(df_data["InstanceName"].unique().tolist())
tuning_instances = all_instances[:3]
test_instances = all_instances[3:]

print(f"Total instances: {len(all_instances)} | Tuning: {len(tuning_instances)} | Test: {len(test_instances)}")



def build_maps(inst_df):
    # This code builds job parameter maps for fast access.
    job_ids = [int(x) for x in inst_df["Job_ID"].unique()]
    p = {int(r["Job_ID"]): int(r["p_j"]) for _, r in inst_df.iterrows()}
    L = {int(r["Job_ID"]): int(r["L_j"]) for _, r in inst_df.iterrows()}
    w = {int(r["Job_ID"]): int(r["w_j"]) for _, r in inst_df.iterrows()}
    return job_ids, p, L, w

def compute_horizon(p_map):
    # This code computes the same finite horizon used by the GA decoder.
    total_work = sum(p_map[j] for j in p_map)
    T = max(T_MIN, int(RHO * total_work / NUM_OPERATORS))
    return int(T)

def solve_instance(instance_name):
    # This code builds and solves the CP-SAT model for one instance.

    inst_df = df_data[df_data["InstanceName"] == instance_name].copy()
    job_ids, p, L, w = build_maps(inst_df)

    T = compute_horizon(p)

    model = cp_model.CpModel()


    # This code defines y[j] as the scheduling decision (1 if job j is scheduled).
    y = {j: model.NewBoolVar(f"y_{j}") for j in job_ids}

    # This code defines start times within the horizon domain.
    s = {j: model.NewIntVar(0, T, f"s_{j}") for j in job_ids}

    # This code defines end times and optional intervals for cumulative constraints.
    e = {}
    intervals_op = []
    intervals_laser = []

    for j in job_ids:
        pj = p[j]

        # This code defines end time variable.
        e[j] = model.NewIntVar(0, T, f"e_{j}")

        # This code enforces e[j] = s[j] + p_j.
        model.Add(e[j] == s[j] + pj)

        # This code forces scheduled jobs to fit into the horizon.
        model.Add(e[j] <= T).OnlyEnforceIf(y[j])

        # This code creates an optional interval for operator capacity.
        interval_j = model.NewOptionalIntervalVar(s[j], pj, e[j], y[j], f"int_op_{j}")
        intervals_op.append(interval_j)

        # This code creates an optional interval for laser capacity (only when L_j = 1).
        if L[j] == 1:
            interval_l = model.NewOptionalIntervalVar(s[j], pj, e[j], y[j], f"int_laser_{j}")
            intervals_laser.append(interval_l)


    # This code enforces operator capacity via a cumulative constraint.
    model.AddCumulative(intervals_op, [1]*len(intervals_op), NUM_OPERATORS)

    # This code enforces laser capacity via another cumulative constraint.
    if len(intervals_laser) > 0:
        model.AddCumulative(intervals_laser, [1]*len(intervals_laser), NUM_LASERS)


    # This code defines an effective end time that becomes 0 if the job is not scheduled.
    e_eff = {}
    for j in job_ids:
        e_eff[j] = model.NewIntVar(0, T, f"e_eff_{j}")
        model.AddMultiplicationEquality(e_eff[j], [e[j], y[j]])

    Cmax = model.NewIntVar(0, T, "Cmax")
    model.AddMaxEquality(Cmax, [e_eff[j] for j in job_ids])

 
    # This code uses an adjusted weight w'_j to avoid the degenerate "schedule nothing" optimum.
    # w'_j = w_j if w_j>0 else w0.
    penalty_terms = []
    for j in job_ids:
        w_eff = w[j] if w[j] > 0 else W0_NONPRIORITY
        # This code adds w'_j*(1 - y_j) as a linear penalty term.
        penalty_terms.append(w_eff * (1 - y[j]))

    PenaltySum = model.NewIntVar(0, 10**9, "PenaltySum")
    model.Add(PenaltySum == sum(penalty_terms))


    # This code minimizes the same fitness structure as the GA.
    # Fitness = alpha*Cmax + beta*PenaltySum
    Fitness = model.NewIntVar(0, 10**9, "Fitness")
    model.Add(Fitness == ALPHA * Cmax + BETA * PenaltySum)
    model.Minimize(Fitness)


    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = TIME_LIMIT_SEC
    solver.parameters.num_search_workers = NUM_WORKERS

    t0 = time.perf_counter()
    status = solver.Solve(model)
    runtime = time.perf_counter() - t0

    status_name = solver.StatusName(status)

    best_fitness = int(solver.Value(Fitness)) if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None
    best_cmax = int(solver.Value(Cmax)) if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None
    best_pen = int(solver.Value(PenaltySum)) if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None
    num_uns = int(sum(1 - solver.Value(y[j]) for j in job_ids)) if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None

    return {
        "InstanceName": instance_name,
        "Status": status_name,
        "Fitness": best_fitness,
        "Cmax": best_cmax,
        "PenaltySum": best_pen,
        "NumUnscheduled": num_uns,
        "HorizonT": T,
        "Alpha": ALPHA,
        "Beta": BETA,
        "Rho": RHO,
        "W0_NonPriority": W0_NONPRIORITY,
        "TimeLimitSec": TIME_LIMIT_SEC,
        "RuntimeSec": float(runtime)
    }


rows = []
t0_all = time.perf_counter()

for idx, inst in enumerate(test_instances, start=1):
    print(f"Solving instance: {inst}")
    res = solve_instance(inst)
    rows.append(res)
    print(f"Solved {idx} / {len(test_instances)} test instances")

df_inst = pd.DataFrame(rows)

df_sum = pd.DataFrame([{
    "NumInstances_TestSet": len(test_instances),
    "Alpha": ALPHA,
    "Beta": BETA,
    "Rho": RHO,
    "W0_NonPriority": W0_NONPRIORITY,
    "TimeLimitSec": TIME_LIMIT_SEC,
    "AvgFitness_TestSet": float(df_inst["Fitness"].mean()),
    "StdFitness_TestSet": float(df_inst["Fitness"].std(ddof=1)),
    "AvgCmax_TestSet": float(df_inst["Cmax"].mean()),
    "AvgPenalty_TestSet": float(df_inst["PenaltySum"].mean()),
    "AvgNumUnscheduled_TestSet": float(df_inst["NumUnscheduled"].mean()),
    "AvgRuntimeSec_TestSet": float(df_inst["RuntimeSec"].mean()),
    "TotalWallTimeSec_AllInstances": float(time.perf_counter() - t0_all),
    "FeasibleCount": int((df_inst["Status"].isin(["OPTIMAL", "FEASIBLE"])).sum())
}])

df_inst.to_excel(OUT_INSTANCE, index=False)
df_sum.to_excel(OUT_SUMMARY, index=False)

print("\nSaved instance-level results to:", OUT_INSTANCE)
print("Saved summary results to:", OUT_SUMMARY)
print("DONE.")