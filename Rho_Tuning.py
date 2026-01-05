import os
import pandas as pd
import numpy as np


INPUT_FILE = "82_Instances_Problem_Data.xlsx"

ALPHA = 1
BETA = 100

NUM_OPERATORS = 2
NUM_LASERS = 1

POP_SIZE = 15
SEED = 42
rng = np.random.default_rng(SEED)

T_MIN = 20

# Candidate RHO values to test
RHO_GRID = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

# Target range for penalty activation (priority unscheduled)
TARGET_PENALTY_ACTIVE_LOW = 10   # %
TARGET_PENALTY_ACTIVE_HIGH = 40  # %


if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(f"ERROR: '{INPUT_FILE}' not found.")

df_all = pd.read_excel(INPUT_FILE, engine="openpyxl")
required_cols = {"InstanceName", "Job_ID", "p_j", "L_j", "w_j"}
missing = required_cols - set(df_all.columns)
if missing:
    raise ValueError(f"ERROR: Missing columns: {missing}")

instances = df_all["InstanceName"].unique()
per_strategy = POP_SIZE // 3

print(f"Loaded: {INPUT_FILE}")
print(f"Instances: {len(instances)} | POP_SIZE: {POP_SIZE} | per_strategy: {per_strategy}")


def decode_instance(permutation, job_df, rho,
                    num_operators=NUM_OPERATORS,
                    num_lasers=NUM_LASERS,
                    alpha=ALPHA,
                    beta=BETA,
                    t_min=T_MIN):

    # Build job_map: job_id -> (pj, lj, wj)
    job_map = {}
    for _, row in job_df.iterrows():
        j = int(row["Job_ID"])
        job_map[j] = (int(row["p_j"]), int(row["L_j"]), float(row["w_j"]))

    total_work = sum(job_map[j][0] for j in job_map)

    # Capacity-aware finite horizon
    T = max(t_min, int(rho * total_work / num_operators))

    op_usage = {}
    laser_usage = {}
    schedule = {}

    for job_id in permutation:
        job_id = int(job_id)
        pj, lj, wj = job_map[job_id]

        latest_start = T - pj + 1
        placed = False

        if latest_start >= 1:
            for t in range(1, latest_start + 1):
                interval = range(t, t + pj)

                op_free = all(op_usage.get(time, 0) < num_operators for time in interval)
                if lj == 1:
                    laser_free = all(laser_usage.get(time, 0) < num_lasers for time in interval)
                else:
                    laser_free = True

                if op_free and laser_free:
                    for time in interval:
                        op_usage[time] = op_usage.get(time, 0) + 1
                        if lj == 1:
                            laser_usage[time] = laser_usage.get(time, 0) + 1
                    schedule[job_id] = t
                    placed = True
                    break

        # if not placed -> unscheduled

    # Cmax
    if schedule:
        cmax = max(schedule[j] + job_map[j][0] - 1 for j in schedule)
    else:
        cmax = 0

    all_jobs = set(job_map.keys())
    unscheduled_jobs = all_jobs - set(schedule.keys())

    penalty_sum = sum(job_map[j][2] for j in unscheduled_jobs)
    num_unscheduled = len(unscheduled_jobs)

    fitness = alpha * cmax + beta * penalty_sum
    return fitness, cmax, num_unscheduled, penalty_sum, T


def generate_initial_permutations(inst_df):
    jobs = [int(x) for x in inst_df["Job_ID"].tolist()]

    # Priority split
    prio_jobs = [int(x) for x in inst_df[inst_df["w_j"] > 0]["Job_ID"].tolist()]
    nonprio_jobs = [int(x) for x in inst_df[inst_df["w_j"] == 0]["Job_ID"].tolist()]

    perms = []

    # Random
    for _ in range(per_strategy):
        perms.append(("Random", rng.permutation(jobs).tolist()))

    # Priority-first
    for _ in range(per_strategy):
        perm_prio = rng.permutation(prio_jobs).tolist() if prio_jobs else []
        perm_nonprio = rng.permutation(nonprio_jobs).tolist() if nonprio_jobs else []
        perms.append(("Priority-First", perm_prio + perm_nonprio))

    # SPT with randomized tie-breaking
    for _ in range(per_strategy):
        shuffled = inst_df.sample(frac=1, random_state=int(rng.integers(0, 1_000_000)))
        spt_perm = shuffled.sort_values(by="p_j", kind="mergesort")["Job_ID"].tolist()
        spt_perm = [int(x) for x in spt_perm]
        perms.append(("SPT", spt_perm))

    return perms

results = []

for rho in RHO_GRID:
    total_rows = 0
    count_unscheduled = 0
    count_penalty_active = 0

    penalty_values = []
    unscheduled_values = []
    cmax_values = []
    rng = np.random.default_rng(SEED)

    for inst_name in instances:
        inst_df = df_all[df_all["InstanceName"] == inst_name].copy()
        perms = generate_initial_permutations(inst_df)

        for strat, perm in perms:
            fitness, cmax, num_uns, penalty_sum, T_used = decode_instance(perm, inst_df, rho=rho)

            total_rows += 1
            if num_uns > 0:
                count_unscheduled += 1
            if penalty_sum > 0:
                count_penalty_active += 1

            penalty_values.append(penalty_sum)
            unscheduled_values.append(num_uns)
            cmax_values.append(cmax)

    pct_unscheduled = 100 * count_unscheduled / total_rows
    pct_penalty_active = 100 * count_penalty_active / total_rows

    results.append({
        "RHO": rho,
        "TotalSolutions": total_rows,
        "Pct_NumUnscheduled_GT0": pct_unscheduled,
        "Pct_PenaltySum_GT0": pct_penalty_active,
        "Avg_NumUnscheduled": float(np.mean(unscheduled_values)),
        "Avg_PenaltySum": float(np.mean(penalty_values)),
        "Avg_Cmax": float(np.mean(cmax_values)),
        "Median_PenaltySum": float(np.median(penalty_values)),
        "Max_PenaltySum": float(np.max(penalty_values))
    })

    print(f"rho={rho:.2f} | unscheduled%={pct_unscheduled:.1f} | penaltyActive%={pct_penalty_active:.1f}")


summary = pd.DataFrame(results)

target_mid = (TARGET_PENALTY_ACTIVE_LOW + TARGET_PENALTY_ACTIVE_HIGH) / 2

summary["PenaltyDistToTarget"] = (summary["Pct_PenaltySum_GT0"] - target_mid).abs()


within = summary[
    (summary["Pct_PenaltySum_GT0"] >= TARGET_PENALTY_ACTIVE_LOW) &
    (summary["Pct_PenaltySum_GT0"] <= TARGET_PENALTY_ACTIVE_HIGH)
].copy()

if len(within) > 0:
    best_row = within.sort_values(by=["PenaltyDistToTarget", "Pct_NumUnscheduled_GT0"]).iloc[0]
    reason = "within target penalty-activation range"
else:
    best_row = summary.sort_values(by=["PenaltyDistToTarget", "Pct_NumUnscheduled_GT0"]).iloc[0]
    reason = "closest to target penalty-activation rate"

recommended_rho = float(best_row["RHO"])

print("\n--- RECOMMENDATION ---")
print(f"Recommended RHO = {recommended_rho:.2f} ({reason})")
print(best_row[["RHO", "Pct_NumUnscheduled_GT0", "Pct_PenaltySum_GT0", "Avg_NumUnscheduled", "Avg_PenaltySum"]])


out_name = "RHO_Tuning_Summary.xlsx"
summary.to_excel(out_name, index=False)
print(f"\nSaved tuning table to: {out_name}")