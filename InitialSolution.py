
import os                         
import math                       
import numpy as np                
import pandas as pd               

SEED = 42                         # Fixed seed for reproducibility of the initial population.
rng = np.random.default_rng(SEED) # Random generator instance used throughout the script.

#Population settings
POP_SIZE = 15                     # Total number of individuals per instance.
NUM_RANDOM = POP_SIZE // 3        # Number of Random individuals.
NUM_PRIORITY = POP_SIZE // 3      # Number of Priority-First individuals.
NUM_SPT = POP_SIZE - NUM_RANDOM - NUM_PRIORITY  # Number of SPT-based individuals.

# Decoder / model parameters
ALPHA = 1                         # Weight of makespan (Cmax) in the fitness function.
BETA = 100                        # Weight of penalty sum in the fitness function.
NUM_OPERATORS = 2                 # Operator capacity K.
NUM_LASERS = 1                    # Laser capacity R.
RHO = 0.90                        # Tuned scaling factor used to compute the finite horizon T.
T_MIN = 20                        # Minimum horizon safeguard to avoid excessively small T values.

# SPT bucket parameters
SPT_DELTA_START = 1               # Initial tie threshold (strict SPT behavior).
SPT_DELTA_MAX = 20                # Maximum tie threshold (controls relaxation of bucket grouping).
TRIES_PER_DELTA = 500             # Maximum trials per delta value to fill required SPT individuals.
FALLBACK_MAX_TRIES = 5000         # Maximum trials for fallback perturbation if bucket shuffling is insufficient.
FALLBACK_RADIUS = 2               # Neighborhood radius used in local swaps (keeps SPT bias).
FALLBACK_SWAPS = 2                # Number of local swaps applied in fallback perturbation.

# Files
DATA_FILE = "82_Instances_Problem_Data.xlsx"         
OUT_FILE = "InitialSolutions_FINAL_WithMetrics.xlsx" 

if not os.path.exists(DATA_FILE):                   # Verifies that the dataset file exists before reading.
    raise FileNotFoundError(f"ERROR: '{DATA_FILE}' not found.")

df_data = pd.read_excel(DATA_FILE, engine="openpyxl") # Reads the dataset into a DataFrame.

required_cols = {"InstanceName", "Job_ID", "p_j", "L_j", "w_j"} # Required columns for permutation generation and decoding.
missing = required_cols - set(df_data.columns)                 # Identifies missing required columns.
if missing:
    raise ValueError(f"ERROR: Missing columns in dataset: {missing}")

instances = df_data["InstanceName"].unique()        # Extracts instance identifiers to iterate instance-by-instance.
print(f"Loaded {len(instances)} instances.")        


def build_maps(inst_df):
    job_ids = [int(x) for x in inst_df["Job_ID"].unique()] # Extracts the list of jobs (IDs) for permutation generation.
    p_map = {int(r["Job_ID"]): int(r["p_j"]) for _, r in inst_df.iterrows()}  #job -> processing time p_j.
    l_map = {int(r["Job_ID"]): int(r["L_j"]) for _, r in inst_df.iterrows()}  #job -> laser requirement L_j (0/1).
    w_map = {int(r["Job_ID"]): float(r["w_j"]) for _, r in inst_df.iterrows()}#job -> penalty weight w_j.
    return job_ids, p_map, l_map, w_map

# Decoder
def decode_instance(permutation, p_map, l_map, w_map):
    total_work = sum(p_map[j] for j in p_map)                # Computes total workload Σ p_j for the instance.
    T = max(T_MIN, int(RHO * total_work / NUM_OPERATORS))    # Computes finite horizon T using rho and operator capacity.

    op_usage = {}        # Time-indexed operator usage profile: op_usage[t] = number of operators used at time t.
    laser_usage = {}     # Time-indexed laser usage profile: laser_usage[t] = number of lasers used at time t.
    schedule = {}        # Schedule dictionary: schedule[j] = start time assigned to job j.

    # Iterates jobs in permutation order (permutation-decoding approach).
    for job in permutation:
        pj = p_map[job]  # Retrieves processing time for job j.
        lj = l_map[job]  # Retrieves laser requirement for job j.

        latest_start = T - pj + 1  # Latest feasible start time ensuring completion within horizon T.
        if latest_start < 1:
            continue               # Job cannot fit into the horizon; it remains unscheduled.

        # Earliest-start (left-shift) policy: scans candidate start times from 1 to latest_start.
        for t in range(1, latest_start + 1):
            interval = range(t, t + pj)  # Time interval occupied by job if started at t.

            # Operator feasibility check over the interval.
            if not all(op_usage.get(tt, 0) < NUM_OPERATORS for tt in interval):
                continue

            # Laser feasibility check over the interval (only if the job requires a laser).
            if lj == 1 and not all(laser_usage.get(tt, 0) < NUM_LASERS for tt in interval):
                continue

            # Commits the job: updates resource usage profiles and stores start time.
            for tt in interval:
                op_usage[tt] = op_usage.get(tt, 0) + 1
                if lj == 1:
                    laser_usage[tt] = laser_usage.get(tt, 0) + 1

            schedule[job] = t  # Records the start time for job j.
            break              # Stops at the earliest feasible start time.

    # Computes makespan Cmax over scheduled jobs (0 if no job is scheduled).
    cmax = max((schedule[j] + p_map[j] - 1) for j in schedule) if schedule else 0

    # Identifies unscheduled jobs as those absent from the schedule.
    unscheduled = set(p_map.keys()) - set(schedule.keys())

    num_unscheduled = len(unscheduled)             # Counts the number of unscheduled jobs.
    penalty_sum = sum(w_map[j] for j in unscheduled) # Computes penalty sum over unscheduled jobs.

    fitness = ALPHA * cmax + BETA * penalty_sum    # Computes fitness = alpha*Cmax + beta*PenaltySum.

    return float(fitness), int(cmax), int(num_unscheduled), float(penalty_sum), int(T)


# Permutation strategies
def random_perm(job_ids):
    perm = job_ids[:]  # Creates a copy to avoid modifying the original list.
    rng.shuffle(perm)  # Produces a random permutation.
    return perm


def priority_first_perm(job_ids, w_map):
    priority = [j for j in job_ids if w_map.get(j, 0) > 0] # Priority jobs: w_j > 0.
    nonpri = [j for j in job_ids if w_map.get(j, 0) == 0]  # Non-priority jobs: w_j = 0.
    rng.shuffle(priority)  # Randomizes the order within the priority group.
    rng.shuffle(nonpri)    # Randomizes the order within the non-priority group.
    return priority + nonpri # Concatenates groups to enforce Priority-First ordering.


def build_spt_buckets(job_ids, p_map, delta):
    ordered = sorted(job_ids, key=lambda j: p_map[j]) # SPT baseline ordering by processing time.
    buckets = []                                      # Stores groups of approximately tied jobs.
    current = [ordered[0]]                            # Initializes the first bucket.

    for j in ordered[1:]:
        # Adds to the current bucket if processing time difference is within delta.
        if abs(p_map[j] - p_map[current[-1]]) <= delta:
            current.append(j)
        else:
            buckets.append(current) # Closes the current bucket.
            current = [j]           # Starts a new bucket.
    buckets.append(current)         # Appends the last bucket.
    return buckets


def theoretical_unique_count(buckets):
    prod = 1
    # Upper bound on distinct permutations generated by shuffling within buckets only.
    for b in buckets:
        prod *= math.factorial(len(b))
    return prod


def spt_perm_from_buckets(buckets):
    perm = []
    # Shuffles within each bucket while preserving bucket order (SPT bias retained).
    for b in buckets:
        bb = b[:]
        rng.shuffle(bb)
        perm.extend(bb)
    return perm


def spt_local_perturb(base_perm):
    perm = base_perm[:]  # Copies the baseline SPT permutation.
    n = len(perm)
    # Applies a small number of local swaps to generate additional distinct SPT-biased individuals.
    for _ in range(FALLBACK_SWAPS):
        i = int(rng.integers(0, n))
        j = i + int(rng.integers(-FALLBACK_RADIUS, FALLBACK_RADIUS + 1))
        j = max(0, min(n - 1, j))
        if i != j:
            perm[i], perm[j] = perm[j], perm[i]
    return perm


# Initial population generation
rows = []  # Collects output rows for Excel export.

for inst in instances:
    inst_df = df_data[df_data["InstanceName"] == inst] # Filters data for the current instance.
    job_ids, p_map, l_map, w_map = build_maps(inst_df) # Builds lookup maps needed by heuristics and decoder.

    seen = set() # Tracks permutations to enforce uniqueness within the 15 individuals.

    def add_unique(perm, container):
        key = tuple(perm) # Tuple representation enables hashing and membership checks in a set.
        if key not in seen:
            seen.add(key)
            container.append(perm)
            return True
        return False

    random_sols, priority_sols = [], [] # Strategy-specific containers.

    # Generates 5 unique Random individuals.
    while len(random_sols) < NUM_RANDOM:
        add_unique(random_perm(job_ids), random_sols)

    # Generates 5 unique Priority-First individuals.
    while len(priority_sols) < NUM_PRIORITY:
        add_unique(priority_first_perm(job_ids, w_map), priority_sols)

    base_spt = sorted(job_ids, key=lambda j: p_map[j]) # Baseline SPT order used for fallback perturbations.
    spt_sols = []
    delta = SPT_DELTA_START

    # Generates 5 unique SPT-biased individuals using adaptive bucket shuffling.
    while len(spt_sols) < NUM_SPT and delta <= SPT_DELTA_MAX:
        buckets = build_spt_buckets(job_ids, p_map, delta)

        # Skips delta values that cannot theoretically produce enough unique permutations.
        if theoretical_unique_count(buckets) < (NUM_SPT - len(spt_sols)):
            delta += 1
            continue

        attempts = 0
        while len(spt_sols) < NUM_SPT and attempts < TRIES_PER_DELTA:
            attempts += 1
            add_unique(spt_perm_from_buckets(buckets), spt_sols)

        if len(spt_sols) < NUM_SPT:
            delta += 1

    # Fallback: generates remaining SPT-biased individuals using local perturbations of the baseline SPT order.
    attempts = 0
    while len(spt_sols) < NUM_SPT and attempts < FALLBACK_MAX_TRIES:
        attempts += 1
        add_unique(spt_local_perturb(base_spt), spt_sols)

    population = (
        [("Random", p) for p in random_sols] +
        [("Priority-First", p) for p in priority_sols] +
        [("SPT-Bucket", p) for p in spt_sols]
    ) # Combines strategy groups to form the 15-individual initial population.

    # Decodes and evaluates each individual; stores results as one row per individual.
    for idx, (strategy, perm) in enumerate(population, start=1):
        fitness, cmax, nu, ps, T = decode_instance(perm, p_map, l_map, w_map)

        rows.append({
            "InstanceName": inst,
            "Strategy": strategy,
            "IndividualID": idx,
            "Permutation": str(perm),
            "Fitness": fitness,
            "Cmax": cmax,
            "NumUnscheduled": nu,
            "PenaltySum": ps,
            "HorizonT": T,
            "Alpha": ALPHA,
            "Beta": BETA,
            "Rho": RHO
        })

    print(f"Instance {inst}: 15 evaluated initial solutions generated.") 

df_out = pd.DataFrame(rows)           
df_out.to_excel(OUT_FILE, index=False)
print(f"\nSaved file: {OUT_FILE}")     