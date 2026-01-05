EMU654 – Heuristic Methods for Optimization
Project: Synchronized Dual-Resource Job Shop Scheduling Problem

Author: Ayse Melisa Ozdemir
University: Hacettepe University

-------------------------------------------------
1. Project Description
-------------------------------------------------
This repository contains the full implementation of a permutation-based
Genetic Algorithm (GA) and an exact OR-Tools CP-SAT model for a synchronized
dual-resource job shop scheduling problem with priority penalties.

Each job requires one operator and optionally one laser device simultaneously.
Priority jobs are handled via soft penalty costs.

-------------------------------------------------
2. File Structure
-------------------------------------------------
GA_Final.py              : Main Genetic Algorithm implementation
InitialSolution.py      : Initial population construction
dataset.py              : Benchmark preprocessing and data generation
ortools_matmodel.py     : Exact CP-SAT mathematical model
ParameterTuning.py      : GA parameter tuning experiments
Rho_Tuning.py           : Horizon scaling parameter analysis
82_Instances_Problem_Data.xlsx : Benchmark instances
jobshop.xlsx            : Original benchmark source

-------------------------------------------------
3. Requirements
-------------------------------------------------
Python 3.10 or higher

Required libraries:
- numpy
- pandas
- ortools
- matplotlib

-------------------------------------------------
4. How to Run
-------------------------------------------------

Step 1: Install dependencies
pip install numpy pandas ortools matplotlib

Step 2: Run Genetic Algorithm
python GA_Final.py

Step 3: Run exact CP-SAT model
python ortools_matmodel.py

Optional:
python ParameterTuning.py
python Rho_Tuning.py

-------------------------------------------------
5. Reproducibility
-------------------------------------------------
All experiments use fixed random seeds.
The same dataset and objective parameters are used for both GA and CP-SAT.