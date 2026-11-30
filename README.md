# Reinforcement Learning for Multi-Agent Scheduling in Manufacturing-as-a-Service Systems

Code and data for the paper

> U. Avci, E. Duran, C. Ozturk. *Reinforcement Learning for Multi-Agent Scheduling in Manufacturing-as-a-Service Systems.* Submitted to the 19th IFAC Symposium on Information Control Problems in Manufacturing (INCOM 2027), Nantes, France.

## Problem

Two facilities (k = 0, 1) and N = 12 jobs per instance. Each job j has U_j units, unit processing times p_{j,0} and p_{j,1}, a due date d_j and an agent type. Units of a job can be split between the facilities (lot streaming): x_j units on facility 0 and U_j - x_j on facility 1. Agent Type 0 minimises total tardiness, Agent Type 1 minimises its makespan; the joint objective is F = w * sum T_j + (1 - w) * Cmax^1 with w = 0.8.

The paper compares a PPO policy with deterministic job ordering (Agent Type 0 jobs by EDD, then Agent Type 1 jobs by SPT; PPO decides the split x_j) against optimal solutions of a constraint programming (CP) model on 1,000 test instances.

## Repository structure

| Folder / file | Content | Paper |
|---|---|---|
| `rl/INCOM27_RL.py` | RL environment (RL-based and deterministic ordering), PPO training and evaluation | Sections 4, 5 |
| `data/evaluation_results_PPO_2facility_2agent_meanDi.xlsx` | The 1,000 test instances and the PPO results (deterministic ordering) | Section 5 |
| `cp/two_machine_scheduling_cp.py` | Reduced CP model (IBM ILOG CP Optimizer) solving the same 1,000 instances | Section 3.3, Section 5 |
| `data/paired_RL_vs_deterministic.xlsx` | Per-instance results of the RL-based and the deterministic ordering on the 1,000 test instances | Section 5, Table 1, Fig. 3 |
| `results/comparison_CP_vs_RL_with_times.xlsx` | CP optimum vs PPO per instance, with CP solve status and time | Section 5, Fig. 4 |
| `figures/` | Figures of the paper; `gap_ecdf.py` reproduces Fig. 4 | Figs. 1, 2, 4 |
| `earlier_runs/` | Earlier experiments and code versions (test runs, previous policy versions), not reported in the paper | – |

## Data format

`data/evaluation_results_PPO_2facility_2agent_meanDi.xlsx` has one sheet per instance (`Episode_1` ... `Episode_1000`) and a `Summary` sheet.
Each episode sheet lists the 12 jobs in the order the policy scheduled them:

| Column | Meaning |
|---|---|
| `Order` | job index j |
| `Type` | agent type (0: tardiness, 1: makespan) |
| `Ui` | number of units U_j |
| `Due Date` | due date d_j |
| `p0`, `p1` | unit processing times on facility 0 and 1 |
| `x0`, `x1` | units assigned by the policy to facility 0 and 1 |
| `Load0`, `Load1` | facility completion times after scheduling the job |
| `Job_Comp` | completion time C_j |
| `Cmax1` | current makespan of Agent Type 1 |
| `Tardiness` | tardiness of the job (Type 0 jobs) |
| `d_Makespan`, `Reward` | makespan increment and step reward |

`data/paired_RL_vs_deterministic.xlsx` has one row per test instance with the makespan of Agent Type 1 (`RL_Cmax (Type 1)`, `Det_Cmax (Type 1)`) and the total tardiness of Agent Type 0 (`RL_Tardiness (Type 0)`, `Det_Tardiness (Type 0)`) under the RL-based and the deterministic ordering. The deterministic columns are identical to the PPO results in `data/evaluation_results_PPO_2facility_2agent_meanDi.xlsx`.

`results/comparison_CP_vs_RL_with_times.xlsx`, sheet `Comparison_Summary`, has one row per instance with the makespan (Type 1) and total tardiness (Type 0) of CP and PPO, their differences, and `CP_Status` (all `Optimal`), `CP_SolveTime_s` (solver time), `CP_WallTime_s` and `CP_ObjGap`. Sheets `CP_Episode_k` give the optimal CP schedule of each instance.

## Reproducing the results

Run all commands from the repository root.

```bash
pip install -r requirements.txt

# PPO training (5x10^6 timesteps for each ordering mode) and evaluation on the
# 1,000 test instances; writes evaluation_results_rl_ordering.xlsx,
# evaluation_results_deterministic_ordering.xlsx and learning_curves_comparison.png
python3 rl/INCOM27_RL.py

# CP optimum and solve times for the 1,000 instances (requires IBM ILOG CP Optimizer;
# set the executable path at the top of the script)
python3 cp/two_machine_scheduling_cp.py

# Fig. 4: relative gap between PPO and the CP optimum
python3 figures/gap_ecdf.py
```

Seeds: training 42, evaluation 2024, learning-curve evaluation 777. The evaluation seed regenerates exactly the 1,000 test instances in `data/`.

Hardware used in the paper: CP Optimizer 22.1.1 on an Apple MacBook Pro (M3 Pro, 12-core CPU, 36 GB RAM); RL training and evaluation on a laptop with an Intel Core i7-1255U and 32 GB RAM.
