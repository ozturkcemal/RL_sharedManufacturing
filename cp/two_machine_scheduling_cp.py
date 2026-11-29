"""
Compare CP optimization against RL (PPO) results.

Reads the RL evaluation workbook (one sheet per episode with input columns
Order, Type, Ui, Due Date, p0, p1 and RL result columns), solves each episode
with the CP model, and writes a new workbook comparing CP vs RL for every
episode plus a summary sheet.

Mapping:
    Type 0 -> Agent A  (tardiness-penalized)
    Type 1 -> Agent B  (must finish before makespan / Cmax)
    Ui      -> amount
    p0      -> per-unit process time on machine 1
    p1      -> per-unit process time on machine 2
"""

from docplex.cp.model import *
import time
import os
from docplex.cp.config import context
# Path to the CP Optimizer executable (IBM ILOG CPLEX Optimization Studio 22.1.1); adjust for your installation
context.solver.local.execfile = "/Applications/CPLEX_Studio2211/cpoptimizer/bin/arm64_osx/cpoptimizer"
import pandas as pd
import openpyxl
from openpyxl.utils.dataframe import dataframe_to_rows


INPUT_FILE  = "data/evaluation_results_PPO_2facility_2agent_meanDi.xlsx"   # run from the repository root
OUTPUT_FILE = "results/comparison_CP_vs_RL_with_times.xlsx"
PROGRESS_FILE = "results/comparison_CP_vs_RL_with_times_progress.csv"   # one row appended per solved instance
MACHINE_NUMBER = 2


# ---------------------------------------------------------------------------
# Job container
# ---------------------------------------------------------------------------
class Job:
    def __init__(self, job_id, agent, amount, process_time, due_date):
        self.job_id = job_id
        self.agent = agent                      # "A" (Type 0) or "B" (Type 1)
        self.amount = amount                    # Ui
        self.process_time = process_time        # [p0, p1]
        self.total_time = amount * max(process_time)
        self.due_date = due_date


def build_jobs_from_df(df):
    """Turn one episode's input rows into a list of Job objects."""
    jobs = []
    for _, row in df.iterrows():
        agent = "A" if int(row["Type"]) == 0 else "B"
        jobs.append(Job(
            job_id=int(row["Order"]),
            agent=agent,
            amount=int(row["Ui"]),
            process_time=[int(row["p0"]), int(row["p1"])],
            due_date=float(row["Due Date"]),
        ))
    return jobs


# ---------------------------------------------------------------------------
# CP model (same formulation, returns schedule + the two comparison metrics)
# ---------------------------------------------------------------------------
def CP_opt(job_list):
    job_number = len(job_list)
    machine_number = MACHINE_NUMBER

    x, u, T = {}, {}, {}
    mdl = CpoModel(name="splitting")

    # horizon: sum of all longest durations is a safe upper bound
    horizon = sum(j.total_time for j in job_list) + 1
    makespan = interval_var(name="makespan", start=(0, horizon), end=(0, horizon), size=0)

    for i in range(job_number):
        T[i] = integer_var(name='T_{}'.format(i + 1), min=0, max=10000)
        for j in range(machine_number):
            max_size = job_list[i].amount * job_list[i].process_time[j]
            x[i, j] = interval_var(
                name='x_{}_{}'.format(i + 1, j + 1),
                start=(0, horizon), end=(0, horizon),
                optional=True, size=(0, max_size))
            u[i, j] = integer_var(
                name='u_{}_{}'.format(i + 1, j + 1),
                min=0, max=job_list[i].amount)

    for i in range(job_number):
        for j in range(machine_number):
            mdl.add(size_of(x[i, j]) == job_list[i].process_time[j] * u[i, j])
            mdl.add(presence_of(x[i, j]) == (u[i, j] >= 1))

    for i in range(job_number):
        mdl.add(sum(u[i, j] for j in range(machine_number)) == job_list[i].amount)

    for j in range(machine_number):
        seq = sequence_var([x[i, j] for i in range(job_number)],
                           types=[k for k in range(job_number)])
        mdl.add(no_overlap(seq))

    for i in range(job_number):
        if job_list[i].agent == "A":
            for j in range(machine_number):
                mdl.add(T[i] >= end_of(x[i, j]) - job_list[i].due_date)
        else:  # agent B
            for j in range(machine_number):
                mdl.add(end_before_start(x[i, j], makespan))

    mdl.minimize(0.8 * mdl.sum(T[i] for i in range(job_number)) + 0.2 * end_of(makespan))

    t0 = time.perf_counter()
    msol = mdl.solve(LogVerbosity="Quiet")
    wall_time = time.perf_counter() - t0          # wall-clock time incl. starting the solver (s)
    solve_status = msol.get_solve_status()         # "Optimal" when optimality is proven
    solve_time = msol.get_solve_time()             # time reported by CP Optimizer (s)
    try:
        obj_gap = msol.get_objective_gap()         # 0 when optimality is proven
    except Exception:
        obj_gap = None

    # --- extract schedule ---
    result = []
    for i in range(job_number):
        for j in range(machine_number):
            sol = msol.get_var_solution(x[i, j])
            if sol.is_present():
                result.append([job_list[i].job_id, job_list[i].agent, j + 1,
                               sol.get_start(), sol.get_size(), sol.get_end()])
    schedule = pd.DataFrame(
        result, columns=['Order', 'Type', 'Machine', 'Start', 'Duration', 'Finish'])

    # --- comparison metrics ---
    # Total tardiness over Type-0 (Agent A) jobs
    total_tardiness = sum(msol[T[i]] for i in range(job_number)
                          if job_list[i].agent == "A")
    # Cmax over Type-1 (Agent B) jobs = latest finish among B jobs
    b_finishes = [schedule[schedule['Order'] == job_list[i].job_id]['Finish'].max()
                  for i in range(job_number) if job_list[i].agent == "B"]
    cmax_typeB = max([f for f in b_finishes if pd.notna(f)] or [0])

    return schedule, total_tardiness, cmax_typeB, solve_status, solve_time, wall_time, obj_gap


# ---------------------------------------------------------------------------
# Main: loop over every Episode_* sheet, solve, write comparison workbook
# ---------------------------------------------------------------------------
def main():
    xls = pd.ExcelFile(INPUT_FILE)
    episode_sheets = [s for s in xls.sheet_names if s.lower().startswith("episode")]

    # read RL summary if present
    rl_summary = None
    if "Summary" in xls.sheet_names:
        rl_summary = pd.read_excel(INPUT_FILE, sheet_name="Summary")

    summary_rows = []
    per_episode_schedules = {}

    run_start = time.perf_counter()
    n_total = len(episode_sheets)
    for k, sheet in enumerate(episode_sheets, start=1):
        df = xls.parse(sheet)   # reuse the open workbook instead of re-reading the file for every episode
        ep_num = int(''.join(ch for ch in sheet if ch.isdigit()))

        jobs = build_jobs_from_df(df[['Order', 'Type', 'Ui', 'Due Date', 'p0', 'p1']])
        print("[{}/{}] solving {} ...  (elapsed {:.1f} min)".format(
            k, n_total, sheet, (time.perf_counter() - run_start) / 60), flush=True)
        schedule, cp_tardiness, cp_cmax, cp_status, cp_time, cp_wall, cp_gap = CP_opt(jobs)
        per_episode_schedules[sheet] = schedule

        # RL metrics from the summary sheet
        rl_cmax = rl_tard = None
        if rl_summary is not None:
            row = rl_summary[rl_summary['Episode'] == ep_num]
            if not row.empty:
                rl_cmax = row['Final Cmax (Type 1)'].values[0]
                rl_tard = row['Total Tardiness (Type 0)'].values[0]

        summary_rows.append({
            'Episode': ep_num,
            'CP_Cmax (Type 1)': cp_cmax,
            'RL_Cmax (Type 1)': rl_cmax,
            'CP_Tardiness (Type 0)': cp_tardiness,
            'RL_Tardiness (Type 0)': rl_tard,
            'Cmax_diff (RL-CP)': (rl_cmax - cp_cmax) if rl_cmax is not None else None,
            'Tardiness_diff (RL-CP)': (rl_tard - cp_tardiness) if rl_tard is not None else None,
            'CP_Status': cp_status,
            'CP_SolveTime_s': cp_time,
            'CP_WallTime_s': cp_wall,
            'CP_ObjGap': cp_gap,
        })
        # save each instance as soon as it is solved, so a long run that stops early keeps its results
        pd.DataFrame([summary_rows[-1]]).to_csv(PROGRESS_FILE, mode='a', index=False,
                                                header=not os.path.exists(PROGRESS_FILE))
        print("Episode {:>2}:  CP Cmax={}, CP Tardiness={}  |  RL Cmax={}, RL Tardiness={}  |  CP {} in {:.3f}s".format(
            ep_num, cp_cmax, cp_tardiness, rl_cmax, rl_tard, cp_status, cp_time), flush=True)

    summary_df = pd.DataFrame(summary_rows).sort_values('Episode')

    # --- write everything to one workbook ---
    with pd.ExcelWriter(OUTPUT_FILE, engine='openpyxl') as writer:
        summary_df.to_excel(writer, sheet_name='Comparison_Summary', index=False)
        for sheet, sched in per_episode_schedules.items():
            ep_num = int(''.join(ch for ch in sheet if ch.isdigit()))
            sched.to_excel(writer, sheet_name='CP_Episode_{}'.format(ep_num), index=False)

    print("\nCP solve status counts:", summary_df["CP_Status"].value_counts().to_dict())
    print("CP solve time (s): mean {:.3f}, median {:.3f}, max {:.3f}".format(
        summary_df["CP_SolveTime_s"].mean(), summary_df["CP_SolveTime_s"].median(), summary_df["CP_SolveTime_s"].max()))
    print("\nWrote results to", OUTPUT_FILE)


if __name__ == "__main__":
    main()
