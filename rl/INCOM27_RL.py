import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3 import A2C
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback

DEFAULT_TRAIN_SEED = 42          # base seed for the n_envs training workers
DEFAULT_EVAL_SEED = 2024         # seed for the final (e.g. 1000-episode) evaluate() runs
DEFAULT_CURVE_EVAL_SEED = 777    # seed for LearningCurveCallback's periodic in-training eval


class SchedulingEnv(gym.Env):

    def __init__(self, N=12, K=2, alpha=0.8, beta=0.2,
                 invalid_penalty=2.0, ordering_mode="rl", seed=None,
                 lookahead=2):
        super(SchedulingEnv, self).__init__()

        assert ordering_mode in ("rl", "deterministic"), \
            "ordering_mode must be 'rl' (baseline, unchanged) or 'deterministic' (EDD/SPT)"

        self.N = N
        self.YuN = 15
        self.K = K
        self.alpha = alpha
        self.beta = beta
        self.invalid_penalty = invalid_penalty
        self.ordering_mode = ordering_mode
        self.lookahead = lookahead

        self._rng = np.random.default_rng(seed)

        if self.ordering_mode == "deterministic":
            # job order is fixed, so there's no reason to also ask the agent for a job_idx.
            self.action_space = spaces.Discrete(5)
            # current job (5) + `lookahead` upcoming jobs (5 each) + K facility times + 1 cmax_1. 
            obs_dim = 5 * (1 + self.lookahead) + self.K + 1
        else:
            # "rl" mode 
            self.action_space = spaces.MultiDiscrete([self.N, 5])
            # 5*N job features + N scheduled-mask + K facility times + 1 cmax_1
            # + 5*lookahead look-ahead job features 
            obs_dim = 5 * self.N + self.N + self.K + 1 + 5 * self.lookahead

        self.observation_space = spaces.Box(
            low=0, high=1000, shape=(obs_dim,), dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.facility_times = np.zeros(self.K)
        self.cmax_1 = 0.0

        self.total_tardiness = 0
        self.num_scheduled = 0

        self.Ui = self._rng.integers(1, 5, size=self.N)
        self.pik = self._rng.integers(1, 4, size=(self.N, self.K))
        self.agent_types = self._rng.integers(0, 2, size=self.N)

        di_list = []
        mean_ptime_list = []  # used to build self._order (EDD/SPT priority queue) below, for both modes
        for i in range(self.N):
            max_processing_time = max(self.Ui[i] * self.pik[i][0], self.Ui[i] * self.pik[i][1])
            mean_processing_time = max_processing_time / self.K
            mean_ptime_list.append(mean_processing_time)
            d_i = int(self._rng.integers(int(mean_processing_time), int(2 * mean_processing_time) + 1))
            d_i = 1 if d_i == 0 else d_i
            di_list.append(d_i)

        self.di = np.array(di_list)
        self._mean_ptime = np.array(mean_ptime_list, dtype=np.float32)

        # No EDD sort -- the agent decides processing order via the action.
        self.scheduled = np.zeros(self.N, dtype=bool)

        # Depends only on each job's own di / mean processing time, not on facility state
        idx = np.arange(self.N)
        type0 = idx[self.agent_types == 0]
        type1 = idx[self.agent_types == 1]
        type0_sorted = type0[np.argsort(self.di[type0], kind="stable")]
        type1_sorted = type1[np.argsort(self._mean_ptime[type1], kind="stable")]
        self._order = list(type0_sorted) + list(type1_sorted)

        if self.ordering_mode == "deterministic":
            self._order_ptr = 0

        return self._get_obs(), {}

    def _get_lookahead_jobs(self):
        if self.ordering_mode == "deterministic":
            start = self._order_ptr + 1
            return self._order[start:start + self.lookahead]
        else:
            return [j for j in self._order if not self.scheduled[j]][:self.lookahead]

    def _job_feat_block(self, j):
        return [self.Ui[j], self.di[j], self.pik[j][0], self.pik[j][1], self.agent_types[j]]

    def _get_obs(self):
        lookahead_jobs = self._get_lookahead_jobs()

        if self.ordering_mode == "deterministic":
            # reduced observation
            if self._order_ptr < len(self._order):
                current_job = self._order[self._order_ptr]
                obs = list(self._job_feat_block(current_job))
            else:
                # Episode just ended 
                obs = [0.0, 0.0, 0.0, 0.0, 0.0]
            for j in lookahead_jobs:
                obs.extend(self._job_feat_block(j))
            for _ in range(self.lookahead - len(lookahead_jobs)):
                obs.extend([0.0, 0.0, 0.0, 0.0, 0.0])
            obs.extend(self.facility_times.tolist())
            obs.append(self.cmax_1)
            return np.array(obs, dtype=np.float32)

        # "rl" mode 
        obs = []
        for i in range(self.N):
            obs.extend(self._job_feat_block(i))
        obs.extend(self.scheduled.astype(np.float32).tolist())
        obs.extend(self.facility_times.tolist())
        obs.append(self.cmax_1)

        # Look-ahead job features -- same 5-feature
        # format as the per-job blocks above, zero-padded if fewer than
        # `lookahead` unscheduled jobs remain 
        for j in lookahead_jobs:
            obs.extend(self._job_feat_block(j))
        for _ in range(self.lookahead - len(lookahead_jobs)):
            obs.extend([0.0, 0.0, 0.0, 0.0, 0.0])

        return np.array(obs, dtype=np.float32)

    def step(self, action):
        if self.ordering_mode == "deterministic":
            # action_space is Discrete(5) 
            alloc_action = int(action)
            requested_idx = None  # no job request exists in this mode's action
            job_idx = self._order[self._order_ptr]
            invalid_pick = False
        else:
            # action_space is MultiDiscrete([N, 5]) here 
            requested_idx = int(action[0])
            alloc_action = int(action[1])
            invalid_pick = self.scheduled[requested_idx]
            if invalid_pick:
                # process the lowest-index unscheduled job instead,
                job_idx = int(np.argmax(~self.scheduled))
            else:
                job_idx = requested_idx

        Ui = self.Ui[job_idx]
        p0 = self.pik[job_idx][0]
        p1 = self.pik[job_idx][1]
        di = self.di[job_idx]
        agent_type = self.agent_types[job_idx]

        x = min(alloc_action, Ui)

        add_p0 = x * p0
        add_p1 = (Ui - x) * p1

        self.facility_times[0] += add_p0
        self.facility_times[1] += add_p1

        job_comp_time = 0
        if add_p0 > 0:
            job_comp_time = max(job_comp_time, self.facility_times[0])
        if add_p1 > 0:
            job_comp_time = max(job_comp_time, self.facility_times[1])

        tardiness = 0
        delta_makespan = 0

        if agent_type == 0:
            tardiness = max(0, job_comp_time - di)
            self.total_tardiness += tardiness
            cmax = self.cmax_1
        else:
            old_cmax_1 = self.cmax_1
            self.cmax_1 = max(self.cmax_1, job_comp_time)
            cmax = self.cmax_1
            delta_makespan = self.cmax_1 - old_cmax_1

        reward = - (self.alpha * tardiness + self.beta * delta_makespan)

        # Soft penalty for picking an already-scheduled job
        if invalid_pick:
            reward -= self.invalid_penalty

        self.scheduled[job_idx] = True
        self.num_scheduled += 1
        if self.ordering_mode == "deterministic":
            self._order_ptr += 1
        done = (self.num_scheduled >= self.N)

        info = {
            "requested_idx": requested_idx,
            "job_idx": job_idx,
            "invalid_pick": invalid_pick,
            "agent_type": agent_type,
            "jobs_fac0": x,
            "jobs_fac1": Ui - x,
            "fac0_load": self.facility_times[0],
            "fac1_load": self.facility_times[1],
            "job_comp_time": job_comp_time,
            "cmax_1": cmax,
            "tardiness": tardiness,
            "delta_makespan": delta_makespan
        }

        return self._get_obs(), reward, done, False, info


class LearningCurveCallback(BaseCallback):

    def __init__(self, ordering_mode="rl", eval_freq_timesteps=50_000,
                 n_eval_episodes=50, eval_seed=DEFAULT_CURVE_EVAL_SEED, verbose=1):
        super().__init__(verbose=verbose)
        self.ordering_mode = ordering_mode
        self.eval_freq_timesteps = eval_freq_timesteps
        self.n_eval_episodes = n_eval_episodes
        self.eval_seed = eval_seed
        self._last_eval_step = 0
        self._eval_env = None
        self.history = []  # list of (timesteps, mean_total_tardiness)

    def _on_training_start(self):
        self._eval_env = SchedulingEnv(ordering_mode=self.ordering_mode, seed=self.eval_seed)

    def _on_step(self):
        if self.num_timesteps - self._last_eval_step < self.eval_freq_timesteps:
            return True
        self._last_eval_step = self.num_timesteps

        tardiness_vals = []
        for _ in range(self.n_eval_episodes):
            obs, _ = self._eval_env.reset()
            done = False
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, done, _, info = self._eval_env.step(action)
            tardiness_vals.append(self._eval_env.total_tardiness)

        mean_tardiness = float(np.mean(tardiness_vals))
        self.history.append((self.num_timesteps, mean_tardiness))
        if self.verbose:
            print(f"[LearningCurve:{self.ordering_mode}] step={self.num_timesteps}: "
                  f"mean total tardiness over {self.n_eval_episodes} eval episodes "
                  f"= {mean_tardiness:.2f}")
        return True


def _make_training_vec_env(ordering_mode, n_envs, seed):

    def _make_env(rank):
        def _init():
            worker_seed = None if seed is None else seed + rank
            return SchedulingEnv(ordering_mode=ordering_mode, seed=worker_seed)
        return _init
    return DummyVecEnv([_make_env(rank) for rank in range(n_envs)])


def train_ppo(ordering_mode="rl", total_timesteps=5_000_000,
              eval_freq_timesteps=50_000, n_eval_episodes=50,
              log_learning_curve=False, save_path=None,
              seed=DEFAULT_TRAIN_SEED, curve_eval_seed=DEFAULT_CURVE_EVAL_SEED,
              n_envs=4):
    env = _make_training_vec_env(ordering_mode, n_envs=n_envs, seed=seed)
    ppo_model = PPO(
        "MlpPolicy", env, verbose=1, learning_rate=3e-4,
        n_steps=2048, batch_size=64, gamma=0.99
    )

    callback = None
    if log_learning_curve:
        callback = LearningCurveCallback(
            ordering_mode=ordering_mode,
            eval_freq_timesteps=eval_freq_timesteps,
            n_eval_episodes=n_eval_episodes,
            eval_seed=curve_eval_seed,
        )

    ppo_model.learn(total_timesteps=total_timesteps, callback=callback)

    default_path = "ppo_scheduler" if ordering_mode == "rl" else "ppo_scheduler_deterministic"
    ppo_model.save(save_path or default_path)

    if log_learning_curve:
        return ppo_model, callback.history
    return ppo_model


def train_a2c(ordering_mode="rl", total_timesteps=500_000, save_path=None,
              seed=DEFAULT_TRAIN_SEED, n_envs=4):
    env = _make_training_vec_env(ordering_mode, n_envs=n_envs, seed=seed)
    a2c_model = A2C(
        "MlpPolicy", env, verbose=1, learning_rate=7e-4, gamma=0.99
    )
    a2c_model.learn(total_timesteps=total_timesteps)

    default_path = "a2c_scheduler" if ordering_mode == "rl" else "a2c_scheduler_deterministic"
    a2c_model.save(save_path or default_path)
    return a2c_model


def plot_learning_curves(history_deterministic, history_rl,
                          save_path="learning_curves_comparison.png",
                          tardiness_target=None):

    import matplotlib
    matplotlib.use("Agg")  # headless-safe backend for saving straight to a file
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 6))

    if history_deterministic:
        xs, ys = zip(*history_deterministic)
        ax.plot(xs, ys, marker="o", markersize=3,
                 label="PPO + deterministic EDD/SPT ordering")

    if history_rl:
        xs, ys = zip(*history_rl)
        ax.plot(xs, ys, marker="s", markersize=3,
                 label="PPO + RL-learned ordering (baseline)")

    if tardiness_target is not None:
        ax.axhline(tardiness_target, color="gray", linestyle="--", linewidth=1,
                   label=f"Target ({tardiness_target})")

    ax.set_xlabel("Training timesteps")
    ax.set_ylabel("Mean total tardiness (eval episodes)")
    ax.set_title("Learning curves: deterministic EDD/SPT ordering vs. RL-learned ordering")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Learning-curve comparison saved to {save_path}")
    return save_path


def evaluate(model, episodes=5, excel_filename="evaluation_results.xlsx",
             ordering_mode="rl", seed=DEFAULT_EVAL_SEED):
    env = SchedulingEnv(ordering_mode=ordering_mode, seed=seed)
    all_episodes_data = {}
    summary_data = []

    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0
        episode_log = []

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _, info = env.step(action)

            idx = info["job_idx"]
            episode_log.append({
                "Order": idx, "Type": int(info["agent_type"]),
                "Ui": int(env.Ui[idx]), "Due Date": int(env.di[idx]),
                "p0": int(env.pik[idx][0]), "p1": int(env.pik[idx][1]),
                "x0": int(info["jobs_fac0"]), "x1": int(info["jobs_fac1"]),
                "Load0": float(info["fac0_load"]),
                "Load1": float(info["fac1_load"]),
                "Job_Comp": float(info["job_comp_time"]),
                "Cmax1": float(info["cmax_1"]),
                "Tardiness": float(info["tardiness"]),
                "d_Makespan": float(info["delta_makespan"]),
                "Reward": float(reward),
            })

            total_reward += reward

        df_episode = pd.DataFrame(episode_log)
        all_episodes_data[f"Episode_{ep+1}"] = df_episode

        summary_data.append({
            "Episode": ep + 1,
            "Total Reward": total_reward,
            "Final Cmax (Type 1)": env.cmax_1,
            "Total Tardiness (Type 0)": env.total_tardiness
        })

        print("\n" + "=" * 105)
        print(f"EPISODE {ep+1}")
        print("=" * 105)

        header = (
            f"{'Ord':>3} | {'Typ':>3} | {'Ui':>2} | {'di':>3} | "
            f"{'p0':>2} | {'p1':>2} | {'x0':>2} | {'x1':>2} | "
            f"{'Load0':>5} | {'Load1':>5} | {'JobCmp':>6} | "
            f"{'Cmax1':>5} | {'Tard':>4} | {'dCmax':>5} | {'Reward':>8}"
        )
        print(header)
        print("-" * len(header))

        for row in episode_log:
            print(
                f"{row['Order']:>3} | {row['Type']:>3} | {row['Ui']:>2} | {row['Due Date']:>3} | "
                f"{row['p0']:>2} | {row['p1']:>2} | {row['x0']:>2} | {row['x1']:>2} | "
                f"{row['Load0']:>5.0f} | {row['Load1']:>5.0f} | {row['Job_Comp']:>6.1f} | "
                f"{row['Cmax1']:>5.1f} | {row['Tardiness']:>4.1f} | {row['d_Makespan']:>5.1f} | {row['Reward']:>8.2f}"
            )

        print("-" * len(header))
        print(f"Total Reward             : {total_reward:.2f}")
        print(f"Final Cmax (Type 1)      : {env.cmax_1:.2f}")
        print(f"Total Tardiness (Type 0) : {env.total_tardiness:.2f}")
        print("=" * 105)

    print(f"\nWriting results to {excel_filename}...")
    with pd.ExcelWriter(excel_filename, engine='openpyxl') as writer:
        pd.DataFrame(summary_data).to_excel(writer, sheet_name="Summary", index=False)
        for sheet_name, df in all_episodes_data.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)
    print("Excel export complete!")


if __name__ == "__main__":
    total_timesteps = 5_000_000
    eval_freq_timesteps = 50_000
    n_eval_episodes = 50

    train_seed = DEFAULT_TRAIN_SEED
    eval_seed = DEFAULT_EVAL_SEED
    curve_eval_seed = DEFAULT_CURVE_EVAL_SEED

    print("=" * 80)
    print("Training PPO with RL-learned ordering (baseline)")
    print("=" * 80)
    model_rl, history_rl = train_ppo(
        ordering_mode="rl", total_timesteps=total_timesteps,
        eval_freq_timesteps=eval_freq_timesteps, n_eval_episodes=n_eval_episodes,
        log_learning_curve=True, seed=train_seed, curve_eval_seed=curve_eval_seed,
    )

    print("\n" + "=" * 80)
    print("Training PPO with deterministic EDD/SPT ordering")
    print("=" * 80)
    model_det, history_det = train_ppo(
        ordering_mode="deterministic", total_timesteps=total_timesteps,
        eval_freq_timesteps=eval_freq_timesteps, n_eval_episodes=n_eval_episodes,
        log_learning_curve=True, seed=train_seed, curve_eval_seed=curve_eval_seed,
    )

    plot_learning_curves(history_det, history_rl, save_path="learning_curves_comparison.png")

    print("\nEvaluation of PPO (RL-learned ordering):\n")
    evaluate(model_rl, episodes=1000,
             excel_filename="evaluation_results_rl_ordering.xlsx",
             ordering_mode="rl", seed=eval_seed)

    print("\nEvaluation of PPO (deterministic EDD/SPT ordering):\n")
    evaluate(model_det, episodes=1000,
             excel_filename="evaluation_results_deterministic_ordering.xlsx",
             ordering_mode="deterministic", seed=eval_seed)