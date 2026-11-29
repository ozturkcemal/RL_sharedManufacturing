import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3 import A2C
from stable_baselines3.common.env_util import make_vec_env

class SchedulingEnv(gym.Env):
    def __init__(self, N=12, K=2, alpha=1, beta=0.5):
        super(SchedulingEnv, self).__init__()
        
        self.N = N
        self.YuN = 15
        self.K = K
        self.alpha = alpha
        self.beta = beta
                
        self.action_space = spaces.Discrete(5)
        
        # State size: 5*N (jobs) + 2 (facility_times) + 1 (cmax_1) => 5*N + 3
        obs_dim = 5*N + 3
        self.observation_space = spaces.Box(
            low=0, high=1000, shape=(obs_dim,), dtype=np.float32
        )
                
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Single source of truth for physical machines
        self.facility_times = np.zeros(self.K)
        self.cmax_1 = 0.0 # Scalar tracker for Type 1 Cmax
        
        self.total_tardiness = 0
        self.current_index = 0
        
        self.Ui = np.random.randint(1, 5, size=self.N)
        self.pik = np.random.randint(1, 4, size=(self.N, self.K))
        self.agent_types = np.random.randint(0, 2, size=self.N)
        
        # Updated d_i generation logic
        di_list = []
        for i in range(self.N):
            max_processing_time = max(self.Ui[i] * self.pik[i][0], self.Ui[i] * self.pik[i][1])
            
            mean_processing_time = max_processing_time / self.K
            
            d_i = np.random.randint(mean_processing_time, 2 * mean_processing_time + 1)
            
            d_i = 1 if d_i == 0 else d_i
            
            di_list.append(d_i)
            
        self.di = np.array(di_list)
        
        # Sort by due date (EDD)
        order = np.argsort(self.di)
        self.Ui = self.Ui[order]
        self.pik = self.pik[order]
        self.di = self.di[order]
        self.agent_types = self.agent_types[order]
        
        return self._get_obs(), {}

    def _get_obs(self):
        obs = []
        for i in range(self.N):
            obs.extend([
                self.Ui[i], self.di[i], self.pik[i][0], self.pik[i][1], self.agent_types[i]
            ])
        obs.extend(self.facility_times.tolist())
        obs.append(self.cmax_1)
        return np.array(obs, dtype=np.float32)

    def step(self, action):
        done = False
        
        if self.current_index >= self.N:
            return self._get_obs(), 0, True, False, {}
        
        Ui = self.Ui[self.current_index]
        p0 = self.pik[self.current_index][0]
        p1 = self.pik[self.current_index][1]
        di = self.di[self.current_index]
        agent_type = self.agent_types[self.current_index]
        
        x = min(action, Ui)
        
        # Calculate time additions
        add_p0 = x * p0
        add_p1 = (Ui - x) * p1
        
        # Update physical facility times
        self.facility_times[0] += add_p0
        self.facility_times[1] += add_p1
        
        # Calculate completion time for THIS specific job 
        # (Only look at facilities where jobs were actually placed)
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
            cmax = self.cmax_1 # Current Cmax is still Type 1's Cmax
        else:
            old_cmax_1 = self.cmax_1
            self.cmax_1 = max(self.cmax_1, job_comp_time)
            cmax = self.cmax_1
            delta_makespan = self.cmax_1 - old_cmax_1
            
        reward = - (self.alpha * tardiness + self.beta * delta_makespan)

        info = {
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
        
        self.current_index += 1
        if self.current_index >= self.N:
            done = True
        
        return self._get_obs(), reward, done, False, info
        
        
# ──────────────────────────────────────────────────────────────────────────────
# Train PPO 
# ──────────────────────────────────────────────────────────────────────────────

def train_ppo():
    env = make_vec_env(lambda: SchedulingEnv(), n_envs=4)
    ppo_model = PPO(
        "MlpPolicy", env, verbose=1, learning_rate=3e-4, 
        n_steps=2048, batch_size=64, gamma=0.99
    )
    ppo_model.learn(total_timesteps=500000) 
    ppo_model.save("ppo_scheduler")
    return ppo_model

# ──────────────────────────────────────────────────────────────────────────────
# Train A2C
# ──────────────────────────────────────────────────────────────────────────────

def train_a2c():
    env = make_vec_env(lambda: SchedulingEnv(), n_envs=4)
    a2c_model = A2C(
        "MlpPolicy", env, verbose=1, learning_rate=7e-4, gamma=0.99
    )
    a2c_model.learn(total_timesteps=500000)
    a2c_model.save("a2c_scheduler")
    return a2c_model

# ──────────────────────────────────────────────────────────────────────────────
# Evaluation & Excel Export
# ──────────────────────────────────────────────────────────────────────────────

def evaluate(model, episodes=5, excel_filename="evaluation_results.xlsx"):
    env = SchedulingEnv()
    all_episodes_data = {}
    summary_data = []

    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0
        episode_log = []

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            
            idx = env.current_index
            Ui = env.Ui[idx]
            di = env.di[idx]
            p0 = env.pik[idx][0]
            p1 = env.pik[idx][1]

            obs, reward, done, _, info = env.step(action)

            episode_log.append({
                "Order": idx, "Type": int(info["agent_type"]),
                "Ui": int(Ui), "Due Date": int(di),
                "p0": int(p0), "p1": int(p1),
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

# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    model = train_ppo()
    print("\nEvaluation of PPO:\n")
    evaluate(model, episodes=10)