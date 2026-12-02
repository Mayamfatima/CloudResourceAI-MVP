import numpy as np
from environment.cloud_resource_env import CloudResourceEnv, ACTION_NAMES

ALPHA = 0.10
GAMMA = 0.95
EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.995

def heuristic_action(state):
    """Transparent baseline: choose the action aligned with current demand."""
    return [1, 1, 2, 3][int(state)]

def train_q_learning(episodes=1000, seed=42):
    rng = np.random.default_rng(seed)
    env = CloudResourceEnv()
    env.reset(seed=seed)
    q_table = np.zeros((4, 4), dtype=float)
    epsilon = EPSILON_START
    episode_rewards = []

    for _ in range(int(episodes)):
        state, _ = env.reset()
        total_reward = 0.0
        for _step in range(env.max_steps):
            if rng.random() < epsilon:
                action = int(rng.integers(0, 4))
            else:
                best = np.flatnonzero(q_table[state] == q_table[state].max())
                action = int(rng.choice(best))
            next_state, reward, terminated, truncated, _ = env.step(action)
            q_table[state, action] += ALPHA * (
                reward + GAMMA * np.max(q_table[next_state]) - q_table[state, action]
            )
            state = next_state
            total_reward += reward
            if terminated or truncated:
                break
        epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)
        episode_rewards.append(total_reward)
    return q_table, episode_rewards

def evaluate_policy(q_table, episodes=100, seed=123, baseline=False):
    env = CloudResourceEnv()
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    totals = []
    trace = []
    for _ in range(int(episodes)):
        state, _ = env.reset()
        total = 0.0
        for _step in range(env.max_steps):
            if baseline or q_table is None:
                action = heuristic_action(state)
            else:
                best = np.flatnonzero(q_table[state] == q_table[state].max())
                action = int(rng.choice(best))
            next_state, reward, terminated, truncated, info = env.step(action)
            trace.append({"state": int(state), "action": int(action), "reward": float(reward),
                          "next_state": int(next_state)})
            state = next_state
            total += reward
            if terminated or truncated:
                break
        totals.append(total)
    return float(np.mean(totals)), trace
