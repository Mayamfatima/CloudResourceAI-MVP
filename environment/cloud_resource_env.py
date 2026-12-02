import gymnasium as gym
from gymnasium import spaces
import numpy as np

STATE_NAMES = ["Low Demand", "Medium Demand", "High Demand", "Critical Demand"]
ACTION_NAMES = ["Minimum Allocation", "Balanced Allocation", "High Allocation", "Reject / Defer"]

class CloudResourceEnv(gym.Env):
    """Small discrete cloud resource-allocation simulation from the Task 5 report."""
    metadata = {"render_modes": []}

    def __init__(self, seed=None):
        super().__init__()
        self.observation_space = spaces.Discrete(4)
        self.action_space = spaces.Discrete(4)
        self.max_steps = 20
        self.state = 0
        self.steps = 0
        self._seed = seed

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state = int(self.np_random.integers(0, 4))
        self.steps = 0
        return self.state, {}

    def step(self, action):
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError("Action must be an integer from 0 to 3.")
        current_state = self.state
        self.steps += 1

        rewards = [
            [6, 10, 2, -5],   # Low
            [5, 9, 7, -4],    # Medium
            [-2, 5, 10, 1],   # High
            [-5, 1, -8, 8],   # Critical
        ]
        reward = rewards[current_state][action]

        if action in (2, 3):
            next_state = max(0, current_state - 1)
        elif action == 1:
            next_state = int(np.clip(current_state + self.np_random.choice([-1, 0, 1]), 0, 3))
        else:
            next_state = int(np.clip(current_state + self.np_random.choice([0, 1]), 0, 3))

        self.state = next_state
        terminated = False
        truncated = self.steps >= self.max_steps
        info = {"resource_state": self.state, "action": action, "reward": reward}
        return self.state, float(reward), terminated, truncated, info
