from environment.cloud_resource_env import STATE_NAMES, ACTION_NAMES
from rl.q_learning import heuristic_action

class ApplicationAgent:
    def __init__(self, name):
        self.name = name

    def request(self, level):
        return {"application": self.name, "requested": level}

class MonitoringAgent:
    def observe(self, state):
        state = int(state)
        return {
            "state": state,
            "state_name": STATE_NAMES[state],
            "monitoring_message": f"Monitoring Agent reports {STATE_NAMES[state].lower()}."
        }

class CloudManagerAgent:
    def __init__(self, q_table=None):
        self.q_table = q_table

    def decide(self, state):
        self._last_state = int(state)
        if self.q_table is None:
            return heuristic_action(state)
        return int(self.q_table[int(state)].argmax())

    def allocate(self, application, requested, action):
        action_name = ACTION_NAMES[int(action)]
        # Match the report's reward design for the selected state/action.
        rewards = [[6,10,2,-5],[5,9,7,-4],[-2,5,10,1],[-5,1,-8,8]]
        state = getattr(self, "_last_state", None)
        if state is None:
            state = 1
        reward = rewards[int(state)][int(action)]
        status = "Deferred / rejected" if action == 3 else "Allocated (simulated)"
        if action != 3 and requested == "High" and action == 0:
            status = "Partially allocated (simulated)"
        return {
            "application": application.name,
            "requested": requested,
            "action": action_name,
            "reward": reward,
            "status": status,
            "monitoring_message": f"Manager used {action_name.lower()}."
        }
