from gymnasium.utils.env_checker import check_env
from environment.cloud_resource_env import CloudResourceEnv

if __name__ == "__main__":
    env = CloudResourceEnv()
    check_env(env)
    print("Gymnasium environment validation completed successfully.")
