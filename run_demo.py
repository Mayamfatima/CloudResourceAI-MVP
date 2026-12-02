from rl.q_learning import train_q_learning, evaluate_policy
from environment.cloud_resource_env import STATE_NAMES, ACTION_NAMES
from game_theory.payoff_analysis import analyze_game

if __name__ == "__main__":
    q, rewards = train_q_learning(episodes=1000, seed=42)
    print("Training completed. Last 10 episode rewards:", rewards[-10:])
    print("\nLearned policy:")
    for state, row in enumerate(q):
        print(f"{STATE_NAMES[state]:16s} -> {ACTION_NAMES[int(row.argmax())]}")
    rl_score, _ = evaluate_policy(q, episodes=100, seed=123)
    base_score, _ = evaluate_policy(None, episodes=100, seed=123, baseline=True)
    print(f"\nAverage RL reward: {rl_score:.2f}")
    print(f"Average baseline reward: {base_score:.2f}")
    print("Game theory equilibrium candidates:", analyze_game()["equilibria"])
