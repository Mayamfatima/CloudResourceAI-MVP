import numpy as np

# Rows: Application A (Normal, High); columns: Application B (Normal, High)
PAYOFF_A = np.array([[8, 5], [10, 3]], dtype=int)
PAYOFF_B = np.array([[8, 10], [5, 3]], dtype=int)
STRATEGIES = ["Normal", "High"]

def analyze_game():
    equilibria = []
    for i in range(2):
        for j in range(2):
            a_best_response = PAYOFF_A[i, j] >= np.max(PAYOFF_A[:, j])
            b_best_response = PAYOFF_B[i, j] >= np.max(PAYOFF_B[i, :])
            if a_best_response and b_best_response:
                equilibria.append((STRATEGIES[i], STRATEGIES[j]))
    return {"equilibria": equilibria}
