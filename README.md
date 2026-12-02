# CloudResource AI — Intelligent Cloud Resource Allocation MVP

## 1. Project Title and Overview

**CloudResource AI** is an educational AI-based cloud resource allocation prototype developed as part of the AI Engineering Internship project.

The project demonstrates how **Reinforcement Learning (RL), Game Theory, AI Agents, and Multi-Agent Systems (MAS)** can be combined to make intelligent resource allocation decisions in a simulated cloud environment.

In a shared cloud infrastructure, multiple applications compete for limited resources such as CPU, RAM, storage, and GPU capacity. Allocating these resources efficiently is important to avoid unnecessary resource consumption, workload delays, and resource contention.

This MVP uses a custom Gymnasium environment and a tabular Q-Learning algorithm to learn allocation strategies under different demand conditions. A rule-based baseline is included for comparison, while a simplified game-theory model demonstrates strategic competition between applications.

The project also includes lightweight software agents representing applications, infrastructure monitoring, and cloud resource management.

> **Important:** This is an educational simulation, not a production cloud scheduler. It does not connect to or provision actual cloud infrastructure.

## 2. Features

The MVP provides the following features:

- Four resource-demand states: Low, Medium, High, and Critical.
- Four resource allocation actions:
  - Minimum Allocation
  - Balanced Allocation
  - High Allocation
  - Reject / Defer
- Custom Gymnasium environment with a 20-step episode.
- Tabular Q-Learning implementation.
- Epsilon-greedy exploration and exploitation.
- Configurable training episodes.
- Training reward visualization.
- Learned Q-table inspection.
- Comparison between Q-Learning and a rule-based baseline.
- Interactive resource allocation simulation.
- Simplified two-player game-theory payoff matrix.
- Pure-strategy Nash equilibrium analysis.
- Three lightweight agent roles.
- Streamlit-based interactive dashboard.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Gymnasium | Custom reinforcement learning environment |
| NumPy | Numerical operations and Q-table calculations |
| Streamlit | Interactive web dashboard |
| Matplotlib | Training and reward visualization |
| Pandas | Data handling and tabular presentation |

### AI and Machine Learning Concepts

- Reinforcement Learning
- Q-Learning
- Epsilon-Greedy Policy
- Markov Decision Process (MDP)
- Game Theory
- Nash Equilibrium
- AI Agents
- Multi-Agent Systems

## 4. System Architecture

The system consists of multiple components that work together to simulate intelligent cloud resource allocation.

### Architecture Diagram

```mermaid
flowchart TD
    A[Streamlit Dashboard] --> B[Application Agents]
    A --> C[Monitoring Agent]

    B --> D[Cloud Manager Agent]
    C --> D

    D --> E[RL Decision Engine]
    D --> F[Game Theory Engine]

    E --> G[Q-Learning Model]
    G --> H[Custom Gymnasium Environment]

    F --> I[Payoff Matrix and Nash Equilibrium]

    H --> J[Reward and Next State]
    J --> G

    D --> K[Allocation Decision]
    K --> A
```
**File:** `Architecture_diagram.jpeg`

![Architecture Diagram](screenshots/Architecture_diagram.jpeg)

### Main Components

**1. Streamlit Dashboard**

Provides the graphical interface for training, monitoring model outputs, comparing allocation strategies, and testing different demand scenarios.

**2. Custom Gymnasium Environment**

Simulates cloud resource demand and provides states, actions, rewards, and transitions to the reinforcement learning agent.

**3. Q-Learning Decision Engine**

Learns which allocation action provides the highest expected reward for each resource-demand state.

**4. Game Theory Engine**

Analyzes strategic interactions between two applications using a simplified payoff matrix.

**5. Agent System**

Represents application requests, resource monitoring, and centralized allocation decisions.

**6. Rule-Based Baseline**

Provides a simple decision-making strategy against which the learned Q-Learning policy can be evaluated.

## 5. Agent Roles

The MVP uses three lightweight software agent roles.

| Agent | Responsibilities |
|---|---|
| Application Agent | Represents an application and its resource requirements. It can request, wait, or release resources. |
| Monitoring Agent | Observes the simulated infrastructure state and provides resource-demand information. |
| Cloud Manager Agent | Coordinates allocation decisions using the available decision logic. It can allocate, balance, defer, or reject requests. |

### Supporting Decision Engines

**Reinforcement Learning Decision Engine**

- Observes the current resource-demand state.
- Selects an allocation action using the learned Q-table.
- Uses reward feedback to improve future decisions during training.

**Game Theory Engine**

- Models competition between two applications.
- Evaluates Normal and High request strategies.
- Calculates possible pure-strategy Nash equilibria.

> The agents are lightweight software components. They are not independently trained or deployed autonomous cloud services.

## 6. Working Methodology

The project follows a simplified reinforcement learning workflow.

### Step 1: Observe Resource Demand

The Monitoring Agent provides the current simulated resource-demand condition.

### Step 2: Identify the State

The environment represents resource pressure using four discrete states:

| State | Description |
|---|---|
| 0 — Low | Resources are comfortably available. |
| 1 — Medium | Resource demand is increasing. |
| 2 — High | Resources are under pressure. |
| 3 — Critical | Available capacity is highly constrained. |

### Step 3: Select an Allocation Action

The Q-Learning agent selects one of four available actions:

| Action | Decision | Purpose |
|---|---|---|
| 0 | Minimum Allocation | Conserves resources. |
| 1 | Balanced Allocation | Provides controlled resource allocation. |
| 2 | High Allocation | Supports demanding workloads. |
| 3 | Reject / Defer | Protects resources during critical pressure. |

### Step 4: Execute the Decision

The Cloud Manager Agent processes the selected allocation decision within the simulation.

### Step 5: Receive Reward or Penalty

The environment provides feedback based on the selected action and current demand state.

### Step 6: Update the Q-Table

The Q-Learning algorithm updates its estimated action values using the received reward and next state.

### Step 7: Repeat the Process

The process continues across training episodes until the learning process is completed.

### Q-Learning Update Equation

The algorithm uses the following update equation:

\[
Q(s,a) \leftarrow Q(s,a) + \alpha
[r + \gamma \max_{a'}Q(s',a')-Q(s,a)]
\]

Where:

- \(Q(s,a)\): Current action value.
- \(\alpha\): Learning rate.
- \(r\): Reward received.
- \(\gamma\): Discount factor.
- \(s'\): Next state.
- \(a'\): Possible next action.

## 7. Requirements

### Software Requirements

- Windows 10/11, macOS, or Linux.
- Python 3.10 or newer recommended.
- pip package manager.
- Web browser.
- Internet connection for initial dependency installation.

### Python Libraries

The project dependencies are specified in `requirements.txt`.

Main libraries include:

- gymnasium
- numpy
- streamlit
- matplotlib
- pandas

## 8. Installation and Execution

### Step 1: Extract the Project

Download and extract the `CloudResourceAI_MVP.zip` file.

Open the extracted `CloudResourceAI_MVP` directory.

### Step 2: Open Command Prompt

Open CMD inside the project directory.

### Step 3: Create a Virtual Environment

```bat
python -m venv .venv
```

### Step 4: Activate the Environment

```bat
.venv\Scripts\activate
```

### Step 5: Install Dependencies

```bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 6: Run the Application

```bat
streamlit run app.py
```

The Streamlit dashboard should open in the browser.

If it does not open automatically, visit:

```text
http://localhost:8501
```

### Alternative: Run Using Batch File

On Windows, double-click:

```text
run_app.bat
```

### Optional: Run Command-Line Demo

```bat
python run_demo.py
```

### Validate the Environment

```bat
python check_environment.py
```

## 9. Suggested Demonstration

The following steps demonstrate the main functionality of the MVP.

1. Start the Streamlit application.
2. Select the desired number of training episodes from the sidebar.
3. Click **Train Q-Learning agent**.
4. Open the Dashboard tab.
5. Inspect the training reward graph.
6. Examine the learned Q-table.
7. Review the comparison between Q-Learning and the rule-based baseline.
8. Open Live allocation.
9. Select different resource-demand states and application requests.
10. Evaluate the allocation decisions.
11. Open Game theory.
12. Inspect the payoff matrix and pure-strategy Nash equilibrium candidates.

## 10. Output Screenshots

The following screenshots were captured from the successfully executed MVP. They demonstrate the training process, learned values, allocation decisions, model comparison, and game-theory analysis.

### 10.1 Q-Learning Training Completed

**File:** `01_Training_Completed.png`

![Q-Learning Training Completed](screenshots/01_Training_Completed.png)

### 10.2 Training Reward Graph

**File:** `02_Training_Reward_Graph.png`

![Training Reward Graph](screenshots/02_Training_Reward_Graph.png)

### 10.3 Learned Q-Table

**File:** `03_Learned_Q_Table.png`

![Learned Q-Table](screenshots/03_Learned_Q_Table.png)

### 10.4 Reinforcement Learning vs Baseline

**File:** `04_RL_vs_Baseline.png`

![RL vs Baseline](screenshots/04_RL_vs_Baseline.png)

### 10.5 Low-Demand Allocation

**File:** `05_Low_Demand_Allocation.png`

![Low-Demand Allocation](screenshots/05_Low_Demand_Allocation.png)

### 10.6 High-Demand Allocation

**File:** `06_High_Demand_Allocation.png`

![High-Demand Allocation](screenshots/06_High_Demand_Allocation.png)

### 10.7 Critical-Demand Allocation

**File:** `07_Critical_Demand_Allocation.png`

![Critical-Demand Allocation](screenshots/07_Critical_Demand_Allocation.png)

### 10.8 Game-Theory Analysis

**File:** `08_Game_Theory_Analysis.png`

![Game-Theory Analysis](screenshots/08_Game_Theory_Analysis.png)

## 11. Project Structure

```text
CloudResourceAI_MVP/
│
├── app.py
├── run_app.bat
├── run_demo.py
├── check_environment.py
├── requirements.txt
├── README.md
│
├── screenshots/
│   ├── 01_Training_Completed.png
│   ├── 02_Training_Reward_Graph.png
│   ├── 03_Learned_Q_Table.png
│   ├── 04_RL_vs_Baseline.png
│   ├── 05_Low_Demand_Allocation.png
│   ├── 06_High_Demand_Allocation.png
│   ├── 07_Critical_Demand_Allocation.png
│   └── 08_Game_Theory_Analysis.png
│
├── environment/
│   └── cloud_resource_env.py
│
├── rl/
│   └── q_learning.py
│
├── game_theory/
│   └── payoff_analysis.py
│
└── agents/
    └── system.py
```

## 12. Model and Reward Design

### Q-Learning Parameters

The Q-Learning implementation uses the following configuration:

| Parameter | Value | Description |
|---|---:|---|
| Learning Rate (Alpha) | 0.10 | Controls the learning update. |
| Discount Factor (Gamma) | 0.95 | Determines the importance of future rewards. |
| Initial Epsilon | 1.0 | Initial exploration probability. |
| Minimum Epsilon | 0.05 | Minimum exploration probability. |
| Epsilon Decay | 0.995 | Gradually reduces exploration. |
| Episode Length | 20 steps | Maximum interaction steps per episode. |

The number of training episodes can be selected through the dashboard.

### Reward Matrix

The environment uses the following reward table:

| State | Minimum | Balanced | High | Reject / Defer |
|---|---:|---:|---:|---:|
| Low | 6 | 10 | 2 | -5 |
| Medium | 5 | 9 | 7 | -4 |
| High | -2 | 5 | 10 | 1 |
| Critical | -5 | 1 | -8 | 8 |

Positive rewards represent beneficial allocation decisions, while negative rewards represent inefficient or unsuitable decisions.

### Game-Theory Payoff Matrix

The simplified two-player game uses two strategies:

- Normal Request
- High Request

The payoff matrices are:

**Application A**

```python
[
    [8, 5],
    [10, 3]
]
```

**Application B**

```python
[
    [8, 10],
    [5, 3]
]
```

Each payoff represents the utility received by the corresponding application for a particular strategy combination.

The game-theory module checks the payoff combinations to identify possible pure-strategy Nash equilibria.

> The reward values and payoff matrices are educational design choices based on the Task 5 report. They are not measurements from a real cloud environment.

## 13. Testing and Evaluation

The MVP provides several ways to inspect and evaluate its behavior.

| Test Area | Testing Method | Expected Observation |
|---|---|---|
| Environment Validation | Run `check_environment.py` | Verify the custom environment's compatibility and operation. |
| Training | Train the Q-Learning agent through the dashboard. | Training completes and Q-values are updated. |
| Reward Visualization | Inspect the training reward graph. | Observe reward changes during training. |
| Q-Table | Inspect the learned Q-table. | Compare action values across demand states. |
| Baseline Comparison | Compare RL and rule-based results. | Examine the performance difference under the same evaluation setup. |
| Low-Demand Scenario | Test Low Demand allocation. | Inspect the selected action and reward. |
| High-Demand Scenario | Test High Demand allocation. | Inspect the selected action and reward. |
| Critical-Demand Scenario | Test Critical Demand allocation. | Inspect the selected action and reward. |
| Game Theory | Open the Game Theory tab. | Inspect payoffs and equilibrium candidates. |

### Evaluation Approach

The Q-Learning agent is evaluated against a rule-based baseline to demonstrate how a learned policy compares with a predefined allocation strategy.

The training graph and Q-table provide insight into the learning process, while the interactive scenarios demonstrate decisions under different demand conditions.

Actual numerical results should be taken from the executed application rather than assumed or fabricated.

## 14. Expected Outcomes

The MVP is designed to demonstrate the following outcomes:

- A working simulation of cloud resource-demand conditions.
- An implemented Q-Learning agent that learns action values.
- A visible training reward trend.
- An inspectable Q-table representing the learned policy.
- A comparison between learned and rule-based allocation strategies.
- Interactive allocation decisions under Low, High, and Critical demand.
- A simplified demonstration of strategic competition through Game Theory.
- Coordination between lightweight application, monitoring, and cloud-management agent roles.

The prototype provides a practical educational demonstration of how AI techniques can support resource allocation decisions.

## 15. Scope and Limitations

The current implementation is a simplified educational MVP. Its limitations include:

1. **Simulated Resources:** It uses discrete demand states instead of live CPU, RAM, GPU, storage, or network measurements.
2. **Small State Space:** The environment contains only four predefined states.
3. **Limited Actions:** Only four allocation actions are available.
4. **Tabular Q-Learning:** The Q-table is suitable for a small state/action space but does not scale efficiently to large or continuous environments.
5. **Simplified Reward Function:** Rewards are manually designed for demonstration.
6. **Simplified Game Theory:** The payoff matrix represents only a basic two-player strategic interaction.
7. **Lightweight Agents:** The agent roles are software components rather than independently trained autonomous systems.
8. **No Real Cloud Integration:** The application does not connect to AWS, Azure, Google Cloud, Kubernetes, or production resource-management APIs.
9. **No Live Monitoring:** Resource conditions are selected or generated within the simulation rather than collected from real infrastructure.

## 16. Future Improvements

The project can be extended in several ways:

- Replace tabular Q-Learning with Deep Q-Networks (DQN).
- Experiment with PPO and Actor-Critic algorithms.
- Add real-time CPU, RAM, GPU, storage, and network monitoring.
- Integrate Kubernetes monitoring and scheduling APIs.
- Connect to a controlled cloud test environment.
- Implement multi-agent reinforcement learning.
- Introduce repeated games and mixed strategies.
- Explore cooperative resource allocation and auction mechanisms.
- Add safety rules and guardrails around learned decisions.
- Include workload history and historical resource traces.
- Add dashboards for utilization, latency, SLA compliance, and energy consumption.
- Compare against additional scheduling strategies.

## 17. References

The project is based on the concepts and references documented in the CloudResource AI Task 5 technical report.

1. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
2. Farama Foundation. *Gymnasium Documentation — Custom Environment Creation and Environment API.*
3. Farama Foundation. *Gymnasium Documentation — Basic Usage.*
4. Russell, S., & Norvig, P. *Artificial Intelligence: A Modern Approach.* Pearson.
5. Shoham, Y., & Leyton-Brown, K. (2008). *Multiagent Systems: Algorithmic, Game-Theoretic, and Logical Foundations.* Cambridge University Press.
6. Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning, 8*, 279–292.
7. Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature, 518*, 529–533.
8. Schulman, J., et al. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.

## 18. Troubleshooting

### Python Is Not Recognized

Install Python 3.10 or newer and enable **Add Python to PATH** during installation.

### Virtual Environment Activation Fails

Use Command Prompt instead of PowerShell:

```bat
.venv\Scripts\activate
```

Alternatively, install dependencies using the virtual environment's Python executable:

```bat
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Streamlit Does Not Open Automatically

Open the following address manually:

```text
http://localhost:8501
```

### Port 8501 Is Already in Use

Run the application on another port:

```bat
streamlit run app.py --server.port 8502
```

### Dependency Installation Fails

Upgrade pip:

```bat
python -m pip install --upgrade pip
```

Then reinstall the dependencies:

```bat
pip install -r requirements.txt
```

### Application Displays an Error

- Check that the virtual environment is activated.
- Confirm that all dependencies are installed.
- Run the application from the main project directory.
- Review the complete error message displayed in CMD.

---

**Project:** CloudResource AI — Intelligent Cloud Resource Allocation

**Project Type:** AI Engineering Internship MVP —  Case study

**Implementation:** Python, Reinforcement Learning, Game Theory, AI Agents, and Streamlit

**Project Scope:** Educational simulation and demonstration prototype