import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from environment.cloud_resource_env import CloudResourceEnv, STATE_NAMES, ACTION_NAMES
from rl.q_learning import train_q_learning, evaluate_policy, heuristic_action
from agents.system import CloudManagerAgent, MonitoringAgent, ApplicationAgent
from game_theory.payoff_analysis import analyze_game, PAYOFF_A, PAYOFF_B

st.set_page_config(page_title="CloudResource AI", page_icon="☁️", layout="wide")

st.title("☁️ CloudResource AI")
st.caption("MVP • Intelligent cloud resource allocation using Q-Learning, Game Theory and multi-agent coordination")
st.info("Educational simulation only — this prototype does not connect to or control a real cloud platform.")

if "trained" not in st.session_state:
    st.session_state.trained = False
if "q_table" not in st.session_state:
    st.session_state.q_table = None
if "training_rewards" not in st.session_state:
    st.session_state.training_rewards = []

with st.sidebar:
    st.header("Simulation settings")
    episodes = st.slider("Training episodes", 100, 3000, 1000, 100)
    seed = st.number_input("Random seed", min_value=0, max_value=99999, value=42)
    st.markdown("---")
    if st.button("Train Q-Learning agent", type="primary", use_container_width=True):
        q, rewards = train_q_learning(episodes=int(episodes), seed=int(seed))
        st.session_state.q_table = q
        st.session_state.training_rewards = rewards
        st.session_state.trained = True
        st.success("Training completed.")

tab1, tab2, tab3, tab4 = st.tabs(["Dashboard", "Live allocation", "Game theory", "About the MVP"])

with tab1:
    st.subheader("Cloud resource overview")
    if st.session_state.trained:
        q = st.session_state.q_table
        env = CloudResourceEnv(seed=int(seed))
        avg_rl, rl_trace = evaluate_policy(q, episodes=100, seed=int(seed) + 1)
        avg_rule, _ = evaluate_policy(None, episodes=100, seed=int(seed) + 1, baseline=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Training episodes", f"{len(st.session_state.training_rewards):,}")
        c2.metric("RL average reward", f"{avg_rl:.2f}")
        c3.metric("Rule-based reward", f"{avg_rule:.2f}")
        c4.metric("RL advantage", f"{avg_rl-avg_rule:+.2f}")
        st.markdown("**Training reward trend**")
        rewards = st.session_state.training_rewards
        window = max(1, len(rewards)//50)
        smoothed = pd.Series(rewards).rolling(window=window, min_periods=1).mean()
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.plot(smoothed)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Reward (rolling mean)")
        ax.grid(alpha=.25)
        st.pyplot(fig)
        st.markdown("**Learned Q-table**")
        qdf = pd.DataFrame(q, index=[f"{i} – {n}" for i,n in enumerate(STATE_NAMES)],
                           columns=[f"{i} – {n}" for i,n in enumerate(ACTION_NAMES)])
        st.dataframe(qdf.round(2), use_container_width=True)
        st.markdown("**Evaluation comparison (100 episodes)**")
        comp = pd.DataFrame({"Strategy": ["Q-Learning", "Rule-based baseline"],
                             "Average reward": [avg_rl, avg_rule]})
        st.bar_chart(comp.set_index("Strategy"))
    else:
        st.warning("Train the Q-Learning agent from the sidebar to populate the dashboard.")
        st.write("The MVP models four resource-pressure states and four allocation actions, matching the Task 5 design.")

with tab2:
    st.subheader("Request a resource allocation decision")
    left, right = st.columns([1, 1])
    with left:
        demand = st.select_slider("Current cloud demand", options=list(range(4)),
                                  format_func=lambda x: f"{x} – {STATE_NAMES[x]}", value=1)
        app_name = st.selectbox("Application", ["Application A", "Application B", "Application C"])
        requested = st.selectbox("Application request", ["Normal", "High"])
        if st.button("Evaluate allocation", use_container_width=True):
            monitoring = MonitoringAgent()
            manager = CloudManagerAgent(st.session_state.q_table if st.session_state.trained else None)
            application = ApplicationAgent(app_name)
            observed = monitoring.observe(int(demand))
            decision = manager.decide(observed["state"])
            result = manager.allocate(application, requested, decision)
            st.session_state.last_decision = result
    with right:
        if "last_decision" in st.session_state:
            d = st.session_state.last_decision
            st.metric("Manager decision", d["action"])
            st.metric("Reward signal", d["reward"])
            st.write(f"**Application:** {d['application']}")
            st.write(f"**Requested:** {d['requested']}")
            st.write(f"**Status:** {d['status']}")
            st.write(f"**Monitoring agent:** {d['monitoring_message']}")
            st.caption("Reward is a simulation signal, not a real-world financial or cloud-performance measurement.")
        else:
            st.write("Allocation result will appear here.")

with tab3:
    st.subheader("Game-theory view: two applications competing for shared capacity")
    st.write("Each application chooses a Normal or High request. The payoff pair shows the utility for A and B.")
    matrix = pd.DataFrame(
        [[f"({PAYOFF_A[i,j]}, {PAYOFF_B[i,j]})" for j in range(2)] for i in range(2)],
        index=["A: Normal", "A: High"], columns=["B: Normal", "B: High"])
    st.table(matrix)
    analysis = analyze_game()
    st.write("**Pure-strategy Nash equilibrium candidates:**")
    if analysis["equilibria"]:
        for a,b in analysis["equilibria"]:
            st.success(f"Application A: {a} • Application B: {b}")
    else:
        st.write("No pure-strategy equilibrium found.")
    st.caption("The payoff matrix is the simplified educational matrix defined in the Task 5 report.")

with tab4:
    st.subheader("What this MVP includes")
    st.markdown("""
- **Custom Gymnasium environment:** four states (Low, Medium, High, Critical) and four allocation actions.
- **Q-Learning:** epsilon-greedy training, saved Q-table, reward curve and evaluation.
- **Baseline comparison:** a transparent rule-based allocation policy.
- **Game Theory:** two-application payoff matrix and pure-strategy equilibrium check.
- **Multi-agent demonstration:** Application, Monitoring and Cloud Manager agents.
- **Dashboard:** live decisions, learned policy and evaluation results.

**Not included:** real cloud provisioning, Kubernetes integration, production-grade multi-agent learning,
real telemetry, or DQN/PPO. These remain future extensions, as described in the case study.
""")
    st.markdown("### Run locally")
    st.code("pip install -r requirements.txt\nstreamlit run app.py", language="bash")
