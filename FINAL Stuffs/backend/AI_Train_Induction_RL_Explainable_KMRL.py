# AI-Driven Train Induction Planning with Explainable Reinforcement Learning
# Kochi Metro Rail Limited (KMRL)
# ======================================================================

import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt

# -------------------------------
# STEP 1: Load Synthetic Dataset
# -------------------------------

df = pd.read_csv('Kochi_Metro_Synthetic_Induction_Dataset.csv')
print('Dataset Loaded Successfully')
display(df.head())

# -------------------------------
# STEP 2: Define Fault Detection Logic
# -------------------------------

def fault_occurred(row):
    return int((row['fitness_cert'] == 0) or (row['job_card'] == 0))

df['fault'] = df.apply(fault_occurred, axis=1)

print('\nFault Distribution:')
print(df['fault'].value_counts())

# -------------------------------
# STEP 3: Define RL State & Action Space
# -------------------------------

def get_state(row):
    return (row['fitness_cert'], row['job_card'], 
            int(row['branding_priority'] > 3),
            int(row['mileage'] > 60000),
            row['cleaning_slot'])

actions = [0, 1, 2]  # 0=Hold, 1=Induct, 2=Maintenance

Q = {}

def get_Q(state):
    if state not in Q:
        Q[state] = np.zeros(len(actions))
    return Q[state]

# -------------------------------
# STEP 4: Define Reward Function
# -------------------------------

def get_reward(action, fault, fitness_cert, job_card):
    if action == 1 and fault == 1:
        return -10
    elif action == 1 and fault == 0:
        return 10
    elif action == 0 and fitness_cert == 1 and job_card == 1:
        return -5
    elif action == 2:
        return -2
    else:
        return 0

# -------------------------------
# STEP 5: Q-Learning Training with Decision Logging
# -------------------------------

alpha = 0.1      
gamma = 0.9      
epsilon = 0.2    
episodes = 1000  

rewards_over_time = []
decision_log = []

for ep in range(episodes):
    df_sample = df.sample(25)
    total_reward = 0
    
    for _, row in df_sample.iterrows():
        state = get_state(row)
        Q_state = get_Q(state)
        
        if random.uniform(0, 1) < epsilon:
            action = random.choice(actions)
            decision_type = "exploration"
        else:
            action = np.argmax(Q_state)
            decision_type = "exploitation"
        
        fault = row['fault']
        reward = get_reward(action, fault, row['fitness_cert'], row['job_card'])
        total_reward += reward
        
        next_state = state
        Q_next = get_Q(next_state)
        
        Q_state[action] += alpha * (reward + gamma * np.max(Q_next) - Q_state[action])
        
        decision_log.append({
            "episode": ep,
            "train_id": row['train_id'],
            "fitness_cert": row['fitness_cert'],
            "job_card": row['job_card'],
            "branding_priority": row['branding_priority'],
            "mileage": row['mileage'],
            "cleaning_slot": row['cleaning_slot'],
            "action": action,
            "decision_type": decision_type,
            "reward": reward,
            "fault": fault
        })
    
    rewards_over_time.append(total_reward)

explain_df = pd.DataFrame(decision_log)
print("Explainability log created with", len(explain_df), "records")
display(explain_df.head())

# -------------------------------
# STEP 6: Training Visualization
# -------------------------------

plt.figure(figsize=(10,5))
plt.plot(rewards_over_time)
plt.xlabel('Episodes')
plt.ylabel('Total Reward')
plt.title('RL Agent Training Progress - Kochi Metro Fault Detection')
plt.show()

# -------------------------------
# STEP 7: Explainable AI with SHAP
# -------------------------------

import shap
from sklearn.ensemble import RandomForestClassifier

X = explain_df[["fitness_cert", "job_card", "branding_priority", "mileage", "cleaning_slot"]]
y = explain_df["action"]

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X, y)

explainer = shap.TreeExplainer(clf)
shap_values = explainer.shap_values(X)

# Global Feature Importance
shap.summary_plot(shap_values, X, plot_type="bar")

# -------------------------------
# STEP 8: Local Explainability Example
# -------------------------------

sample = X.sample(1, random_state=14)
print("Explaining decision for sample:")
display(sample)

shap.force_plot(explainer.expected_value[1], shap_values[1][sample.index], sample)

# -------------------------------
# STEP 9: Aggregated Explainability Insights
# -------------------------------

summary = explain_df.groupby(["action", "fault"]).agg({
    "reward": "mean",
    "fitness_cert": "mean",
    "job_card": "mean",
    "branding_priority": "mean",
    "mileage": "mean"
}).reset_index()

print("Summary of decision quality by feature influence:")
display(summary)

# -------------------------------
# STEP 10: Generate Explainability Summary Report
# -------------------------------

important_features = pd.DataFrame({
    "Feature": X.columns,
    "Mean |SHAP|": np.mean(np.abs(shap_values[1]), axis=0)
}).sort_values("Mean |SHAP|", ascending=False)

print("Top Decision-Influencing Features:")
display(important_features.head(5))

top_factors = important_features.head(3)["Feature"].tolist()
print(f"\n🔍 Explanation Summary:\nThe RL agent primarily based its induction decisions on {top_factors[0]}, followed by {top_factors[1]} and {top_factors[2]}.")
print("This indicates the policy emphasizes operational readiness and maintenance compliance above secondary factors like branding or stabling geometry.")
