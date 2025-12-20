'''# Kochi Metro Induction Fault Detection using Reinforcement Learning'''
import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt

# -------------------------------
# STEP 1: Load Synthetic Dataset
# -------------------------------

df = pd.read_csv('kochi_metro_induction_dataset.csv')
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

actions = [0, 1, 2]  # 0=Hold, 1=Induct, 2=Send to Maintenance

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
# STEP 5: Q-Learning Training Loop
# -------------------------------

alpha = 0.1      # Learning rate
gamma = 0.9      # Discount factor
epsilon = 0.2    # Exploration rate
episodes = 1000

rewards_over_time = []

for ep in range(episodes):
    df_sample = df.sample(25)
    total_reward = 0
    
    for _, row in df_sample.iterrows():
        state = get_state(row)
        Q_state = get_Q(state)
        
        if random.uniform(0, 1) < epsilon:
            action = random.choice(actions)
        else:
            action = np.argmax(Q_state)
        
        fault = row['fault']
        reward = get_reward(action, fault, row['fitness_cert'], row['job_card'])
        total_reward += reward
        
        next_state = state
        Q_next = get_Q(next_state)
        
        Q_state[action] += alpha * (reward + gamma * np.max(Q_next) - Q_state[action])
    
    rewards_over_time.append(total_reward)

# -------------------------------
# STEP 6: Visualization of Training Progress
# -------------------------------

plt.figure(figsize=(10,5))
plt.plot(rewards_over_time)
plt.xlabel('Episodes')
plt.ylabel('Total Reward')
plt.title('RL Agent Training Progress - Kochi Metro Fault Detection')
plt.show()

# -------------------------------
# STEP 7: Learned Policy Snapshot
# -------------------------------

policy = []
for s, q_vals in Q.items():
    policy.append([s, np.argmax(q_vals)])
policy_df = pd.DataFrame(policy, columns=['state', 'best_action'])
print('\nLearned Policy Snapshot:')
display(policy_df.sample(10))

# -------------------------------
# STEP 8: Baseline Fault Rate
# -------------------------------

fault_rate = df['fault'].mean() * 100
print(f'\nBaseline Fault Rate: {fault_rate:.2f}%')
print('RL agent learns to minimize faulty induction decisions over time.')
