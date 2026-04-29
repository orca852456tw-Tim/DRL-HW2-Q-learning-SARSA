import numpy as np
import matplotlib.pyplot as plt

# Hyperparameters
EPSILON = 0.1
ALPHA = 0.1
GAMMA = 0.9
EPISODES = 500

# Environment setup
ROWS = 4
COLS = 12
START = (3, 0)
GOAL = (3, 11)

# Actions: 0: up, 1: right, 2: down, 3: left
ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]

def step(state, action_idx):
    x, y = state
    dx, dy = ACTIONS[action_idx]
    nx, ny = x + dx, y + dy

    # Boundaries
    nx = max(0, min(ROWS - 1, nx))
    ny = max(0, min(COLS - 1, ny))

    next_state = (nx, ny)

    # Check cliff
    if nx == 3 and 1 <= ny <= 10:
        return START, -100, False
    
    # Check goal
    if next_state == GOAL:
        return next_state, -1, True
    
    # Normal step
    return next_state, -1, False

def choose_action(state, q_table):
    if np.random.rand() < EPSILON:
        return np.random.choice(4)
    else:
        values = q_table[state[0], state[1], :]
        return np.random.choice([a for a, v in enumerate(values) if v == np.max(values)])

def q_learning():
    q_table = np.zeros((ROWS, COLS, 4))
    rewards = []

    for _ in range(EPISODES):
        state = START
        total_reward = 0
        while state != GOAL:
            action = choose_action(state, q_table)
            next_state, reward, done = step(state, action)
            
            best_next_action = np.argmax(q_table[next_state[0], next_state[1], :])
            td_target = reward + GAMMA * q_table[next_state[0], next_state[1], best_next_action]
            td_error = td_target - q_table[state[0], state[1], action]
            q_table[state[0], state[1], action] += ALPHA * td_error
            
            total_reward += reward
            state = next_state
        
        rewards.append(total_reward)
    
    return rewards, q_table

def sarsa():
    q_table = np.zeros((ROWS, COLS, 4))
    rewards = []

    for _ in range(EPISODES):
        state = START
        action = choose_action(state, q_table)
        total_reward = 0
        
        while state != GOAL:
            next_state, reward, done = step(state, action)
            next_action = choose_action(next_state, q_table)
            
            td_target = reward + GAMMA * q_table[next_state[0], next_state[1], next_action]
            td_error = td_target - q_table[state[0], state[1], action]
            q_table[state[0], state[1], action] += ALPHA * td_error
            
            total_reward += reward
            state = next_state
            action = next_action
        
        rewards.append(total_reward)
    
    return rewards, q_table

def draw_policy(q_table_q, q_table_sarsa):
    # 0: up, 1: right, 2: down, 3: left
    arrow_map = {0: '↑', 1: '→', 2: '↓', 3: '←'}
    
    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    titles = ['Q-learning Policy', 'SARSA Policy']
    tables = [q_table_q, q_table_sarsa]
    
    for ax, title, q_table in zip(axes, titles, tables):
        ax.set_title(title)
        ax.set_xlim(0, COLS)
        ax.set_ylim(0, ROWS)
        ax.set_xticks(np.arange(COLS))
        ax.set_yticks(np.arange(ROWS))
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.grid(color='black', linestyle='-', linewidth=1)
        ax.invert_yaxis()
        
        for i in range(ROWS):
            for j in range(COLS):
                if (i, j) == GOAL:
                    ax.text(j + 0.5, i + 0.5, 'Goal', ha='center', va='center', fontsize=12, color='green')
                elif i == 3 and 1 <= j <= 10:
                    ax.text(j + 0.5, i + 0.5, 'Cliff', ha='center', va='center', fontsize=12, color='red')
                elif (i, j) == START:
                    ax.text(j + 0.5, i + 0.5, 'Start', ha='center', va='center', fontsize=12, color='blue')
                else:
                    best_action = np.argmax(q_table[i, j, :])
                    ax.text(j + 0.5, i + 0.5, arrow_map[best_action], ha='center', va='center', fontsize=18)
    
    plt.tight_layout()
    plt.savefig('cliff_policy.jpg')
    plt.close()

def main():
    # To get smoother curves, we can average over multiple runs if we want,
    # but the prompt asks for 500 episodes. Let's do a single run for 500 episodes or multiple to smooth out.
    # We will do 50 runs and average to get a smooth plot similar to Sutton & Barto.
    runs = 50
    all_q_rewards = np.zeros((runs, EPISODES))
    all_sarsa_rewards = np.zeros((runs, EPISODES))

    final_q_table_q = None
    final_q_table_sarsa = None

    for r in range(runs):
        q_rewards, q_table_q = q_learning()
        sarsa_rewards, q_table_sarsa = sarsa()
        all_q_rewards[r] = q_rewards
        all_sarsa_rewards[r] = sarsa_rewards
        if r == runs - 1:
            final_q_table_q = q_table_q
            final_q_table_sarsa = q_table_sarsa
    
    avg_q_rewards = np.mean(all_q_rewards, axis=0)
    avg_sarsa_rewards = np.mean(all_sarsa_rewards, axis=0)

    # Smooth the curve for better visualization using a moving average
    window_size = 10
    q_smooth = np.convolve(avg_q_rewards, np.ones(window_size)/window_size, mode='valid')
    sarsa_smooth = np.convolve(avg_sarsa_rewards, np.ones(window_size)/window_size, mode='valid')

    plt.figure(figsize=(10, 6))
    plt.plot(sarsa_smooth, label='SARSA', color='blue')
    plt.plot(q_smooth, label='Q-learning', color='red')
    plt.xlabel('Episodes')
    plt.ylabel('Sum of rewards during episode')
    plt.title('Cliff Walking: SARSA vs Q-learning')
    plt.legend()
    plt.grid(True)
    
    # Save the figure
    plt.savefig('cliff_walking_reward.png')
    plt.close()
    
    # Draw policy
    draw_policy(final_q_table_q, final_q_table_sarsa)
    print("Training complete. Plots saved as cliff_walking_reward.png and cliff_policy.jpg")

if __name__ == "__main__":
    main()
