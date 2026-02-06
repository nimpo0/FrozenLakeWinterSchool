import gymnasium as gym
import numpy as np
import random
import time
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
from datetime import datetime
import matplotlib
matplotlib.use('Agg')

ENV_NAME = "FrozenLake-v1"
MAP_NAME = "4x4"
IS_SLIPPERY = False

TRAIN_EPISODES = 10000
MAX_STEPS = 100
LEARNING_RATE = 0.7
DISCOUNT_RATE = 0.95
EPSILON_START = 1.0
EPSILON_DECAY = 0.005
EPSILON_MIN = 0.01

def save_plots(rewards):
    plt.figure(figsize=(10, 5))
    plt.plot(rewards, color='cyan', alpha=0.3, label='Raw Reward')
    
    window_size = 50
    if len(rewards) >= window_size:
        moving_avg = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
        plt.plot(range(window_size-1, len(rewards)), moving_avg, color='blue', linewidth=2, label='Moving Avg (50 eps)')
    
    plt.title(f"Agent Learning Progress ({ENV_NAME})")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    folder_path = "rl-methods/experiments"
    os.makedirs(folder_path, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{folder_path}/frozenlake_q-learning_metrics_{timestamp}.png"
    
    plt.savefig(filename)
    print(f"Metrics saved to {filename}")
    plt.close()

def watch_agent(qtable=None, delay=0.1):
    env = gym.make(ENV_NAME, map_name=MAP_NAME, is_slippery=IS_SLIPPERY, render_mode="human")
    state, info = env.reset()
    done = False
    total_reward = 0
    
    print("\nSimulation Started...")
    
    for step in range(MAX_STEPS):
        if qtable is None:
            action = env.action_space.sample()
        else:
            max_q = np.max(qtable[state])
            best_actions = np.where(qtable[state] == max_q)[0]
            action = np.random.choice(best_actions)

        new_state, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
        state = new_state
        
        time.sleep(delay)
        if done:
            break
            
    print(f"Episode finished. Total Reward: {total_reward}\n")
    env.close()

# Q-LEARNING TRAINING
def train_agent():
    env = gym.make(
        ENV_NAME,
        map_name=MAP_NAME,
        is_slippery=IS_SLIPPERY,
        render_mode=None
    )

    state_size = env.observation_space.n
    action_size = env.action_space.n
    qtable = np.zeros((state_size, action_size))

    epsilon = EPSILON_START
    rewards_history = []

    print(f"🔄 Training for {TRAIN_EPISODES} episodes...")

    for _ in tqdm(range(TRAIN_EPISODES)):
        state, _ = env.reset()
        episode_reward = 0

        for _ in range(MAX_STEPS):
            if random.uniform(0, 1) < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(qtable[state])

            next_state, reward, terminated, truncated, _ = env.step(action)

            qtable[state, action] += LEARNING_RATE * (
                reward + DISCOUNT_RATE * np.max(qtable[next_state]) - qtable[state, action]
            )

            state = next_state
            episode_reward += reward

            if terminated or truncated:
                break

        rewards_history.append(episode_reward)
        epsilon = max(EPSILON_MIN, epsilon - EPSILON_DECAY)

    env.close()
    save_plots(rewards_history)
    return qtable


if __name__ == "__main__":
    print(f"Q-Learning on FrozenLake ({MAP_NAME}, Slippery={IS_SLIPPERY})")

    input("\nPress [Enter] to watch UNTRAINED agent...")
    watch_agent(qtable=None, delay=0.1)
    
    input("Press [Enter] to TRAIN the agent and generate plots...")
    trained_qtable = train_agent()
    print("Training Complete! Check 'rl-methods/experiments' for metrics.")

    while True:
        input("Press [Enter] to watch TRAINED agent...")
        watch_agent(qtable=trained_qtable, delay=0.2)
