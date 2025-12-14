import pygame
import numpy as np
from snake_game import SnakeGame
from q_learning_agent import QLearningAgent
import matplotlib.pyplot as plt

def train(episodes=1000, filename="q_table.npy"):
    grid_size = (20, 20)
    state_size = grid_size[0] * grid_size[1]
    action_size = 4  # Up, Down, Left, Right
    agent = QLearningAgent(state_size, action_size)
    agent.load_q_table(filename)

    rewards = []
    epsilons = []

    for episode in range(episodes):
        game = SnakeGame(grid_size)
        state = game.reset()
        done = False
        total_reward = 0

        while not done:
            action = agent.choose_action(state)
            next_state, reward, done = game.step(action)
            agent.update_q_table(state, action, reward, next_state)
            state = next_state
            total_reward += reward
            game.render()
            pygame.time.delay(50)  # Adjust for speed

            if done:
                break

        rewards.append(total_reward)
        epsilons.append(agent.epsilon)

        if (episode + 1) % 100 == 0:
            print(f"Episode {episode + 1}/{episodes}, Total Reward: {total_reward}, Epsilon: {agent.epsilon}")

    agent.save_q_table(filename)

    # Plotting
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(rewards)
    plt.title("Total Reward per Episode")
    plt.xlabel("Episode")
    plt.ylabel("Reward")

    plt.subplot(1, 2, 2)
    plt.plot(epsilons)
    plt.title("Epsilon Decay")
    plt.xlabel("Episode")
    plt.ylabel("Epsilon")

    plt.tight_layout()
    plt.show()