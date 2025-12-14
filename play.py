import pygame
import numpy as np
from snake_game import SnakeGame
from q_learning_agent import QLearningAgent

def play(filename="q_table.npy"):
    grid_size = (20, 20)
    state_size = grid_size[0] * grid_size[1]
    action_size = 4
    agent = QLearningAgent(state_size, action_size)
    agent.load_q_table(filename)

    game = SnakeGame(grid_size)
    done = False

    while not done:
        state = game.get_state()
        action = agent.choose_action(state)
        next_state, reward, done = game.step(action)
        game.render()
        pygame.time.delay(50)

        if done:
            print("Game Over! Score:", game.score)
            pygame.time.delay(2000)  # Pause before exiting
            break

if __name__ == "__main__":
    play()