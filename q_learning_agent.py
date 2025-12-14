import numpy as np
import random

class QLearningAgent:
    def __init__(self, state_size, action_size, learning_rate=0.1, discount_factor=0.9, epsilon=1.0, epsilon_decay=0.001):
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.q_table = np.zeros((state_size, action_size))

    def choose_action(self, state):
        if random.uniform(0, 1) < self.epsilon:
            return random.randint(0, self.action_size - 1)
        else:
            return np.argmax(self.q_table[state, :])

    def update_q_table(self, state, action, reward, next_state):
        best_next_q = np.max(self.q_table[next_state, :])
        td_target = reward + self.discount_factor * best_next_q
        td_error = td_target - self.q_table[state, action]
        self.q_table[state, action] += self.learning_rate * td_error

        self.epsilon = max(self.epsilon - self.epsilon_decay, 0.01)  # Decay epsilon

    def load_q_table(self, filename):
        try:
            self.q_table = np.load(filename)
        except FileNotFoundError:
            print("Q-table file not found. Starting with a new Q-table.")

    def save_q_table(self, filename):
        np.save(filename, self.q_table)