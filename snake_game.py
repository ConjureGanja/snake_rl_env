import pygame
import numpy as np
import random

class SnakeGame:
    def __init__(self, grid_size=(20, 20)):
        pygame.init()
        self.grid_size = grid_size
        self.width, self.height = 600, 480
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Snake Game")
        self.cell_size = self.width // self.grid_size[0]
        self.snake_pos = [(self.grid_size[0] // 2, self.grid_size[1] // 2)]
        self.food_pos = self.place_food()
        self.direction = (1, 0)  # Right
        self.game_over = False
        self.score = 0

    def place_food(self):
        while True:
            x = random.randint(0, self.grid_size[0] - 1)
            y = random.randint(0, self.grid_size[1] - 1)
            if (x, y) not in self.snake_pos:
                return (x, y)

    def step(self, action):
        """
        Takes an action (0: up, 1: down, 2: left, 3: right) and updates the game state.
        Returns: state, reward, done
        """
        if action == 0:  # Up
            self.direction = (0, -1)
        elif action == 1:  # Down
            self.direction = (0, 1)
        elif action == 2:  # Left
            self.direction = (-1, 0)
        elif action == 3:  # Right
            self.direction = (1, 0)

        head_x, head_y = self.snake_pos[0]
        new_head = (head_x + self.direction[0], head_y + self.direction[1])

        # Check for game over conditions
        if (
            new_head[0] < 0
            or new_head[0] >= self.grid_size[0]
            or new_head[1] < 0
            or new_head[1] >= self.grid_size[1]
            or new_head in self.snake_pos
        ):
            self.game_over = True
            reward = -10
        else:
            self.snake_pos.insert(0, new_head)
            if new_head == self.food_pos:
                self.score += 1
                self.food_pos = self.place_food()
                reward = 10
            else:
                self.snake_pos.pop()
                reward = -0.1  # Small penalty for each step

            done = self.game_over
            return self.get_state(), reward, done

    def get_state(self):
        """Returns the current state of the game as a numpy array."""
        state = np.zeros((self.grid_size[0], self.grid_size[1], 3))
        # Snake
        for x, y in self.snake_pos:
            state[x, y, 0] = 1  # Red channel for snake
        # Food
        x, y = self.food_pos
        state[x, y, 1] = 1  # Green channel for food
        return state.flatten()  # Flatten for Q-table indexing

    def render(self):
        self.screen.fill((0, 0, 0))  # Black background
        for x, y in self.snake_pos:
            pygame.draw.rect(
                self.screen,
                (0, 255, 0),  # Green snake
                (x * self.cell_size, y * self.cell_size, self.cell_size, self.cell_size),
            )
        x, y = self.food_pos
        pygame.draw.rect(
            self.screen,
            (255, 0, 0),  # Red food
            (x * self.cell_size, y * self.cell_size, self.cell_size, self.cell_size),
        )
        pygame.display.update()

    def reset(self):
        self.snake_pos = [(self.grid_size[0] // 2, self.grid_size[1] // 2)]
        self.food_pos = self.place_food()
        self.direction = (1, 0)
        self.game_over = False
        self.score = 0
        return self.get_state()