import pygame
import numpy as np
import random
import sys

TILE_SIZE = 80
MAP = [
    ["S","F","F","F"],
    ["F","H","F","H"],
    ["F","F","F","H"],
    ["H","F","F","G"]
]

ROWS = len(MAP)
COLS = len(MAP[0])
WIDTH = COLS * TILE_SIZE
HEIGHT = ROWS * TILE_SIZE

# Q-learning
alpha = 0.2
gamma = 0.95
epsilon = 1.0
epsilon_decay = 0.995
epsilon_min = 0.05

EPISODES = 800
MAX_STEPS = 50

n_states = ROWS * COLS
n_actions = 4
q_table = np.zeros((n_states, n_actions))

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("FrozenLake Q-Learning (TRAINING)")
clock = pygame.time.Clock()

COLORS = {
    "S": (173, 216, 230),
    "F": (240, 248, 255),
    "H": (100, 100, 100),
    "G": (50, 205, 50),
    "P": (255, 0, 0)
}

def draw(player_pos, episode):
    screen.fill((0,0,0))
    for y in range(ROWS):
        for x in range(COLS):
            rect = pygame.Rect(x*TILE_SIZE, y*TILE_SIZE, TILE_SIZE, TILE_SIZE)
            pygame.draw.rect(screen, COLORS[MAP[y][x]], rect)
            pygame.draw.rect(screen, (0,0,0), rect, 2)

    px, py = player_pos
    pygame.draw.rect(screen, COLORS["P"], (px*TILE_SIZE, py*TILE_SIZE, TILE_SIZE, TILE_SIZE))

    font = pygame.font.SysFont(None, 24)
    text = font.render(f"Episode: {episode}", True, (0,0,0))
    screen.blit(text, (5,5))

    pygame.display.flip()

def pos_to_state(pos):
    x, y = pos
    return y * COLS + x

def step(pos, action):
    x, y = pos

    if action == 0 and x > 0: x -= 1
    if action == 1 and y < ROWS-1: y += 1
    if action == 2 and x < COLS-1: x += 1
    if action == 3 and y > 0: y -= 1

    tile = MAP[y][x]

    reward = -0.04
    done = False

    if tile == "H":
        reward = -1
        done = True
    elif tile == "G":
        reward = 1
        done = True

    return (x, y), reward, done

print("Training started...")

for episode in range(1, EPISODES + 1):
    pos = (0,0)
    state = pos_to_state(pos)

    for _ in range(MAX_STEPS):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        if random.random() < epsilon:
            action = random.randint(0,3)
        else:
            action = np.argmax(q_table[state])

        next_pos, reward, done = step(pos, action)
        next_state = pos_to_state(next_pos)

        q_table[state, action] += alpha * (
            reward + gamma * np.max(q_table[next_state]) - q_table[state, action]
        )

        pos = next_pos
        state = next_state

        draw(pos, episode)
        clock.tick(15)

        if done:
            break

    epsilon = max(epsilon_min, epsilon * epsilon_decay)

print("Training finished!")

pygame.display.set_caption("FrozenLake Q-Learning (TRAINED)")
pos = (0,0)

while True:
    clock.tick(5)
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit()

    state = pos_to_state(pos)
    max_q = np.max(q_table[state])
    best_actions = np.where(q_table[state] == max_q)[0]
    action = np.random.choice(best_actions)
    pos, _, done = step(pos, action)
    draw(pos, "TRAINED")

    if done:
        pygame.time.delay(1000)
        pos = (0,0)
