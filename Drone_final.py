import heapq
import numpy as np
import matplotlib.pyplot as plt
import random
import time

# --- Environment ---
def create_environment(width, height, obstacle_ratio=0.2, seed=None):
    if seed is not None:
        random.seed(seed)
    grid = np.zeros((height, width), dtype=int)
    for y in range(height):
        for x in range(width):
            if (x, y) not in [(0, 0), (width-1, height-1)]:
                if random.random() < obstacle_ratio:
                    grid[y, x] = 1
    return grid

# --- A* search ---
MOVES = [(1,0), (-1,0), (0,1), (0,-1)]
def heuristic(a, b): return abs(a[0]-b[0]) + abs(a[1]-b[1])

def a_star(start, goal, grid):
    rows, cols = grid.shape
    open_heap = [(heuristic(start, goal), 0, start)]
    came_from = {}
    gscore = {start: 0}
    closed = set()

    while open_heap:
        f, g, current = heapq.heappop(open_heap)
        if current in closed: continue
        if current == goal: return reconstruct(came_from, current)
        closed.add(current)

        for dx, dy in MOVES:
            nx, ny = current[0]+dx, current[1]+dy
            if 0 <= nx < cols and 0 <= ny < rows and grid[ny, nx]==0:
                neighbor = (nx, ny)
                newg = g+1
                if newg < gscore.get(neighbor, 1e9):
                    came_from[neighbor] = current
                    gscore[neighbor] = newg
                    heapq.heappush(open_heap, (newg+heuristic(neighbor, goal), newg, neighbor))
    return None

def reconstruct(came_from, cur):
    path=[cur]
    while cur in came_from:
        cur = came_from[cur]
        path.append(cur)
    path.reverse()
    return path

# --- Animate ---
def animate(grid, path, start, goal, delay=0.3):
    plt.figure(figsize=(6,4))
    plt.imshow(grid, cmap="gray_r", origin="lower")
    plt.scatter(start[0], start[1], c="green", s=100, marker="o", label="Start")
    plt.scatter(goal[0], goal[1], c="red", s=100, marker="X", label="Goal")
    plt.legend()

    for (x,y) in path:
        print(f"→ ({x},{y})")
        plt.scatter(x, y, c="blue", s=50, marker="o")
        plt.pause(delay)
    plt.show()

# --- Main ---
if __name__=="__main__":
    grid = create_environment(15, 10, 0.2, seed=1)
    start, goal = (0,0), (14,9)
    path = a_star(start, goal, grid)
    if path:
        animate(grid, path, start, goal, delay=0.2)
    else:
        print("No path found!")
