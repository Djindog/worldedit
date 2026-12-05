"""Optional gallery-demo movement guard from gallery-world. Disabled in model-only runs.

These rectangles are authored room geometry. They apply only to this opt-in demo mode.
"""
TILE = 16
ENTRANCE = (17 * TILE + 8, 19 * TILE)
FLOOR = (TILE, 5 * TILE, 35 * TILE, 21 * TILE)
DISPLAY_WALL = (7 * TILE, 10 * TILE, 29 * TILE, 15 * TILE)
DIRECTIONS = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}


def player_cell(memory):
    return memory.cam_x + memory.player_vx, memory.cam_y + memory.player_vy


def blocks(start, memory, action):
    if action not in DIRECTIONS:
        return False
    x, y = player_cell(memory)
    dx, dy = DIRECTIONS[action]
    x = ENTRANCE[0] + 4 * (x - start[0] + dx)
    y = ENTRANCE[1] + 4 * (y - start[1] + dy)
    left, top, right, bottom = FLOOR
    if x < left or y < top or x + TILE > right or y + TILE > bottom:
        return True
    left, top, right, bottom = DISPLAY_WALL
    return x < right and x + TILE > left and y < bottom and y + TILE > top
