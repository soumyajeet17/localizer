"""asymmetric_env.py
────────────────────────────────────────────────────────────────────────────
Generates the ROS2 occupancy map (.pgm + .yaml) for the L-shaped test
environment built by build_asymmetric_env.py.

RUN (plain Python, outside Isaac Sim):
  python3 research_work/asymmetric_env.py

Output:
  research_work/map_asymmetric/map.pgm
  research_work/map_asymmetric/map.yaml
"""

import math, os
import numpy as np

# ── Must match build_asymmetric_env.py ───────────────────────────────────────
WALL_T = 0.2

X_LEFT  = -4.0
X_MID   =  0.0
X_RIGHT =  4.0
Y_BOT   = -3.0
Y_MID   =  1.0
Y_TOP   =  3.0

LM_X, LM_Y = 2.0, -1.0
LM_R        = 0.2

# ── Map parameters ────────────────────────────────────────────────────────────
RESOLUTION = 0.05
PADDING    = 0.5

x_min = X_LEFT  - PADDING
x_max = X_RIGHT + PADDING
y_min = Y_BOT   - PADDING
y_max = Y_TOP   + PADDING

W = math.ceil((x_max - x_min) / RESOLUTION)
H = math.ceil((y_max - y_min) / RESOLUTION)

FREE     = 255
OCCUPIED = 0
UNKNOWN  = 205

grid = np.full((H, W), UNKNOWN, dtype=np.uint8)

# ── Helpers ───────────────────────────────────────────────────────────────────

def _col(wx):
    return int((wx - x_min) / RESOLUTION)

def _row(wy):
    return H - 1 - int((wy - y_min) / RESOLUTION)

def fill_rect(wx0, wx1, wy0, wy1, value):
    r0 = max(0, min(H-1, _row(wy1)))
    r1 = max(0, min(H-1, _row(wy0)))
    c0 = max(0, min(W-1, _col(wx0)))
    c1 = max(0, min(W-1, _col(wx1)))
    grid[r0:r1+1, c0:c1+1] = value

def draw_wall_x(y, x0, x1):
    fill_rect(x0, x1, y - WALL_T/2, y + WALL_T/2, OCCUPIED)

def draw_wall_y(x, y0, y1):
    fill_rect(x - WALL_T/2, x + WALL_T/2, y0, y1, OCCUPIED)

# ── Free space (L-shape interior) ────────────────────────────────────────────
fill_rect(X_LEFT, X_RIGHT, Y_BOT, Y_MID, FREE)   # main room
fill_rect(X_LEFT, X_MID,   Y_MID, Y_TOP, FREE)   # left wing

# ── Outer walls ───────────────────────────────────────────────────────────────
draw_wall_x(Y_BOT,  X_LEFT,  X_RIGHT)   # south
draw_wall_y(X_RIGHT, Y_BOT,  Y_MID)     # east
draw_wall_x(Y_MID,  X_MID,   X_RIGHT)   # inner step (horizontal)
draw_wall_y(X_MID,  Y_MID,   Y_TOP)     # inner step (vertical)
draw_wall_x(Y_TOP,  X_LEFT,  X_MID)     # north
draw_wall_y(X_LEFT, Y_BOT,   Y_TOP)     # west

# ── Landmark cylinder ─────────────────────────────────────────────────────────
for row in range(H):
    for col in range(W):
        wx = x_min + col * RESOLUTION
        wy = y_min + (H - 1 - row) * RESOLUTION
        if (wx - LM_X)**2 + (wy - LM_Y)**2 <= LM_R**2:
            grid[row, col] = OCCUPIED

# ── Write output ──────────────────────────────────────────────────────────────
out_dir = os.path.join(os.path.dirname(__file__), "map_asymmetric")
os.makedirs(out_dir, exist_ok=True)

pgm_path  = os.path.join(out_dir, "map.pgm")
yaml_path = os.path.join(out_dir, "map.yaml")

with open(pgm_path, "wb") as f:
    f.write(f"P5\n{W} {H}\n255\n".encode())
    f.write(grid.tobytes())

with open(yaml_path, "w") as f:
    f.write(f"image: map.pgm\n")
    f.write(f"resolution: {RESOLUTION}\n")
    f.write(f"origin: [{x_min:.4f}, {y_min:.4f}, 0.0]\n")
    f.write(f"negate: 0\n")
    f.write(f"occupied_thresh: 0.65\n")
    f.write(f"free_thresh: 0.196\n")

print(f"Wrote {pgm_path}  ({W}x{H} px)")
print(f"Wrote {yaml_path}")
print(f"PF params:  map_x_min={x_min:.1f}  map_x_max={x_max:.1f}")
print(f"            map_y_min={y_min:.1f}  map_y_max={y_max:.1f}")
print(f"            landmark_x: [{LM_X}]  landmark_y: [{LM_Y}]")
