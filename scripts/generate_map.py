"""generate_map.py
────────────────────────────────────────────────────────────────────────────
Generates a ROS2-compatible 2D occupancy map (.pgm + .yaml) directly from
the known geometry of the symmetric 4-room Isaac Sim environment.
No SLAM needed — the map is built from the same parameters used in
build_symmetric_env.py.

RUN (plain Python, outside Isaac Sim):
  python3 research_work/generate_map.py

Output:
  research_work/map/map.pgm
  research_work/map/map.yaml

Load in RViz:
  ros2 run nav2_map_server map_server \
      --ros-args -p yaml_filename:=$(pwd)/research_work/map/map.yaml

  In RViz: Add → Map → topic /map
"""

import math
import os
import struct

import numpy as np

# ── Environment parameters (must match build_symmetric_env.py) ───────────────
ROOM_W = 5.0
ROOM_D = 5.0
CORR_W = 2.0
WALL_T = 0.2
DOOR_W = 1.2

hc   = CORR_W / 2          # = 1.0
hw   = hc + ROOM_W          # = 6.0
hd   = hc + ROOM_D          # = 6.0
rc_x = hc + ROOM_W / 2     # = 3.5  (room-centre x offset)
rc_y = hc + ROOM_D / 2     # = 3.5  (room-centre y offset)

# Asymmetric landmark (cylinder pillar in Room 1)
PILLAR_R = 0.2          # cylinder radius [m]
_px, _py = hc + 0.8, hc + 0.8   # = 1.8, 1.8

# ── Map parameters ────────────────────────────────────────────────────────────
RESOLUTION = 0.05   # metres per cell
PADDING    = 0.6    # extra free space around outer wall (metres)

x_min = -(hw + WALL_T + PADDING)   # = -6.8
x_max =  (hw + WALL_T + PADDING)   # =  6.8
y_min = -(hd + WALL_T + PADDING)   # = -6.8
y_max =  (hd + WALL_T + PADDING)   # =  6.8

W = math.ceil((x_max - x_min) / RESOLUTION)   # grid width  (cols)
H = math.ceil((y_max - y_min) / RESOLUTION)   # grid height (rows)

# ROS occupancy values
FREE     = 255
OCCUPIED = 0
UNKNOWN  = 205

# ── Grid helpers ──────────────────────────────────────────────────────────────

grid = np.full((H, W), UNKNOWN, dtype=np.uint8)

def world_to_grid(wx, wy):
    """World (x, y) → (row, col).  Row 0 = top (max y)."""
    col = (wx - x_min) / RESOLUTION
    row = H - 1 - (wy - y_min) / RESOLUTION
    return row, col

def fill_rect(wx0, wx1, wy0, wy1, value):
    """Fill the rectangle [wx0,wx1] × [wy0,wy1] with value (world coords)."""
    r0, c0 = world_to_grid(wx0, wy1)   # top-left  (high y → low row)
    r1, c1 = world_to_grid(wx1, wy0)   # bot-right (low  y → high row)
    r0 = max(0, int(math.floor(r0)))
    r1 = min(H - 1, int(math.ceil(r1)))
    c0 = max(0, int(math.floor(c0)))
    c1 = min(W - 1, int(math.ceil(c1)))
    grid[r0:r1 + 1, c0:c1 + 1] = value

def draw_wall_x(y_centre, x0, x1, door_cx=None):
    """
    Horizontal wall (constant y) spanning [x0, x1].
    Optional doorway centred at door_cx of width DOOR_W.
    """
    yt = y_centre + WALL_T / 2
    yb = y_centre - WALL_T / 2
    if door_cx is None:
        fill_rect(x0, x1, yb, yt, OCCUPIED)
    else:
        dh = DOOR_W / 2
        if x0 < door_cx - dh:
            fill_rect(x0, door_cx - dh, yb, yt, OCCUPIED)
        if door_cx + dh < x1:
            fill_rect(door_cx + dh, x1, yb, yt, OCCUPIED)

def draw_wall_y(x_centre, y0, y1, door_cy=None):
    """
    Vertical wall (constant x) spanning [y0, y1].
    Optional doorway centred at door_cy of width DOOR_W.
    """
    xl = x_centre - WALL_T / 2
    xr = x_centre + WALL_T / 2
    if door_cy is None:
        fill_rect(xl, xr, y0, y1, OCCUPIED)
    else:
        dh = DOOR_W / 2
        if y0 < door_cy - dh:
            fill_rect(xl, xr, y0, door_cy - dh, OCCUPIED)
        if door_cy + dh < y1:
            fill_rect(xl, xr, door_cy + dh, y1, OCCUPIED)

# ── Build map ─────────────────────────────────────────────────────────────────

# 1. Free space: the navigable interior (inside outer boundary)
fill_rect(-hw, hw, -hd, hd, FREE)

# 2. Outer boundary walls
draw_wall_x( hd + WALL_T / 2, -(hw + WALL_T),  hw + WALL_T)   # N
draw_wall_x(-(hd + WALL_T / 2), -(hw + WALL_T),  hw + WALL_T)  # S
draw_wall_y( hw + WALL_T / 2, -(hd + WALL_T),  hd + WALL_T)   # E
draw_wall_y(-(hw + WALL_T / 2), -(hd + WALL_T),  hd + WALL_T)  # W

# 3. Inner walls (rooms → corridor, each with one centred door)
# Room 1 – NE
draw_wall_x( hc,  hc,  hw, door_cx= rc_x)   # south inner wall
draw_wall_y( hc,  hc,  hd, door_cy= rc_y)   # west  inner wall
# Room 2 – NW
draw_wall_x( hc, -hw, -hc, door_cx=-rc_x)
draw_wall_y(-hc,  hc,  hd, door_cy= rc_y)
# Room 3 – SW
draw_wall_x(-hc, -hw, -hc, door_cx=-rc_x)
draw_wall_y(-hc, -hd, -hc, door_cy=-rc_y)
# Room 4 – SE
draw_wall_x(-hc,  hc,  hw, door_cx= rc_x)
draw_wall_y( hc, -hd, -hc, door_cy=-rc_y)

# 4. Asymmetric landmark cylinder (Room 1 NE, inner corner) — rasterise circle
r_cells = PILLAR_R / RESOLUTION
for row in range(H):
    for col in range(W):
        wx = x_min + col * RESOLUTION
        wy = y_min + (H - 1 - row) * RESOLUTION
        if (wx - _px) ** 2 + (wy - _py) ** 2 <= PILLAR_R ** 2:
            grid[row, col] = OCCUPIED

# ── Write PGM ────────────────────────────────────────────────────────────────
out_dir = os.path.join(os.path.dirname(__file__), "map")
os.makedirs(out_dir, exist_ok=True)

pgm_path  = os.path.join(out_dir, "map.pgm")
yaml_path = os.path.join(out_dir, "map.yaml")

with open(pgm_path, "wb") as f:
    # PGM P5 header
    header = f"P5\n# 4-room symmetric env\n{W} {H}\n255\n"
    f.write(header.encode("ascii"))
    f.write(grid.tobytes())

print(f"[generate_map] Wrote {pgm_path}  ({W}×{H} px, {RESOLUTION} m/px)")

# ── Write YAML ────────────────────────────────────────────────────────────────
# origin = world coords of the bottom-left pixel corner
origin_x = x_min
origin_y = y_min

yaml_content = f"""\
image: map.pgm
resolution: {RESOLUTION}
origin: [{origin_x:.4f}, {origin_y:.4f}, 0.0]
negate: 0
occupied_thresh: 0.65
free_thresh: 0.196
"""

with open(yaml_path, "w") as f:
    f.write(yaml_content)

print(f"[generate_map] Wrote {yaml_path}")
print()
print("  Serve the map:")
print(f"    ros2 run nav2_map_server map_server \\")
print(f"        --ros-args -p yaml_filename:=$(pwd)/research_work/map/map.yaml")
print()
print("  In RViz:")
print("    Fixed Frame = map")
print("    Add → By topic → /map (OccupancyGrid)")
print()
print(f"  Environment extent: {x_min:.1f} → {x_max:.1f} m  (x)")
print(f"                      {y_min:.1f} → {y_max:.1f} m  (y)")
print(f"  Grid size: {W} × {H} cells")
