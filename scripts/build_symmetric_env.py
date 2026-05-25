"""build_symmetric_env.py
────────────────────────────────────────────────────────────────────────────
Builds a symmetric 4-room + cross-corridor environment in Isaac Sim
for particle filter (Monte Carlo) localization research with TurtleBot3.

HOW TO RUN:
  Isaac Sim → Window → Script Editor → paste this file → Shift+Enter

LAYOUT (top view, z-up, all units = metres):

  ┌───────────┬──┬───────────┐
  │           │  │           │
  │  Room 2   │  │  Room 1   │
  │   (NW)    │  │   (NE)    │
  ├─────  ────┤  ├────  ─────┤
  ══════════════════════════════  ← horizontal corridor
  ├─────  ────┤  ├────  ─────┤
  │   (SW)    │  │   (SE)    │
  │  Room 3   │  │  Room 4   │
  │           │  │           │
  └───────────┴──┴───────────┘
              ↑↑
        vertical corridor

All 4 rooms are geometrically identical — the LiDAR aboard the TurtleBot3
sees the same wall signature in every room, creating the perceptual ambiguity
that challenges a particle filter / Monte Carlo localiser.

TYPICAL WORKFLOW:
  1. Run this script  →  environment appears in the stage
  2. Add TurtleBot3   →  suggested spawn: (0, 0, 0.2) at corridor junction
  3. Run your particle filter node and watch it resolve the 4-way ambiguity
"""

import omni.usd
from pxr import UsdGeom, UsdPhysics, Gf

# ── Tunable parameters ────────────────────────────────────────────────────────
ROOM_W = 5.0    # room width  along x  [m]
ROOM_D = 5.0    # room depth  along y  [m]
CORR_W = 2.0    # corridor width        [m]  (both x and y corridors)
WALL_T = 0.2    # wall thickness        [m]
WALL_H = 0.5    # wall height           [m]
DOOR_W = 1.2    # doorway opening width [m]  (per room, centred on each inner wall)

ENV_PATH    = "/World/SymmetricEnv"
WALL_COLOR  = Gf.Vec3f(0.80, 0.80, 0.80)   # light grey walls
FLOOR_COLOR = Gf.Vec3f(0.35, 0.35, 0.35)   # dark grey floor
# ─────────────────────────────────────────────────────────────────────────────

stage = omni.usd.get_context().get_stage()

# Wipe previous build so the script is safely re-runnable
old_prim = stage.GetPrimAtPath(ENV_PATH)
if old_prim:
    stage.RemovePrim(ENV_PATH)

UsdGeom.Xform.Define(stage, ENV_PATH)

# Physics scene (only create if none exists yet)
_PHYS_PATH = "/World/PhysicsScene"
if not stage.GetPrimAtPath(_PHYS_PATH):
    scene = UsdPhysics.Scene.Define(stage, _PHYS_PATH)
    scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr().Set(9.81)

# ── Derived dimensions ────────────────────────────────────────────────────────
hc   = CORR_W / 2          # half corridor width         = 1.0
hw   = hc + ROOM_W          # half total env width        = 6.0
hd   = hc + ROOM_D          # half total env depth        = 6.0
rc_x = hc + ROOM_W / 2     # room centre x offset        = 3.5
rc_y = hc + ROOM_D / 2     # room centre y offset        = 3.5

# ── Primitive helpers ─────────────────────────────────────────────────────────

def _cube(name: str,
          cx: float, cy: float, cz: float,
          sx: float, sy: float, sz: float,
          color: Gf.Vec3f):
    """Place a USD Cube prim scaled to (sx, sy, sz) centred at (cx, cy, cz)."""
    path  = f"{ENV_PATH}/{name}"
    xform = UsdGeom.Xform.Define(stage, path)
    cube  = UsdGeom.Cube.Define(stage, path + "/mesh")
    cube.GetSizeAttr().Set(1.0)
    xf = UsdGeom.Xformable(xform)
    xf.AddTranslateOp().Set(Gf.Vec3f(cx, cy, cz))
    xf.AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))
    cube.GetDisplayColorAttr().Set([color])
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def _cylinder(name: str,
              cx: float, cy: float, cz: float,
              radius: float, height: float,
              color: Gf.Vec3f):
    """Place a USD Cylinder prim centred at (cx, cy, cz), axis = Z."""
    path  = f"{ENV_PATH}/{name}"
    xform = UsdGeom.Xform.Define(stage, path)
    cyl   = UsdGeom.Cylinder.Define(stage, path + "/mesh")
    cyl.GetRadiusAttr().Set(radius)
    cyl.GetHeightAttr().Set(height)
    cyl.GetAxisAttr().Set("Z")
    xf = UsdGeom.Xformable(xform)
    xf.AddTranslateOp().Set(Gf.Vec3f(cx, cy, cz))
    cyl.GetDisplayColorAttr().Set([color])
    UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())


def wall_x(name: str, y: float, x0: float, x1: float,
           door_cx: float = None):
    """
    Wall whose long axis runs along X (constant y), spanning [x0, x1].
    Optional centred doorway at door_cx leaves a gap of DOOR_W.
    """
    if door_cx is None:
        _cube(name,
              (x0 + x1) / 2, y, WALL_H / 2,
              x1 - x0, WALL_T, WALL_H,
              WALL_COLOR)
    else:
        dh = DOOR_W / 2
        left_end  = door_cx - dh
        right_start = door_cx + dh
        if left_end > x0 + 1e-6:
            _cube(name + "_a",
                  (x0 + left_end) / 2, y, WALL_H / 2,
                  left_end - x0, WALL_T, WALL_H,
                  WALL_COLOR)
        if right_start < x1 - 1e-6:
            _cube(name + "_b",
                  (right_start + x1) / 2, y, WALL_H / 2,
                  x1 - right_start, WALL_T, WALL_H,
                  WALL_COLOR)


def wall_y(name: str, x: float, y0: float, y1: float,
           door_cy: float = None):
    """
    Wall whose long axis runs along Y (constant x), spanning [y0, y1].
    Optional centred doorway at door_cy leaves a gap of DOOR_W.
    """
    if door_cy is None:
        _cube(name,
              x, (y0 + y1) / 2, WALL_H / 2,
              WALL_T, y1 - y0, WALL_H,
              WALL_COLOR)
    else:
        dh = DOOR_W / 2
        bot_end    = door_cy - dh
        top_start  = door_cy + dh
        if bot_end > y0 + 1e-6:
            _cube(name + "_a",
                  x, (y0 + bot_end) / 2, WALL_H / 2,
                  WALL_T, bot_end - y0, WALL_H,
                  WALL_COLOR)
        if top_start < y1 - 1e-6:
            _cube(name + "_b",
                  x, (top_start + y1) / 2, WALL_H / 2,
                  WALL_T, y1 - top_start, WALL_H,
                  WALL_COLOR)


# ── Floor ─────────────────────────────────────────────────────────────────────
_cube("floor",
      0, 0, -WALL_T / 2,
      2 * hw + 2 * WALL_T,
      2 * hd + 2 * WALL_T,
      WALL_T,
      FLOOR_COLOR)

# ── Outer boundary walls (4 sides, no openings) ───────────────────────────────
wall_x("outer_N",  hd + WALL_T / 2,  -(hw + WALL_T),  hw + WALL_T)
wall_x("outer_S", -(hd + WALL_T / 2), -(hw + WALL_T),  hw + WALL_T)
wall_y("outer_E",  hw + WALL_T / 2,  -(hd + WALL_T),  hd + WALL_T)
wall_y("outer_W", -(hw + WALL_T / 2), -(hd + WALL_T),  hd + WALL_T)

# ── Inner walls: each room has 2 corridor-facing walls, each with 1 door ──────
# The other 2 walls of each room are shared with the outer boundary.
# All doors are centred on their respective wall → rooms look identical inside.

# Room 1 – NE  (x ∈ [+hc, +hw],  y ∈ [+hc, +hd])
wall_x("rm1_S",  hc,  hc,  hw, door_cx= rc_x)   # south inner wall
wall_y("rm1_W",  hc,  hc,  hd, door_cy= rc_y)   # west  inner wall

# Room 2 – NW  (x ∈ [-hw, -hc],  y ∈ [+hc, +hd])
wall_x("rm2_S",  hc, -hw, -hc, door_cx=-rc_x)
wall_y("rm2_E", -hc,  hc,  hd, door_cy= rc_y)

# Room 3 – SW  (x ∈ [-hw, -hc],  y ∈ [-hd, -hc])
wall_x("rm3_N", -hc, -hw, -hc, door_cx=-rc_x)
wall_y("rm3_E", -hc, -hd, -hc, door_cy=-rc_y)

# Room 4 – SE  (x ∈ [+hc, +hw],  y ∈ [-hd, -hc])
wall_x("rm4_N", -hc,  hc,  hw, door_cx= rc_x)
wall_y("rm4_W",  hc, -hd, -hc, door_cy=-rc_y)

# ── Asymmetric landmark: small pillar in Room 1 (NE) only ────────────────────
# Placed in the inner corner (closest to corridor junction) so the TurtleBot's
# LiDAR sees a distinctive close-range return the moment it enters Room 1.
# This gives the particle filter a unique signature to snap onto.
#
# Pillar position: 0.8 m away from each inner wall (x = hc+0.8, y = hc+0.8)
PILLAR_R = 0.2   # cylinder radius [m]
PILLAR_H = WALL_H

_px = hc + 0.8   # = 1.8  (x, just inside Room 1's inner corner)
_py = hc + 0.8   # = 1.8  (y)

_cylinder("landmark_pillar",
          _px, _py, PILLAR_H / 2,
          PILLAR_R, PILLAR_H,
          Gf.Vec3f(0.20, 0.45, 0.80))   # blue — visually distinct

# ── Done ──────────────────────────────────────────────────────────────────────
print("=" * 60)
print("  Symmetric 4-Room Environment  —  Created OK")
print("=" * 60)
print(f"  Room size      : {ROOM_W} m × {ROOM_D} m  (each room)")
print(f"  Corridor width : {CORR_W} m")
print(f"  Door width     : {DOOR_W} m  (centred, 2 per room)")
print(f"  Wall height    : {WALL_H} m")
print(f"  Total footprint: {2*(hw+WALL_T):.2f} m × {2*(hd+WALL_T):.2f} m")
print("-" * 60)
print("  Room centres (for TurtleBot spawn / goal poses):")
print(f"    Room 1 NE → ({+rc_x:.1f},  {+rc_y:.1f}, 0.2)")
print(f"    Room 2 NW → ({-rc_x:.1f},  {+rc_y:.1f}, 0.2)")
print(f"    Room 3 SW → ({-rc_x:.1f}, {-rc_y:.1f}, 0.2)")
print(f"    Room 4 SE → ({+rc_x:.1f}, {-rc_y:.1f}, 0.2)")
print("-" * 60)
print("  Suggested TurtleBot3 spawn: (0.0, 0.0, 0.2)  [corridor junction]")
print("-" * 60)
print("  Asymmetric landmark: blue pillar in Room 1 (NE)")
print(f"    Pillar centre: ({_px:.1f}, {_py:.1f})  —  inner corner of Room 1")
print("    Particle filter should converge once the robot enters Room 1")
print("=" * 60)
