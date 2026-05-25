"""build_asymmetric_env.py
────────────────────────────────────────────────────────────────────────────
Builds a simple L-shaped room with one cylindrical landmark in Isaac Sim.
Purpose: a smaller, easier-to-localize companion to build_symmetric_env.py.

HOW TO RUN:
  Isaac Sim → Window → Script Editor → paste this file → Shift+Enter

LAYOUT (top view, z-up, all units = metres):

  (-4, 3)──────(0, 3)
     │            │
     │   wing     │
     │           (0, 1)──────(4, 1)
     │                          │
     │       main room    [C]   │
     │                          │
  (-4,-3)─────────────────── (4,-3)

  [C] = blue cylinder landmark at (2.0, -1.0)

SUGGESTED ROBOT SPAWN:  (0.0, 0.0, 0.2)  — inside the main room

ROS2 PARTICLE FILTER PARAMS (already in localize_adaptive_asym.launch.py):
  map_x_min:   -4.5    map_x_max:  4.5
  map_y_min:   -3.5    map_y_max:  3.5
"""

import omni.usd
from pxr import UsdGeom, UsdPhysics, Gf

# ── Environment parameters ────────────────────────────────────────────────────
WALL_T = 0.2      # wall thickness  [m]
WALL_H = 0.5      # wall height     [m]

ENV_PATH    = "/World/AsymmetricEnv"
WALL_COLOR  = Gf.Vec3f(0.80, 0.80, 0.80)
FLOOR_COLOR = Gf.Vec3f(0.35, 0.35, 0.35)

# ── Room vertices (L-shape) ───────────────────────────────────────────────────
#   Main : x ∈ [-4, 4], y ∈ [-3, 1]
#   Wing : x ∈ [-4, 0], y ∈ [ 1, 3]
X_LEFT  = -4.0
X_MID   =  0.0
X_RIGHT =  4.0
Y_BOT   = -3.0
Y_MID   =  1.0
Y_TOP   =  3.0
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


# ── Primitive helpers ─────────────────────────────────────────────────────────

def _cube(name, cx, cy, cz, sx, sy, sz, color):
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


def _cylinder(name, cx, cy, cz, radius, height, color):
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


def wall_x(name, y, x0, x1):
    """Wall whose long axis runs along X (constant y), spanning [x0, x1]."""
    _cube(name,
          (x0 + x1) / 2, y, WALL_H / 2,
          x1 - x0, WALL_T, WALL_H,
          WALL_COLOR)


def wall_y(name, x, y0, y1):
    """Wall whose long axis runs along Y (constant x), spanning [y0, y1]."""
    _cube(name,
          x, (y0 + y1) / 2, WALL_H / 2,
          WALL_T, y1 - y0, WALL_H,
          WALL_COLOR)


# ── Floor (covers main room + wing) ───────────────────────────────────────────
_cube("floor_main",
      (X_LEFT + X_RIGHT) / 2, (Y_BOT + Y_MID) / 2, -WALL_T / 2,
      X_RIGHT - X_LEFT, Y_MID - Y_BOT, WALL_T,
      FLOOR_COLOR)
_cube("floor_wing",
      (X_LEFT + X_MID) / 2, (Y_MID + Y_TOP) / 2, -WALL_T / 2,
      X_MID - X_LEFT, Y_TOP - Y_MID, WALL_T,
      FLOOR_COLOR)

# ── Walls (the L outline) ─────────────────────────────────────────────────────
wall_x("wall_south",   Y_BOT,   X_LEFT,  X_RIGHT)         # full bottom
wall_y("wall_east",    X_RIGHT, Y_BOT,   Y_MID)           # right of main only
wall_x("wall_step_h",  Y_MID,   X_MID,   X_RIGHT)         # inner step (horizontal)
wall_y("wall_step_v",  X_MID,   Y_MID,   Y_TOP)           # inner step (vertical)
wall_x("wall_north",   Y_TOP,   X_LEFT,  X_MID)           # top of wing
wall_y("wall_west",    X_LEFT,  Y_BOT,   Y_TOP)           # full left

# ── Asymmetric landmark: blue cylinder in the main room ──────────────────────
LANDMARK_X, LANDMARK_Y = 2.0, -1.0
LANDMARK_R, LANDMARK_H = 0.2, WALL_H

_cylinder("landmark",
          LANDMARK_X, LANDMARK_Y, LANDMARK_H / 2,
          LANDMARK_R, LANDMARK_H,
          Gf.Vec3f(0.20, 0.45, 0.80))

# ── Done ──────────────────────────────────────────────────────────────────────
print("=" * 60)
print("  Asymmetric L-shaped Environment  —  Created OK")
print("=" * 60)
print(f"  Main room   : x ∈ [{X_LEFT}, {X_RIGHT}], y ∈ [{Y_BOT}, {Y_MID}]")
print(f"  Wing        : x ∈ [{X_LEFT}, {X_MID}], y ∈ [{Y_MID}, {Y_TOP}]")
print(f"  Wall height : {WALL_H} m   thickness: {WALL_T} m")
print(f"  Landmark    : blue cylinder @ ({LANDMARK_X}, {LANDMARK_Y}), r={LANDMARK_R} m")
print("-" * 60)
print(f"  Suggested TurtleBot3 spawn: (0.0, 0.0, 0.2)  [main room centre]")
print(f"  Map YAML matches: research_work/map_asymmetric/map.yaml")
print("=" * 60)
