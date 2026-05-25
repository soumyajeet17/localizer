"""setup_asym_demo.py
────────────────────────────────────────────────────────────────────────────
One-shot scene setup for adaptive-map-maintenance demos on the asymmetric env.

What it does (in order):
  1. Stops simulation if currently playing.
  2. Wipes prior env prims (Symmetric / Asymmetric), prior robot, prior
     ActionGraph — so the script is safely re-runnable.
  3. Builds the L-shaped asymmetric env with one blue cylindrical landmark.
  4. Spawns TurtleBot3 burger at (0, 0, 0.2) — main-room centre.
  5. Rebuilds the ROS2 OmniGraph (/scan, /odom, /cmd_vel → diff drive).
  6. Presses Play.

HOW TO RUN:
  Isaac Sim → Window → Script Editor → paste this file → Shift+Enter

AFTER THIS RUNS:
  In a host shell:
    docker exec -it devcontainer-isaac_sim_dev-1 bash -lc \
      'source install/setup.bash && ros2 launch localizer localize_adaptive_asym.launch.py'
  Then teleop / set initial pose in RViz, drive around, watch /adaptive_map.
"""

import omni.usd                # type: ignore
import omni.kit.app            # type: ignore
import omni.timeline           # type: ignore
import omni.graph.core as og   # type: ignore

from pxr import UsdGeom, UsdPhysics, Gf

# ─────────────────────────────────────────────────────────────────────────────
# 0. STOP SIM (safe re-entry)
# ─────────────────────────────────────────────────────────────────────────────
timeline = omni.timeline.get_timeline_interface()
if timeline.is_playing():
    timeline.stop()
    print("[setup] Stopped sim.")

stage = omni.usd.get_context().get_stage()

# ─────────────────────────────────────────────────────────────────────────────
# 1. WIPE PRIOR STATE
# ─────────────────────────────────────────────────────────────────────────────
ROBOT_PATH = "/World/turtlebot3_burger"
ENV_PATH   = "/World/AsymmetricEnv"
GRAPH_PATH = "/World/ActionGraph"

for p in ["/World/SymmetricEnv", ENV_PATH, ROBOT_PATH, GRAPH_PATH]:
    if stage.GetPrimAtPath(p):
        stage.RemovePrim(p)
        print(f"[setup] Removed {p}")

# Ensure /World exists
if not stage.GetPrimAtPath("/World"):
    UsdGeom.Xform.Define(stage, "/World")

# ─────────────────────────────────────────────────────────────────────────────
# 2. EXTENSIONS
# ─────────────────────────────────────────────────────────────────────────────
_REQUIRED = [
    "omni.isaac.range_sensor",
    "omni.isaac.core_nodes",
    "omni.isaac.ros2_bridge",
    "omni.isaac.wheeled_robots",
]
mgr = omni.kit.app.get_app().get_extension_manager()
for ext in _REQUIRED:
    if not mgr.is_extension_enabled(ext):
        mgr.set_extension_enabled_immediate(ext, True)
        print(f"[setup] Enabled extension: {ext}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. BUILD ASYMMETRIC ENV
# ─────────────────────────────────────────────────────────────────────────────
WALL_T = 0.2
WALL_H = 0.5
WALL_COLOR  = Gf.Vec3f(0.80, 0.80, 0.80)
FLOOR_COLOR = Gf.Vec3f(0.35, 0.35, 0.35)

X_LEFT, X_MID, X_RIGHT = -4.0, 0.0, 4.0
Y_BOT, Y_MID, Y_TOP    = -3.0, 1.0, 3.0

UsdGeom.Xform.Define(stage, ENV_PATH)

# Physics scene
_PHYS_PATH = "/World/PhysicsScene"
if not stage.GetPrimAtPath(_PHYS_PATH):
    scene = UsdPhysics.Scene.Define(stage, _PHYS_PATH)
    scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr().Set(9.81)


def _cube(name, cx, cy, cz, sx, sy, sz, color):
    path = f"{ENV_PATH}/{name}"
    xform = UsdGeom.Xform.Define(stage, path)
    cube = UsdGeom.Cube.Define(stage, path + "/mesh")
    cube.GetSizeAttr().Set(1.0)
    xf = UsdGeom.Xformable(xform)
    xf.AddTranslateOp().Set(Gf.Vec3f(cx, cy, cz))
    xf.AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))
    cube.GetDisplayColorAttr().Set([color])
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def _cylinder(name, cx, cy, cz, radius, height, color):
    path = f"{ENV_PATH}/{name}"
    xform = UsdGeom.Xform.Define(stage, path)
    cyl = UsdGeom.Cylinder.Define(stage, path + "/mesh")
    cyl.GetRadiusAttr().Set(radius)
    cyl.GetHeightAttr().Set(height)
    cyl.GetAxisAttr().Set("Z")
    xf = UsdGeom.Xformable(xform)
    xf.AddTranslateOp().Set(Gf.Vec3f(cx, cy, cz))
    cyl.GetDisplayColorAttr().Set([color])
    UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())


def wall_x(name, y, x0, x1):
    _cube(name, (x0 + x1) / 2, y, WALL_H / 2,
          x1 - x0, WALL_T, WALL_H, WALL_COLOR)


def wall_y(name, x, y0, y1):
    _cube(name, x, (y0 + y1) / 2, WALL_H / 2,
          WALL_T, y1 - y0, WALL_H, WALL_COLOR)


# Floors
_cube("floor_main",
      (X_LEFT + X_RIGHT) / 2, (Y_BOT + Y_MID) / 2, -WALL_T / 2,
      X_RIGHT - X_LEFT, Y_MID - Y_BOT, WALL_T, FLOOR_COLOR)
_cube("floor_wing",
      (X_LEFT + X_MID) / 2, (Y_MID + Y_TOP) / 2, -WALL_T / 2,
      X_MID - X_LEFT, Y_TOP - Y_MID, WALL_T, FLOOR_COLOR)

# Walls
wall_x("wall_south",  Y_BOT,   X_LEFT,  X_RIGHT)
wall_y("wall_east",   X_RIGHT, Y_BOT,   Y_MID)
wall_x("wall_step_h", Y_MID,   X_MID,   X_RIGHT)
wall_y("wall_step_v", X_MID,   Y_MID,   Y_TOP)
wall_x("wall_north",  Y_TOP,   X_LEFT,  X_MID)
wall_y("wall_west",   X_LEFT,  Y_BOT,   Y_TOP)

# Landmark
_cylinder("landmark", 2.0, -1.0, WALL_H / 2, 0.2, WALL_H,
          Gf.Vec3f(0.20, 0.45, 0.80))

print("[setup] Asymmetric env built.")

# ─────────────────────────────────────────────────────────────────────────────
# 4. SPAWN TURTLEBOT3 BURGER
# ─────────────────────────────────────────────────────────────────────────────
from omni.isaac.core.utils.stage import add_reference_to_stage  # type: ignore
from omni.isaac.core.utils.nucleus import get_assets_root_path   # type: ignore

assets_root = get_assets_root_path()
if assets_root is None:
    raise RuntimeError(
        "[setup] Could not resolve Isaac assets root. "
        "Open Isaac Sim → Window → Browsers → Isaac Assets and check the Nucleus mount."
    )

# Standard Isaac Sim 4.x asset path
TURTLEBOT_USD = assets_root + "/Isaac/Robots/Turtlebot/turtlebot3_burger.usd"
print(f"[setup] Loading TurtleBot3 from: {TURTLEBOT_USD}")

add_reference_to_stage(usd_path=TURTLEBOT_USD, prim_path=ROBOT_PATH)

# Place at (0, 0, 0). Reuse existing translate op if the referenced USD
# already has one — Clear+Add can corrupt the xformOpOrder on references.
robot_prim = stage.GetPrimAtPath(ROBOT_PATH)
robot_xform = UsdGeom.Xformable(robot_prim)
translate_op = None
for op in robot_xform.GetOrderedXformOps():
    if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
        translate_op = op
        break
if translate_op is None:
    translate_op = robot_xform.AddTranslateOp()
translate_op.Set(Gf.Vec3d(0.0, 0.0, 0.0))

print(f"[setup] TurtleBot3 spawned at (0, 0, 0) → {ROBOT_PATH}")

# ─────────────────────────────────────────────────────────────────────────────
# 5. REBUILD OMNIGRAPH (/scan, /odom, /cmd_vel)
# ─────────────────────────────────────────────────────────────────────────────
WHEEL_RADIUS   = 0.033
WHEEL_DISTANCE = 0.160
LEFT_JOINT     = "wheel_left_joint"
RIGHT_JOINT    = "wheel_right_joint"

from pxr import Usd

# Try common locations first
CANDIDATE_LIDAR_PATHS = [
    f"{ROBOT_PATH}/base_scan/lidar",
    f"{ROBOT_PATH}/base_scan/Lidar",
    f"{ROBOT_PATH}/base_link/base_scan/lidar",
    f"{ROBOT_PATH}/base_link/base_scan/Lidar",
]
lidar_path = next((p for p in CANDIDATE_LIDAR_PATHS if stage.GetPrimAtPath(p)), None)

# Fall back: scan the whole bot subtree for any prim that looks like a LiDAR
if lidar_path is None:
    bot_root = stage.GetPrimAtPath(ROBOT_PATH)
    if bot_root:
        for prim in Usd.PrimRange(bot_root):
            tname = prim.GetTypeName()
            pname = prim.GetName().lower()
            if tname in ("Lidar",) or "lidar" in pname:
                lidar_path = str(prim.GetPath())
                print(f"[setup] Discovered LiDAR by tree walk: {lidar_path}")
                break

# Still nothing → create one at the standard TurtleBot3 burger location.
# Isaac 4.2's stock burger USD has /base_scan as an Xform but no Lidar prim.
if lidar_path is None:
    import omni.kit.commands  # type: ignore

    # Make sure parent /base_scan exists (it does in stock 4.2 burger, but
    # be defensive in case the asset layout differs).
    base_scan_path = f"{ROBOT_PATH}/base_scan"
    if not stage.GetPrimAtPath(base_scan_path):
        UsdGeom.Xform.Define(stage, base_scan_path)
        print(f"[setup] Created {base_scan_path} (was missing)")

    # TurtleBot3 burger spec: LDS-01 — 360° 2D, 0.12–3.5 m, ~5 Hz.
    omni.kit.commands.execute(
        "RangeSensorCreateLidar",
        path="/Lidar",
        parent=base_scan_path,
        min_range=0.12,
        max_range=3.5,
        draw_points=False,
        draw_lines=False,
        horizontal_fov=360.0,
        vertical_fov=30.0,
        horizontal_resolution=1.0,    # 360 beams
        vertical_resolution=4.0,
        rotation_rate=5.0,            # Hz — matches TB3 LDS-01
        high_lod=False,
        yaw_offset=180.0,             # flip 180° so beam 0 points along +X (bot forward)
        enable_semantics=False,
    )
    lidar_path = f"{base_scan_path}/Lidar"
    print(f"[setup] Created LiDAR sensor at: {lidar_path}")

if not stage.GetPrimAtPath(lidar_path):
    # Final guard — if RangeSensorCreateLidar silently failed, dump the tree
    print("[setup] Dumping bot prim tree for debugging:")
    for prim in Usd.PrimRange(stage.GetPrimAtPath(ROBOT_PATH)):
        print(f"    {prim.GetPath()}   ({prim.GetTypeName()})")
    raise RuntimeError("[setup] LiDAR prim could not be created or found.")

print(f"[setup] LiDAR prim: {lidar_path}")

keys = og.Controller.Keys
og.Controller.edit(
    {"graph_path": GRAPH_PATH, "evaluator_name": "execution"},
    {
        keys.CREATE_NODES: [
            ("Context",        "omni.isaac.ros2_bridge.ROS2Context"),
            ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
            ("ReadSimTime",    "omni.isaac.core_nodes.IsaacReadSimulationTime"),
            ("ReadLidar",      "omni.isaac.range_sensor.IsaacReadLidarBeams"),
            ("PublishScan",    "omni.isaac.ros2_bridge.ROS2PublishLaserScan"),
            ("ReadOdom",       "omni.isaac.core_nodes.IsaacComputeOdometry"),
            ("PublishOdom",    "omni.isaac.ros2_bridge.ROS2PublishOdometry"),
            ("SubscribeTwist", "omni.isaac.ros2_bridge.ROS2SubscribeTwist"),
            ("BreakLinear",    "omni.graph.nodes.BreakVector3"),
            ("BreakAngular",   "omni.graph.nodes.BreakVector3"),
            ("DiffController", "omni.isaac.wheeled_robots.DifferentialController"),
            ("ArtController",  "omni.isaac.core_nodes.IsaacArticulationController"),
            ("JointNames",     "omni.graph.nodes.ConstructArray"),
        ],
        keys.CONNECT: [
            # /scan
            ("OnPlaybackTick.outputs:tick",            "ReadLidar.inputs:execIn"),
            ("ReadLidar.outputs:execOut",              "PublishScan.inputs:execIn"),
            ("ReadLidar.outputs:linearDepthData",      "PublishScan.inputs:linearDepthData"),
            ("ReadLidar.outputs:intensitiesData",      "PublishScan.inputs:intensitiesData"),
            ("ReadLidar.outputs:numCols",              "PublishScan.inputs:numCols"),
            ("ReadLidar.outputs:numRows",              "PublishScan.inputs:numRows"),
            ("ReadLidar.outputs:azimuthRange",         "PublishScan.inputs:azimuthRange"),
            ("ReadLidar.outputs:depthRange",           "PublishScan.inputs:depthRange"),
            ("ReadLidar.outputs:horizontalFov",        "PublishScan.inputs:horizontalFov"),
            ("ReadLidar.outputs:horizontalResolution", "PublishScan.inputs:horizontalResolution"),
            ("ReadLidar.outputs:rotationRate",         "PublishScan.inputs:rotationRate"),
            ("ReadSimTime.outputs:simulationTime",     "PublishScan.inputs:timeStamp"),
            ("Context.outputs:context",                "PublishScan.inputs:context"),
            # /odom
            ("OnPlaybackTick.outputs:tick",            "ReadOdom.inputs:execIn"),
            ("ReadOdom.outputs:execOut",               "PublishOdom.inputs:execIn"),
            ("ReadOdom.outputs:angularVelocity",       "PublishOdom.inputs:angularVelocity"),
            ("ReadOdom.outputs:linearVelocity",        "PublishOdom.inputs:linearVelocity"),
            ("ReadOdom.outputs:orientation",           "PublishOdom.inputs:orientation"),
            ("ReadOdom.outputs:position",              "PublishOdom.inputs:position"),
            ("ReadSimTime.outputs:simulationTime",     "PublishOdom.inputs:timeStamp"),
            ("Context.outputs:context",                "PublishOdom.inputs:context"),
            # /cmd_vel → diff drive
            ("OnPlaybackTick.outputs:tick",            "SubscribeTwist.inputs:execIn"),
            ("SubscribeTwist.outputs:linearVelocity",  "BreakLinear.inputs:tuple"),
            ("SubscribeTwist.outputs:angularVelocity", "BreakAngular.inputs:tuple"),
            ("BreakLinear.outputs:x",                  "DiffController.inputs:linearVelocity"),
            ("BreakAngular.outputs:z",                 "DiffController.inputs:angularVelocity"),
            ("OnPlaybackTick.outputs:tick",            "DiffController.inputs:execIn"),
            ("OnPlaybackTick.outputs:tick",            "ArtController.inputs:execIn"),
            ("DiffController.outputs:velocityCommand", "ArtController.inputs:velocityCommand"),
            ("JointNames.outputs:array",               "ArtController.inputs:jointNames"),
        ],
        keys.SET_VALUES: [
            ("ReadLidar.inputs:lidarPrim",          lidar_path),
            ("PublishScan.inputs:topicName",        "scan"),
            ("PublishScan.inputs:frameId",          "base_scan"),
            ("ReadOdom.inputs:chassisPrim",         ROBOT_PATH + "/base_footprint"),
            ("PublishOdom.inputs:topicName",        "odom"),
            ("PublishOdom.inputs:odomFrameId",      "odom"),
            ("PublishOdom.inputs:chassisFrameId",   "base_footprint"),
            ("SubscribeTwist.inputs:topicName",     "cmd_vel"),
            ("DiffController.inputs:wheelRadius",   WHEEL_RADIUS),
            ("DiffController.inputs:wheelDistance", WHEEL_DISTANCE),
            ("ArtController.inputs:robotPath",      ROBOT_PATH),
            ("JointNames.inputs:arrayType",         "token[]"),
            ("JointNames.inputs:arraySize",         2),
            ("JointNames.inputs:input0",            RIGHT_JOINT),
            ("JointNames.inputs:input1",            LEFT_JOINT),
            ("ReadSimTime.inputs:resetOnStop",      True),
        ],
        keys.CREATE_ATTRIBUTES: [
            ("JointNames.inputs:input1", "token"),
        ],
    },
)
print("[setup] OmniGraph rebuilt.")

# ─────────────────────────────────────────────────────────────────────────────
# 6. DO NOT AUTO-PLAY
# ─────────────────────────────────────────────────────────────────────────────
# Auto-playing here races against stage resolution of the just-added bot
# articulation → physics solver gets an inconsistent scene → crash.
# Press the Play button manually once you can see the bot sitting on the
# floor in the viewport.
print("[setup] Scene ready. Press Play in the toolbar (do NOT auto-play).")

print("=" * 64)
print("  Asymmetric demo scene ready.")
print("  1. Verify bot is visible at origin in the viewport.")
print("  2. Press Play (spacebar or toolbar).")
print("  3. In host shell:")
print("       docker exec -it devcontainer-isaac_sim_dev-1 bash -lc \\")
print("         'source install/setup.bash && \\")
print("          ros2 launch localizer localize_adaptive_asym.launch.py'")
print("=" * 64)
