"""fix_lidar_og.py
────────────────────────────────────────────────────────────────────────────
Rebuilds the COMPLETE OmniGraph pipeline for TurtleBot3 in Isaac Sim 4.x:
  • /scan  (LaserScan, legacy range sensor)
  • /odom  (Odometry)
  • /cmd_vel subscriber → differential drive → wheel joints

Run ONCE before pressing Play. Re-running wipes and rebuilds cleanly.

TELEOP (in a ROS2 terminal after pressing Play):
  ros2 run teleop_twist_keyboard teleop_twist_keyboard
"""

import omni.graph.core as og   # type: ignore
import omni.usd                # type: ignore
import omni.kit.app            # type: ignore

# ── 0. Extensions ─────────────────────────────────────────────────────────────
_REQUIRED = [
    "omni.isaac.range_sensor",
    "omni.isaac.core_nodes",
    "omni.isaac.ros2_bridge",
    "omni.isaac.wheeled_robots",
]
mgr = omni.kit.app.get_app().get_extension_manager()
for ext in _REQUIRED:
    if not mgr.is_extension_enabled(ext):
        print(f"[fix_lidar_og] Enabling: {ext}")
        mgr.set_extension_enabled_immediate(ext, True)
    else:
        print(f"[fix_lidar_og] OK: {ext}")

stage = omni.usd.get_context().get_stage()

# ── 1. TurtleBot3 parameters ──────────────────────────────────────────────────
WHEEL_RADIUS   = 0.033   # metres
WHEEL_DISTANCE = 0.160   # metres
ROBOT_PATH     = "/World/turtlebot3_burger"
LEFT_JOINT     = "wheel_left_joint"
RIGHT_JOINT    = "wheel_right_joint"

# ── 2. Find the LiDAR prim ────────────────────────────────────────────────────
CANDIDATE_LIDAR_PATHS = [
    "/World/turtlebot3_burger/base_scan/lidar",
    "/World/turtlebot3_burger/base_scan/Lidar",
    "/World/turtlebot3_burger/base_link/base_scan/lidar",
    "/World/turtlebot3_burger/base_link/base_scan/Lidar",
]
lidar_path = None
for p in CANDIDATE_LIDAR_PATHS:
    if stage.GetPrimAtPath(p):
        lidar_path = p
        break

if lidar_path is None:
    raise RuntimeError("[fix_lidar_og] LiDAR prim not found — check Stage tree.")

print(f"[fix_lidar_og] LiDAR prim: {lidar_path}")

# ── 3. Wipe old graph (clean rebuild avoids 'already exists' errors) ──────────
GRAPH_PATH = "/World/ActionGraph"
if stage.GetPrimAtPath(GRAPH_PATH):
    stage.RemovePrim(GRAPH_PATH)
    print(f"[fix_lidar_og] Removed stale graph at {GRAPH_PATH}")

# ── 4. Build full graph ────────────────────────────────────────────────────────
keys = og.Controller.Keys

og.Controller.edit(
    {"graph_path": GRAPH_PATH, "evaluator_name": "execution"},
    {
        keys.CREATE_NODES: [
            # ── shared ───────────────────────────────────────────────────────
            ("Context",        "omni.isaac.ros2_bridge.ROS2Context"),
            ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
            ("ReadSimTime",    "omni.isaac.core_nodes.IsaacReadSimulationTime"),

            # ── /scan pipeline (legacy range sensor) ─────────────────────────
            ("ReadLidar",      "omni.isaac.range_sensor.IsaacReadLidarBeams"),
            ("PublishScan",    "omni.isaac.ros2_bridge.ROS2PublishLaserScan"),

            # ── /odom pipeline ────────────────────────────────────────────────
            ("ReadOdom",       "omni.isaac.core_nodes.IsaacComputeOdometry"),
            ("PublishOdom",    "omni.isaac.ros2_bridge.ROS2PublishOdometry"),

            # ── /cmd_vel → drive pipeline ─────────────────────────────────────
            ("SubscribeTwist", "omni.isaac.ros2_bridge.ROS2SubscribeTwist"),
            ("BreakLinear",    "omni.graph.nodes.BreakVector3"),
            ("BreakAngular",   "omni.graph.nodes.BreakVector3"),
            ("DiffController", "omni.isaac.wheeled_robots.DifferentialController"),
            ("ArtController",  "omni.isaac.core_nodes.IsaacArticulationController"),
            ("JointNames",     "omni.graph.nodes.ConstructArray"),
        ],

        keys.CONNECT: [
            # /scan
            ("OnPlaybackTick.outputs:tick",         "ReadLidar.inputs:execIn"),
            ("ReadLidar.outputs:execOut",           "PublishScan.inputs:execIn"),
            ("ReadLidar.outputs:linearDepthData",   "PublishScan.inputs:linearDepthData"),
            ("ReadLidar.outputs:intensitiesData",   "PublishScan.inputs:intensitiesData"),
            ("ReadLidar.outputs:numCols",           "PublishScan.inputs:numCols"),
            ("ReadLidar.outputs:numRows",           "PublishScan.inputs:numRows"),
            ("ReadLidar.outputs:azimuthRange",      "PublishScan.inputs:azimuthRange"),
            ("ReadLidar.outputs:depthRange",        "PublishScan.inputs:depthRange"),
            ("ReadLidar.outputs:horizontalFov",     "PublishScan.inputs:horizontalFov"),
            ("ReadLidar.outputs:horizontalResolution", "PublishScan.inputs:horizontalResolution"),
            ("ReadLidar.outputs:rotationRate",      "PublishScan.inputs:rotationRate"),
            ("ReadSimTime.outputs:simulationTime",  "PublishScan.inputs:timeStamp"),
            ("Context.outputs:context",             "PublishScan.inputs:context"),

            # /odom
            ("OnPlaybackTick.outputs:tick",         "ReadOdom.inputs:execIn"),
            ("ReadOdom.outputs:execOut",            "PublishOdom.inputs:execIn"),
            ("ReadOdom.outputs:angularVelocity",    "PublishOdom.inputs:angularVelocity"),
            ("ReadOdom.outputs:linearVelocity",     "PublishOdom.inputs:linearVelocity"),
            ("ReadOdom.outputs:orientation",        "PublishOdom.inputs:orientation"),
            ("ReadOdom.outputs:position",           "PublishOdom.inputs:position"),
            ("ReadSimTime.outputs:simulationTime",  "PublishOdom.inputs:timeStamp"),
            ("Context.outputs:context",             "PublishOdom.inputs:context"),

            # /cmd_vel → drive
            ("OnPlaybackTick.outputs:tick",         "SubscribeTwist.inputs:execIn"),
            ("SubscribeTwist.outputs:linearVelocity",  "BreakLinear.inputs:tuple"),
            ("SubscribeTwist.outputs:angularVelocity", "BreakAngular.inputs:tuple"),
            ("BreakLinear.outputs:x",               "DiffController.inputs:linearVelocity"),
            ("BreakAngular.outputs:z",              "DiffController.inputs:angularVelocity"),
            ("OnPlaybackTick.outputs:tick",         "DiffController.inputs:execIn"),
            ("OnPlaybackTick.outputs:tick",         "ArtController.inputs:execIn"),
            ("DiffController.outputs:velocityCommand", "ArtController.inputs:velocityCommand"),
            ("JointNames.outputs:array",            "ArtController.inputs:jointNames"),
        ],

        keys.SET_VALUES: [
            # /scan
            ("ReadLidar.inputs:lidarPrim",          lidar_path),
            ("PublishScan.inputs:topicName",        "scan"),
            ("PublishScan.inputs:frameId",          "base_scan"),

            # /odom
            ("ReadOdom.inputs:chassisPrim",         ROBOT_PATH + "/base_footprint"),
            ("PublishOdom.inputs:topicName",        "odom"),
            ("PublishOdom.inputs:odomFrameId",      "odom"),
            ("PublishOdom.inputs:chassisFrameId",   "base_footprint"),

            # /cmd_vel → drive
            ("SubscribeTwist.inputs:topicName",     "cmd_vel"),
            ("DiffController.inputs:wheelRadius",   WHEEL_RADIUS),
            ("DiffController.inputs:wheelDistance", WHEEL_DISTANCE),
            ("ArtController.inputs:robotPath",      ROBOT_PATH),
            ("JointNames.inputs:arrayType",         "token[]"),
            ("JointNames.inputs:arraySize",         2),
            ("JointNames.inputs:input0",            RIGHT_JOINT),
            ("JointNames.inputs:input1",            LEFT_JOINT),

            # misc
            ("ReadSimTime.inputs:resetOnStop",      True),
        ],

        keys.CREATE_ATTRIBUTES: [
            ("JointNames.inputs:input1", "token"),
        ],
    },
)

print("[fix_lidar_og] ActionGraph rebuilt.")
print("  Press Play, then:")
print("    /scan and /odom will publish immediately")
print("    ros2 run teleop_twist_keyboard teleop_twist_keyboard")
print("")
print("  If robot does not move, find actual joint names via:")
print("    stage = omni.usd.get_context().get_stage()")
print("    for p in Usd.PrimRange(stage.GetPrimAtPath('/World/turtlebot3_burger')):")
print("      if p.GetTypeName() == 'PhysicsRevoluteJoint': print(p.GetPath())")
