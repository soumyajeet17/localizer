"""add_cmdvel.py
────────────────────────────────────────────────────────────────────────────
Appends a /cmd_vel → DifferentialController → ArticulationController
pipeline to the existing /World/ActionGraph (built by fix_lidar_og.py).

Pipeline:
  Tick → SubscribeTwist (/cmd_vel)
       → BreakVector3 (linear x)  → DifferentialController.linearVelocity
       → BreakVector3 (angular z) → DifferentialController.angularVelocity
       → DifferentialController.outputs:velocityCommand
       → ArticulationController.inputs:velocityCommand

TurtleBot3 burger wheel params:
  wheel_radius   = 0.033 m
  wheel_distance = 0.160 m  (track width)
  joints         = wheel_left_joint, wheel_right_joint

HOW TO RUN:
  Run AFTER fix_lidar_og.py, BEFORE pressing Play.
  Isaac Sim → Window → Script Editor → paste & Shift+Enter

TELEOP (in a ROS2 terminal after Play):
  ros2 run teleop_twist_keyboard teleop_twist_keyboard
  (use i/j/l/, keys — default linear 0.5 m/s, angular 1.0 rad/s)
"""

import omni.graph.core as og   # type: ignore
import omni.kit.app            # type: ignore

# ── 0. Ensure wheeled_robots extension is loaded ──────────────────────────────
_REQUIRED = [
    "omni.isaac.wheeled_robots",
]
mgr = omni.kit.app.get_app().get_extension_manager()
for ext in _REQUIRED:
    if not mgr.is_extension_enabled(ext):
        print(f"[add_cmdvel] Enabling: {ext}")
        mgr.set_extension_enabled_immediate(ext, True)
    else:
        print(f"[add_cmdvel] OK: {ext}")

# ── 1. TurtleBot3 burger wheel parameters ─────────────────────────────────────
WHEEL_RADIUS   = 0.033   # metres
WHEEL_DISTANCE = 0.160   # metres (left-wheel centre to right-wheel centre)
ROBOT_PATH     = "/World/turtlebot3_burger"

# Joint names in the USD articulation.
# Run the diagnostic below if unsure:
#   stage = omni.usd.get_context().get_stage()
#   root = stage.GetPrimAtPath(ROBOT_PATH)
#   for p in root.GetAllChildren(): print(p.GetPath(), p.GetTypeName())
LEFT_JOINT  = "wheel_left_joint"
RIGHT_JOINT = "wheel_right_joint"

GRAPH_PATH = "/World/ActionGraph"

# ── 2. Add cmd_vel nodes to existing graph ───────────────────────────────────
keys = og.Controller.Keys

graph_handle = og.get_graph_by_path(GRAPH_PATH)
if graph_handle is None:
    raise RuntimeError(
        f"[add_cmdvel] Graph {GRAPH_PATH} not found. "
        "Run fix_lidar_og.py first."
    )

og.Controller.edit(
    graph_handle,
    {
        keys.CREATE_NODES: [
            # Subscribe to /cmd_vel (Twist)
            ("SubscribeTwist",   "omni.isaac.ros2_bridge.ROS2SubscribeTwist"),
            # Extract linear.x and angular.z from vectors
            ("BreakLinear",      "omni.graph.nodes.BreakVector3"),
            ("BreakAngular",     "omni.graph.nodes.BreakVector3"),
            # Differential drive kinematics → wheel velocity commands
            ("DiffController",   "omni.isaac.wheeled_robots.DifferentialController"),
            # Send velocity commands to the robot joints
            ("ArtController",    "omni.isaac.core_nodes.IsaacArticulationController"),
            # Joint name array (right first, then left — matches DiffController convention)
            ("JointNames",       "omni.graph.nodes.ConstructArray"),
        ],

        keys.CONNECT: [
            # Tick → SubscribeTwist (existing node → new node: use full path for existing)
            (GRAPH_PATH + "/OnPlaybackTick.outputs:tick", "SubscribeTwist.inputs:execIn"),

            # Extract scalars from Twist vectors
            ("SubscribeTwist.outputs:linearVelocity",  "BreakLinear.inputs:tuple"),
            ("SubscribeTwist.outputs:angularVelocity", "BreakAngular.inputs:tuple"),

            # Scalars → DifferentialController
            ("BreakLinear.outputs:x",   "DiffController.inputs:linearVelocity"),
            ("BreakAngular.outputs:z",  "DiffController.inputs:angularVelocity"),

            # Tick → DiffController and ArtController
            (GRAPH_PATH + "/OnPlaybackTick.outputs:tick", "DiffController.inputs:execIn"),
            (GRAPH_PATH + "/OnPlaybackTick.outputs:tick", "ArtController.inputs:execIn"),

            # DiffController → ArtController
            ("DiffController.outputs:velocityCommand", "ArtController.inputs:velocityCommand"),

            # Joint name array → ArtController
            ("JointNames.outputs:array", "ArtController.inputs:jointNames"),
        ],

        keys.SET_VALUES: [
            # SubscribeTwist: default topic is cmd_vel — keep it
            ("SubscribeTwist.inputs:topicName",         "cmd_vel"),

            # DifferentialController wheel geometry
            ("DiffController.inputs:wheelRadius",       WHEEL_RADIUS),
            ("DiffController.inputs:wheelDistance",     WHEEL_DISTANCE),

            # ArticulationController: point at the robot
            ("ArtController.inputs:robotPath",          ROBOT_PATH),

            # JointNames: right wheel first (index 0), left wheel second (index 1)
            # This matches the DifferentialController output order [right, left]
            ("JointNames.inputs:arrayType",  "token[]"),
            ("JointNames.inputs:arraySize",  2),
            ("JointNames.inputs:input0",     RIGHT_JOINT),
            ("JointNames.inputs:input1",     LEFT_JOINT),
        ],

        keys.CREATE_ATTRIBUTES: [
            ("JointNames.inputs:input1", "token"),
        ],
    },
)

print("[add_cmdvel] cmd_vel pipeline added to ActionGraph.")
print(f"  Robot:         {ROBOT_PATH}")
print(f"  Wheel radius:  {WHEEL_RADIUS} m")
print(f"  Wheel spacing: {WHEEL_DISTANCE} m")
print(f"  Joints:        {RIGHT_JOINT}, {LEFT_JOINT}")
print("")
print("  Now press Play, then in a ROS2 terminal run:")
print("    ros2 run teleop_twist_keyboard teleop_twist_keyboard")
print("")
print("  If the robot does not move, check joint names:")
print("    In Isaac Sim Stage tree, expand /World/turtlebot3_burger")
print("    and find the actual joint prim names, then update")
print("    LEFT_JOINT / RIGHT_JOINT at the top of this script.")
