"""gt_publisher.py — publish /gt_pose from the Isaac Sim USD stage.

HOW TO RUN
  Isaac Sim → Window → Script Editor → paste this file → Shift+Enter.
  This is the same workflow as fix_lidar_og.py — the script runs inside
  Isaac Sim's Python interpreter, NOT as a `ros2 run` node.

WHAT IT DOES
  Each simulation tick, reads the world-frame transform of the robot's
  base_footprint prim from the USD stage and publishes
  geometry_msgs/PoseStamped on /gt_pose in the 'map' frame. Designed to
  run alongside the existing OmniGraph (fix_lidar_og.py) without touching
  any scene setup — only reads existing USD state.

WHY THIS LIVES IN ISAAC SIM
  The omni.usd / pxr.UsdGeom modules are only importable inside Isaac Sim's
  process. A standalone `ros2 run` node would ImportError. rclpy is bundled
  with Isaac Sim's Python and is already used by omni.isaac.ros2_bridge.

RE-RUN SAFE
  Pasting + Shift+Enter again tears down the previous tick subscription
  and node before rebuilding — iterate freely without restarting Isaac.
"""
import omni.usd                        # type: ignore
import omni.kit.app                    # type: ignore
from pxr import UsdGeom                # type: ignore

import rclpy
from geometry_msgs.msg import PoseStamped


# Matches fix_lidar_og.py's ROBOT_PATH; base_footprint is what
# IsaacComputeOdometry.inputs:chassisPrim is wired to.
ROBOT_PRIM = "/World/turtlebot3_burger/base_footprint"
TOPIC      = "/gt_pose"
FRAME_ID   = "map"


# ── Idempotent teardown ──────────────────────────────────────────────────────
_state = globals().setdefault("_gt_state", {"sub": None, "node": None})
if _state["sub"] is not None:
    try:
        _state["sub"].unsubscribe()
    except Exception:
        pass
    _state["sub"] = None
if _state["node"] is not None:
    try:
        _state["node"].destroy_node()
    except Exception:
        pass
    _state["node"] = None


# ── rclpy bring-up: do not init if already done by the bridge ────────────────
if not rclpy.ok():
    rclpy.init()

node = rclpy.create_node("gt_publisher")
pub  = node.create_publisher(PoseStamped, TOPIC, 10)
stage = omni.usd.get_context().get_stage()


def _on_tick(_event):
    prim = stage.GetPrimAtPath(ROBOT_PRIM)
    if not prim or not prim.IsValid():
        return
    xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0)
    t  = xf.ExtractTranslation()
    q  = xf.ExtractRotationQuat()      # Gf.Quatd: real + imaginary(i,j,k)
    img = q.GetImaginary()

    msg = PoseStamped()
    msg.header.stamp    = node.get_clock().now().to_msg()
    msg.header.frame_id = FRAME_ID
    msg.pose.position.x = float(t[0])
    msg.pose.position.y = float(t[1])
    msg.pose.position.z = float(t[2])
    msg.pose.orientation.w = float(q.GetReal())
    msg.pose.orientation.x = float(img[0])
    msg.pose.orientation.y = float(img[1])
    msg.pose.orientation.z = float(img[2])
    pub.publish(msg)
    rclpy.spin_once(node, timeout_sec=0.0)


sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
    _on_tick, name="gt_publisher_tick")
_state["sub"]  = sub
_state["node"] = node
print(f"[gt_publisher] publishing {TOPIC} from {ROBOT_PRIM}")
print("[gt_publisher] re-paste this script to rebuild after teardown is harmless.")
