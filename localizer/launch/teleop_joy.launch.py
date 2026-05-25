from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os

_PKG_SHARE = get_package_share_directory("localizer")
JOY_TELEOP_PY = os.path.join(_PKG_SHARE, "joy_teleop.py")


def generate_launch_description():
    return LaunchDescription([

        # ── 1. Joystick driver — publishes /joy ──────────────────────────────
        Node(
            package="joy",
            executable="joy_node",
            name="joy_node",
            output="screen",
            parameters=[{
                "deadzone": 0.05,
                "autorepeat_rate": 20.0,
            }],
        ),

        # ── 2. Joy → cmd_vel mapper ──────────────────────────────────────────
        Node(
            executable="python3",
            arguments=[JOY_TELEOP_PY],
            name="joy_teleop",
            output="screen",
        ),

    ])
