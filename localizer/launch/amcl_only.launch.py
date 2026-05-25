"""amcl_only.launch.py — one-shot bring-up for Nav2 AMCL on the research env.

Includes: map publisher, static base_footprint→base_scan TF, AMCL,
          lifecycle manager, gamepad teleop (joy + joy_teleop), RViz.

Pick the map with  map:=symmetric|asymmetric   (default symmetric)
Toggle optional pieces with  use_teleop:=false  use_rviz:=false
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os

_PKG_SHARE = get_package_share_directory("localizer")
MAP_PY        = os.path.join(_PKG_SHARE, "publish_map.py")
JOY_TELEOP_PY = os.path.join(_PKG_SHARE, "joy_teleop.py")
RVIZ_CFG      = os.path.join(_PKG_SHARE, "rviz", "amcl.rviz")


def generate_launch_description():
    map_arg = DeclareLaunchArgument(
        "map",
        default_value="symmetric",
        description="Which map to use: 'symmetric' or 'asymmetric'.",
    )
    teleop_arg = DeclareLaunchArgument(
        "use_teleop", default_value="true",
        description="Launch joy_node + joy_teleop.",
    )
    rviz_arg = DeclareLaunchArgument(
        "use_rviz", default_value="true",
        description="Launch RViz with the AMCL config.",
    )

    map_yaml = PythonExpression([
        "'", _PKG_SHARE, "/map/map.yaml' if '",
        LaunchConfiguration("map"),
        "' == 'symmetric' else '",
        _PKG_SHARE, "/map_asymmetric/map.yaml'",
    ])

    amcl_params = {
        "robot_model_type": "nav2_amcl::DifferentialMotionModel",
        "alpha1": 0.2, "alpha2": 0.2, "alpha3": 0.2, "alpha4": 0.2, "alpha5": 0.2,

        "laser_model_type": "likelihood_field",
        "laser_likelihood_max_dist": 2.0,
        "laser_max_range": 100.0,
        "laser_min_range": -1.0,
        "max_beams": 60,
        "sigma_hit": 0.2,
        "z_hit": 0.5, "z_max": 0.05, "z_rand": 0.5, "z_short": 0.05,
        "lambda_short": 0.1,

        "min_particles": 500,
        "max_particles": 3000,
        "pf_err": 0.05, "pf_z": 0.99,
        "resample_interval": 1,
        "update_min_a": 0.2, "update_min_d": 0.25,
        "recovery_alpha_slow": 0.0, "recovery_alpha_fast": 0.0,

        "base_frame_id":   "base_footprint",
        "odom_frame_id":   "odom",
        "global_frame_id": "map",
        "scan_topic":      "scan",
        "map_topic":       "map",

        "tf_broadcast":        True,
        "transform_tolerance": 1.0,

        "set_initial_pose":         True,
        "always_reset_initial_pose": False,
        "first_map_only":           False,
        "initial_pose.x":   0.0,
        "initial_pose.y":   0.0,
        "initial_pose.z":   0.0,
        "initial_pose.yaw": 0.0,
    }

    return LaunchDescription([
        map_arg, teleop_arg, rviz_arg,

        # ── Map publisher ────────────────────────────────────────────────────
        Node(
            executable="python3",
            arguments=[MAP_PY, map_yaml],
            name="map_publisher",
            output="screen",
        ),

        # ── Static TF: base_footprint → base_scan (TurtleBot3 burger) ────────
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="base_to_scan_tf",
            arguments=[
                "--x", "-0.032", "--y", "0.0", "--z", "0.172",
                "--roll", "0.0", "--pitch", "0.0", "--yaw", "0.0",
                "--frame-id", "base_footprint",
                "--child-frame-id", "base_scan",
            ],
            output="screen",
        ),

        # ── AMCL ─────────────────────────────────────────────────────────────
        Node(
            package="nav2_amcl",
            executable="amcl",
            name="amcl",
            output="screen",
            parameters=[amcl_params],
        ),
        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="lifecycle_manager_localization",
            output="screen",
            parameters=[{
                "autostart":  True,
                "node_names": ["amcl"],
            }],
        ),

        # ── Gamepad teleop (toggle with use_teleop:=false) ──────────────────
        Node(
            package="joy",
            executable="joy_node",
            name="joy_node",
            output="screen",
            parameters=[{"deadzone": 0.05, "autorepeat_rate": 20.0}],
            condition=IfCondition(LaunchConfiguration("use_teleop")),
        ),
        Node(
            executable="python3",
            arguments=[JOY_TELEOP_PY],
            name="joy_teleop",
            output="screen",
            condition=IfCondition(LaunchConfiguration("use_teleop")),
        ),

        # ── RViz (toggle with use_rviz:=false) ──────────────────────────────
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            output="screen",
            arguments=["-d", RVIZ_CFG],
            condition=IfCondition(LaunchConfiguration("use_rviz")),
        ),
    ])
