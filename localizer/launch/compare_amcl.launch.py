"""compare_amcl.launch.py — run custom PF + Nav2 AMCL against the same
/scan, /odom, /map. Overlay both pose estimates in RViz for comparison.

Key design choices:
  • Map publisher is shared (publish_map.py, TRANSIENT_LOCAL).
  • Custom PF broadcasts map→odom TF (as before).
  • AMCL has tf_broadcast=false to avoid fighting for that TF link.
  • AMCL is activated automatically via nav2_lifecycle_manager.

Outputs to compare:
  Custom PF → /pf/pose          (PoseWithCovarianceStamped)
              /pf/particles     (PoseArray)
  AMCL      → /amcl_pose        (PoseWithCovarianceStamped)
              /particle_cloud   (nav2_msgs/ParticleCloud)

Pick the map by passing map:=symmetric|asymmetric (default symmetric).
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os

_PKG_SHARE = get_package_share_directory("localizer")
MAP_PY = os.path.join(_PKG_SHARE, "publish_map.py")


def generate_launch_description():
    map_arg = DeclareLaunchArgument(
        "map",
        default_value="symmetric",
        description="Which map to use: 'symmetric' or 'asymmetric'.",
    )
    map_yaml = PythonExpression([
        "'", _PKG_SHARE, "/map/map.yaml' if '",
        LaunchConfiguration("map"),
        "' == 'symmetric' else '",
        _PKG_SHARE, "/map_asymmetric/map.yaml'",
    ])

    amcl_params = {
        # motion model (differential drive)
        "robot_model_type": "nav2_amcl::DifferentialMotionModel",
        "alpha1": 0.2, "alpha2": 0.2, "alpha3": 0.2, "alpha4": 0.2, "alpha5": 0.2,

        # sensor model
        "laser_model_type": "likelihood_field",
        "laser_likelihood_max_dist": 2.0,
        "laser_max_range": 100.0,
        "laser_min_range": -1.0,
        "max_beams": 60,
        "sigma_hit": 0.2,
        "z_hit": 0.5, "z_max": 0.05, "z_rand": 0.5, "z_short": 0.05,
        "lambda_short": 0.1,

        # particle filter
        "min_particles": 500,
        "max_particles": 3000,
        "pf_err": 0.05, "pf_z": 0.99,
        "resample_interval": 1,
        "update_min_a": 0.2, "update_min_d": 0.25,
        "recovery_alpha_slow": 0.0, "recovery_alpha_fast": 0.0,

        # frames — match what the sim / PF use
        "base_frame_id":   "base_footprint",
        "odom_frame_id":   "odom",
        "global_frame_id": "map",
        "scan_topic":      "scan",
        "map_topic":       "map",

        # TF: do NOT broadcast — custom PF owns map→odom
        "tf_broadcast":    False,
        "transform_tolerance": 1.0,

        # initial pose: TurtleBot3 spawn at corridor junction (0, 0, yaw=0)
        "set_initial_pose":         True,
        "always_reset_initial_pose": False,
        "first_map_only":           False,
        "initial_pose.x":   0.0,
        "initial_pose.y":   0.0,
        "initial_pose.z":   0.0,
        "initial_pose.yaw": 0.0,
    }

    return LaunchDescription([
        map_arg,

        # ── 1. Shared /map publisher ─────────────────────────────────────────
        Node(
            executable="python3",
            arguments=[MAP_PY, map_yaml],
            name="map_publisher",
            output="screen",
        ),

        # ── 2. Custom particle filter (owns map→odom TF) ─────────────────────
        Node(
            package="localizer",
            executable="particle_filter_node",
            name="particle_filter",
            output="screen",
            parameters=[{
                "num_particles":      8000,
                "map_x_min":         -6.8,
                "map_x_max":          6.8,
                "map_y_min":         -6.8,
                "map_y_max":          6.8,
                "likelihood_sigma":   0.5,
                "scan_subsample":     5,
                "max_occ_dist":       2.0,
                "motion_noise_xy":    0.02,
                "motion_noise_theta": 0.01,
                "roughening_noise":   0.01,
                "recovery_fraction":  0.08,
                "max_particles_pub":  1000,
            }],
        ),

        # ── 3. Nav2 AMCL (TF disabled) ───────────────────────────────────────
        Node(
            package="nav2_amcl",
            executable="amcl",
            name="amcl",
            output="screen",
            parameters=[amcl_params],
        ),

        # ── 4. Lifecycle manager to configure+activate AMCL ──────────────────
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
    ])
