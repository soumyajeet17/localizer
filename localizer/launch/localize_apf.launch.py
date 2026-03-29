from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os

_PKG_SHARE = get_package_share_directory("localizer")
MAP_PY   = os.path.join(_PKG_SHARE, "publish_map.py")
MAP_YAML = os.path.join(_PKG_SHARE, "map", "map.yaml")


def generate_launch_description():
    return LaunchDescription([

        # ── 1. Map publisher (symmetric 4-room map) ───────────────────────────
        Node(
            executable="python3",
            arguments=[MAP_PY, MAP_YAML],
            name="map_publisher",
            output="screen",
        ),

        # ── 2. APF localizer ──────────────────────────────────────────────────
        Node(
            package="localizer",
            executable="particle_filter_apf_node",
            name="particle_filter_apf",
            output="screen",
            parameters=[{
                "num_particles":      3000,   # APF needs fewer — scan-informed sampling
                "map_x_min":         -6.8,
                "map_x_max":          6.8,
                "map_y_min":         -6.8,
                "map_y_max":          6.8,
                "likelihood_sigma":   0.3,    # tighter than standard PF — APF handles it
                "scan_subsample":     5,
                "max_occ_dist":       2.0,
                "motion_noise_xy":    0.02,
                "motion_noise_theta": 0.01,
                "roughening_noise":   0.01,
                "recovery_fraction":  0.05,
                "max_particles_pub":  1000,
            }],
        ),

    ])
