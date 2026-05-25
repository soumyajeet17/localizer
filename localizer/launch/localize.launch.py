from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os

# publish_map.py lives in the source tree alongside generate_map.py.
# Use the installed copy under share/localizer/ (added via CMakeLists install).
_PKG_SHARE = get_package_share_directory("localizer")
MAP_PY   = os.path.join(_PKG_SHARE, "publish_map.py")
MAP_YAML = os.path.join(_PKG_SHARE, "map_asymmetric", "map.yaml")


def generate_launch_description():
    return LaunchDescription([

        # ── 1. Map publisher (asymmetric L-shaped env) ───────────────────────
        Node(
            executable="python3",
            arguments=[MAP_PY, MAP_YAML],
            name="map_publisher",
            output="screen",
        ),

        # ── 2. Particle filter ────────────────────────────────────────────────
        Node(
            package="localizer",
            executable="particle_filter_node",
            name="particle_filter",
            output="screen",
            parameters=[{
                "num_particles":      3000,
                "map_x_min":         -4.5,
                "map_x_max":          4.5,
                "map_y_min":         -3.5,
                "map_y_max":          3.5,
                "likelihood_sigma":   0.5,
                "scan_subsample":     5,
                "max_occ_dist":       2.0,
                "motion_noise_xy":    0.02,
                "motion_noise_theta": 0.01,
                "roughening_noise":   0.01,
                "recovery_fraction":  0.05,
                "max_particles_pub":  500,
            }],
        ),

    ])
