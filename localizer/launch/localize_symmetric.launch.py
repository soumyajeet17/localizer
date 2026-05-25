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

        # ── 2. Particle filter ────────────────────────────────────────────────
        Node(
            package="localizer",
            executable="particle_filter_node",
            name="particle_filter",
            output="screen",
            parameters=[{
                "num_particles":      8000,   # 4× area → 4× particles for same density
                "map_x_min":         -6.8,
                "map_x_max":          6.8,
                "map_y_min":         -6.8,
                "map_y_max":          6.8,
                "likelihood_sigma":   0.5,    # keep capture radius
                "scan_subsample":     5,      # more beams help disambiguation
                "max_occ_dist":       2.0,
                "motion_noise_xy":    0.02,
                "motion_noise_theta": 0.01,
                "roughening_noise":   0.01,
                "recovery_fraction":  0.08,   # slightly higher to maintain 4 clusters
                "max_particles_pub":  1000,   # show more particles in RViz
            }],
        ),

    ])
