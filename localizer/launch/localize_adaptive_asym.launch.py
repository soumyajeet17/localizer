"""localize_adaptive_asym.launch.py — L-shaped asymmetric env + Adaptive Map.

Smaller, easier env than the symmetric 4-room map:
  - 8 m × 6 m L-shape (vs. 12 m × 12 m symmetric)
  - Single asymmetric cylindrical landmark at (2, -1)
  - No 4-way ambiguity → PF converges quickly

Use this for clean visual demos of the adaptive map maintainer.

Setup in Isaac Sim:
  1. Script Editor → paste build_asymmetric_env.py → Shift+Enter
  2. Spawn TurtleBot3 burger at (0, 0, 0.2) [main room centre]
  3. Script Editor → paste fix_lidar_og.py → Shift+Enter
  4. Script Editor → paste gt_publisher.py → Shift+Enter
  5. Press Play
"""

from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os

_PKG_SHARE = get_package_share_directory("localizer")
MAP_PY   = os.path.join(_PKG_SHARE, "publish_map.py")
MAP_YAML = os.path.join(_PKG_SHARE, "map_asymmetric", "map.yaml")


def generate_launch_description():
    return LaunchDescription([
        # ── 1. Map publisher (asymmetric L-shape) ─────────────────────────────
        Node(
            executable="python3",
            arguments=[MAP_PY, MAP_YAML],
            name="map_publisher",
            output="screen",
        ),

        # ── 2. Particle filter + Adaptive Map Maintainer ──────────────────────
        Node(
            package="localizer",
            executable="particle_filter_node",
            name="particle_filter",
            output="screen",
            parameters=[{
                # PF tunables — fewer particles needed (smaller, asymmetric env)
                "num_particles":      3000,
                "map_x_min":         -4.5,
                "map_x_max":          4.5,
                "map_y_min":         -3.5,
                "map_y_max":          3.5,
                "likelihood_sigma":   0.15,
                "scan_subsample":     3,      # 360 / 3 = 120 beams (good fit/perf trade)
                "max_occ_dist":       2.0,
                "motion_noise_xy":    0.02,   # legacy — ignored
                "motion_noise_theta": 0.01,   # legacy — ignored
                "roughening_noise":   0.005,  # tighter cluster post-resample
                "recovery_fraction":  0.0,    # augmented MCL handles kidnap
                "max_particles_pub":  500,

                # Odometry-proportional motion model
                "alpha1": 0.2,
                "alpha2": 0.2,
                "alpha3": 0.2,
                "alpha4": 0.2,

                # Update gating
                "update_min_d": 0.20,
                "update_min_a": 0.15,

                # Augmented MCL
                "recovery_alpha_slow": 0.001,
                "recovery_alpha_fast": 0.1,

                # Initial pose — robot spawns at (0, 0) in the main room
                "set_initial_pose":   True,
                "initial_pose.x":     0.0,
                "initial_pose.y":     0.0,
                "initial_pose.yaw":   0.0,
                "initial_pose.cov_xx": 0.04,
                "initial_pose.cov_yy": 0.04,
                "initial_pose.cov_aa": 0.03,

                # Adaptive Map Maintenance
                "enable_adaptive_map": True,
                "tau_d":               0.15,
                "theta_thresh":        0.6,
                "K":                   10,
                "alpha":               0.3,
                "csv_every":           10,
                "csv_path":            "",
            }],
        ),
    ])
