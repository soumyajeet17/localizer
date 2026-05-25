"""localize_adaptive.launch.py — symmetric 4-room map + Adaptive Map Maintenance.

Same PF parameters as localize_symmetric.launch.py, with the AdaptiveMapMaintainer
enabled and its tunables exposed.

Verify with:
  ros2 topic list | grep -E "adaptive|evidence|inject"
  ros2 topic pub --once /inject_map_change std_msgs/msg/Float64MultiArray \\
    "{data: [50.0, 50.0, 1.0, 2.0]}"
"""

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

        # ── 2. Particle filter + Adaptive Map Maintainer (in-process) ─────────
        Node(
            package="localizer",
            executable="particle_filter_node",
            name="particle_filter",
            output="screen",
            parameters=[{
                # PF tunables (same as localize_symmetric)
                "num_particles":      8000,
                "map_x_min":         -6.8,
                "map_x_max":          6.8,
                "map_y_min":         -6.8,
                "map_y_max":          6.8,
                "likelihood_sigma":   0.15,
                "scan_subsample":     1,
                "max_occ_dist":       2.0,
                "motion_noise_xy":    0.02,   # legacy — ignored by new motion model
                "motion_noise_theta": 0.01,   # legacy — ignored by new motion model
                "roughening_noise":   0.01,
                # Constant baseline injection — keep at 0 when set_initial_pose
                # is True (no symmetric ambiguity to break). Augmented MCL below
                # handles kidnap recovery on its own.
                "recovery_fraction":  0.0,
                "max_particles_pub":  1000,

                # Odometry-proportional motion model (AMCL-style)
                "alpha1": 0.2,
                "alpha2": 0.2,
                "alpha3": 0.2,
                "alpha4": 0.2,

                # Update gating — only run measurement update after ≥ this much motion
                "update_min_d": 0.25,
                "update_min_a": 0.2,

                # Augmented MCL — kidnap recovery via slow/fast likelihood EMAs.
                # Set both 0 to disable. With these defaults, recovery_fraction
                # can stay 0 — augmented MCL injects only on detected divergence.
                "recovery_alpha_slow": 0.001,
                "recovery_alpha_fast": 0.1,

                # Initial pose (matches AMCL's amcl_only.launch.py — TurtleBot3
                # spawns at the corridor junction). Avoids the 4-way symmetric
                # ambiguity that makes uniform global localization unreliable.
                # Override via RViz "2D Pose Estimate" / /initialpose at runtime.
                "set_initial_pose":   True,
                "initial_pose.x":     0.0,
                "initial_pose.y":     0.0,
                "initial_pose.yaw":   0.0,
                "initial_pose.cov_xx": 0.04,    # σ ≈ 20 cm (tight prior for known spawn)
                "initial_pose.cov_yy": 0.04,
                "initial_pose.cov_aa": 0.03,    # σ ≈ 10°

                # Adaptive Map Maintenance
                "enable_adaptive_map": True,
                "tau_d":               0.15,
                "theta_thresh":        0.6,
                "K":                   10,
                "alpha":               0.3,
                "csv_every":           10,
                "csv_path":            "",   # empty -> /tmp/adaptive_run_<unix_ts>.csv
            }],
        ),
    ])
