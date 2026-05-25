#!/usr/bin/env python3
"""particle_filter_node.py
────────────────────────────────────────────────────────────────────────────
ROS2 Particle Filter localisation for TurtleBot3 in the symmetric 4-room
Isaac Sim environment.  Directly mirrors the MATLAB PF logic (range-only
landmark measurements, Gaussian sensor + motion models, systematic resampling)
but driven by live sensor data instead of a pre-defined motion sequence.

SUBSCRIPTIONS:
  /odom   (nav_msgs/Odometry)     – motion model  (delta x/y/θ from odometry)
  /scan   (sensor_msgs/LaserScan) – measurement model (range to landmarks)

PUBLICATIONS:
  /pf/pose      (geometry_msgs/PoseWithCovarianceStamped) – best estimate
  /pf/particles (geometry_msgs/PoseArray)                  – particle cloud

RUN:
  ros2 run <your_pkg> particle_filter_node
  # or directly:
  python3 particle_filter_node.py

TUNE via ROS2 parameters (all have sensible defaults):
  num_particles, map_x_min/max, map_y_min/max,
  landmark_x/y, sensor_noise_r, motion_noise_xy, motion_noise_theta,
  roughening_noise, max_particles_publish
"""

import math
import rclpy
import numpy as np
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import PoseWithCovarianceStamped, PoseArray, Pose


# ── Quaternion → yaw (no tf dependency) ──────────────────────────────────────
def _quat_to_yaw(q) -> float:
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny, cosy)


def _wrap(angles: np.ndarray) -> np.ndarray:
    return (angles + np.pi) % (2.0 * np.pi) - np.pi


# ─────────────────────────────────────────────────────────────────────────────

class ParticleFilterNode(Node):

    def __init__(self):
        super().__init__('particle_filter')

        # ── Declare all tunable parameters ───────────────────────────────────
        self.declare_parameter('num_particles',       3000)

        # Map extent matches build_symmetric_env.py defaults
        # (hw = hc + ROOM_W = 1 + 5 = 6,  outer wall adds WALL_T = 0.2)
        self.declare_parameter('map_x_min',  -6.2)
        self.declare_parameter('map_x_max',   6.2)
        self.declare_parameter('map_y_min',  -6.2)
        self.declare_parameter('map_y_max',   6.2)

        # Landmark positions — default = blue pillar in Room 1 (NE)
        # Add more landmarks (e.g. wall corners) as a list of equal-length x/y
        self.declare_parameter('landmark_x', [1.8])
        self.declare_parameter('landmark_y', [1.8])

        # ── Noise parameters (mirror MATLAB R and sigma values) ───────────────
        self.declare_parameter('sensor_noise_r',      0.5)   # R  in MATLAB
        self.declare_parameter('motion_noise_xy',     0.02)  # 0.02*randn in MATLAB
        self.declare_parameter('motion_noise_theta',  0.01)  # 0.01*randn
        self.declare_parameter('roughening_noise',    0.01)  # post-resample jitter

        self.declare_parameter('max_particles_publish', 500)

        # ── Read parameters ───────────────────────────────────────────────────
        N        = self.get_parameter('num_particles').value
        x_min    = self.get_parameter('map_x_min').value
        x_max    = self.get_parameter('map_x_max').value
        y_min    = self.get_parameter('map_y_min').value
        y_max    = self.get_parameter('map_y_max').value
        lm_x     = self.get_parameter('landmark_x').value
        lm_y     = self.get_parameter('landmark_y').value

        self.R            = self.get_parameter('sensor_noise_r').value
        self.sig_xy       = self.get_parameter('motion_noise_xy').value
        self.sig_th       = self.get_parameter('motion_noise_theta').value
        self.roughening   = self.get_parameter('roughening_noise').value
        self.max_pub      = self.get_parameter('max_particles_publish').value

        # ── State ─────────────────────────────────────────────────────────────
        self.N = N
        # (3, N): rows = [x, y, theta]
        self.particles = np.vstack([
            np.random.uniform(x_min, x_max, N),
            np.random.uniform(y_min, y_max, N),
            np.random.uniform(-np.pi, np.pi, N),
        ])
        self.weights = np.ones(N) / N

        # Landmarks: (L, 2)
        self.landmarks = np.column_stack([lm_x, lm_y]).reshape(-1, 2)

        self._last_odom: tuple | None = None   # (x, y, yaw)

        # ── ROS2 I/O ──────────────────────────────────────────────────────────
        self.create_subscription(Odometry,   '/odom',  self._odom_cb,  10)
        self.create_subscription(LaserScan,  '/scan',  self._scan_cb,  10)

        self._pose_pub  = self.create_publisher(
            PoseWithCovarianceStamped, '/pf/pose',      10)
        self._parts_pub = self.create_publisher(
            PoseArray,                '/pf/particles',  10)

        self.get_logger().info(
            f'Particle Filter ready  |  N={N}  '
            f'landmarks={list(zip(lm_x, lm_y))}')

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _odom_cb(self, msg: Odometry):
        """Motion model update: propagate particles by odometry delta."""
        x   = msg.pose.pose.position.x
        y   = msg.pose.pose.position.y
        yaw = _quat_to_yaw(msg.pose.pose.orientation)

        if self._last_odom is None:
            self._last_odom = (x, y, yaw)
            return

        dx  = x   - self._last_odom[0]
        dy  = y   - self._last_odom[1]
        dth = _wrap(np.array([yaw - self._last_odom[2]]))[0]
        self._last_odom = (x, y, yaw)

        # Skip trivial updates to avoid noise accumulation while standing still
        if abs(dx) < 1e-4 and abs(dy) < 1e-4 and abs(dth) < 1e-4:
            return

        self._motion_update(dx, dy, dth)
        self._publish_particles()

    def _scan_cb(self, msg: LaserScan):
        """Measurement model update: weight → resample → publish estimate."""
        if self._last_odom is None:
            return   # need at least one odom before measuring

        z = self._extract_ranges(msg)
        if z is None:
            return   # no valid landmark readings this scan

        self._measurement_update(z)
        self._resample()
        self._publish_estimate()
        self._publish_particles()

    # ── Particle filter core (mirrors MATLAB logic) ───────────────────────────

    def _motion_update(self, dx: float, dy: float, dth: float):
        """
        MATLAB equivalent:
          particles(1,:) += motion(1) + 0.02*randn(1,N)
          particles(2,:) += motion(2) + 0.02*randn(1,N)
          particles(3,:) += dth       + 0.01*randn(1,N)
        """
        N = self.N
        self.particles[0] += dx  + np.random.randn(N) * self.sig_xy
        self.particles[1] += dy  + np.random.randn(N) * self.sig_xy
        self.particles[2] += dth + np.random.randn(N) * self.sig_th
        self.particles[2]  = _wrap(self.particles[2])

    def _measurement_update(self, z: np.ndarray):
        """
        MATLAB equivalent:
          d_pred = sqrt(sum((landmarks - particles(1:2,i)').^2, 2))
          inno   = z - d_pred
          wght(i)= exp(-0.5 * sum(inno.^2) / R^2)

        Vectorised over all N particles at once.
        z : (L,)  measured ranges to each landmark
        """
        # dx, dy: (L, N)
        dx = self.landmarks[:, 0:1] - self.particles[0:1, :]
        dy = self.landmarks[:, 1:2] - self.particles[1:2, :]
        d_pred = np.sqrt(dx**2 + dy**2)           # (L, N)

        inno   = z[:, np.newaxis] - d_pred         # (L, N)
        log_w  = -0.5 * np.sum(inno**2, axis=0) / (self.R**2)   # (N,)
        log_w -= log_w.max()                        # numerical stability
        self.weights = np.exp(log_w)
        self.weights /= self.weights.sum()

    def _resample(self):
        """
        Systematic resampling (more efficient than the cumsum/rand loop in
        the MATLAB script — identical distribution).
        Followed by roughening jitter (mirrors MATLAB's post-resample randn).
        """
        N = self.N
        positions = (np.arange(N) + np.random.uniform()) / N
        cumsum    = np.cumsum(self.weights)
        cumsum[-1] = 1.0                            # guard floating-point edge
        idx = np.searchsorted(cumsum, positions)

        self.particles = self.particles[:, idx]

        # Roughening — mirrors:  particles += 0.01*randn(3,N)
        self.particles[:2] += np.random.randn(2, N) * self.roughening
        self.particles[2]  += np.random.randn(N)    * (self.roughening * 0.5)
        self.particles[2]   = _wrap(self.particles[2])
        self.weights[:] = 1.0 / N

    # ── Sensor extraction ─────────────────────────────────────────────────────

    def _extract_ranges(self, msg: LaserScan) -> np.ndarray | None:
        """
        For each landmark, find the LiDAR beam whose angle (in robot frame)
        points toward the landmark from the current best-estimate pose, then
        return that range reading.

        A small beam window (±5 beams) is searched to handle discretisation
        and minor pose error.  Returns None if any landmark has no valid hit.
        """
        est    = self._best_estimate()
        ranges = np.asarray(msg.ranges, dtype=np.float64)
        n_beams   = len(ranges)
        angle_inc = msg.angle_increment

        z = np.empty(len(self.landmarks))

        for i, lm in enumerate(self.landmarks):
            # Bearing to landmark in world frame, then rotated to robot frame
            bearing_world = math.atan2(lm[1] - est[1], lm[0] - est[0])
            bearing_robot = _wrap(np.array([bearing_world - est[2]]))[0]

            # Nearest beam index
            centre_idx = int(round(
                (bearing_robot - msg.angle_min) / angle_inc
            )) % n_beams

            # Search a ±5-beam window for a valid reading
            window = 5
            best_r = None
            for delta in range(-window, window + 1):
                idx = (centre_idx + delta) % n_beams
                r   = ranges[idx]
                if np.isfinite(r) and msg.range_min <= r <= msg.range_max:
                    best_r = r
                    break

            if best_r is None:
                return None   # landmark occluded or out of range
            z[i] = best_r

        return z

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _best_estimate(self) -> np.ndarray:
        """
        Weighted mean of particles.
        Uses circular mean for theta to avoid wrap-around artifacts.
        Mirrors MATLAB:  est = mean(particles, 2)
        """
        w  = self.weights
        ex = np.dot(w, self.particles[0])
        ey = np.dot(w, self.particles[1])
        es = np.dot(w, np.sin(self.particles[2]))
        ec = np.dot(w, np.cos(self.particles[2]))
        return np.array([ex, ey, math.atan2(es, ec)])

    # ── Publishers ────────────────────────────────────────────────────────────

    def _publish_estimate(self):
        est  = self._best_estimate()
        msg  = PoseWithCovarianceStamped()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.pose.pose.position.x  = float(est[0])
        msg.pose.pose.position.y  = float(est[1])
        msg.pose.pose.orientation.z = math.sin(est[2] * 0.5)
        msg.pose.pose.orientation.w = math.cos(est[2] * 0.5)
        self._pose_pub.publish(msg)

        self.get_logger().info(
            f'PF estimate  x={est[0]:.3f}  y={est[1]:.3f}  '
            f'θ={math.degrees(est[2]):.1f}°')

    def _publish_particles(self):
        """Down-sample before publishing to keep RViz responsive."""
        step = max(1, self.N // self.max_pub)
        msg  = PoseArray()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        for i in range(0, self.N, step):
            p = Pose()
            p.position.x  = float(self.particles[0, i])
            p.position.y  = float(self.particles[1, i])
            th = float(self.particles[2, i])
            p.orientation.z = math.sin(th * 0.5)
            p.orientation.w = math.cos(th * 0.5)
            msg.poses.append(p)
        self._parts_pub.publish(msg)


# ─────────────────────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = ParticleFilterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
