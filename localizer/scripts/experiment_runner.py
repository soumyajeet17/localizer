#!/usr/bin/env python3
"""experiment_runner.py — drive the three Adaptive Map Maintenance experiments.

Subscribes:
  /pf/pose      (geometry_msgs/PoseWithCovarianceStamped) — PF estimate
  /gt_pose      (geometry_msgs/PoseStamped)               — Isaac Sim ground truth
                                                            (from gt_publisher.py)

Publishes:
  /cmd_vel              (geometry_msgs/Twist)              — scripted trajectory
  /inject_map_change    (std_msgs/Float64MultiArray)
                          [cell_x, cell_y, new_value, radius]

Logs:
  /tmp/adaptive_runner_<exp>_<ts>.csv with columns:
    t, gt_x, gt_y, gt_theta, pf_x, pf_y, pf_theta,
    rmse_position, rmse_heading,
    best_w, mean_w, n_updated, n_hot, change_injected

  RMSE columns are *running window* (last 50 samples).

The optional best_w / mean_w / n_updated / n_hot columns are joined from
the maintainer's own CSV (path is read from `/particle_filter`'s `csv_path`
parameter or auto-found in /tmp). If the maintainer is not running
(--baseline mode), those columns are written as NaN.

Usage:
  ros2 run localizer experiment_runner.py --experiment 1
  ros2 run localizer experiment_runner.py --experiment 1 --baseline
  ros2 run localizer experiment_runner.py --experiment 2
  ros2 run localizer experiment_runner.py --experiment 3
"""
import argparse
import csv
import math
import os
import sys
import time
from collections import deque
from glob import glob
from typing import Optional

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseWithCovarianceStamped, PoseStamped, Twist
from std_msgs.msg import Float64MultiArray


def quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    siny = 2.0 * (qw * qz + qx * qy)
    cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny, cosy)


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


class ExperimentRunner(Node):

    LOG_HZ = 30.0
    WINDOW = 50

    def __init__(self, args: argparse.Namespace):
        super().__init__("experiment_runner")
        self.args = args

        self._gt: Optional[tuple] = None
        self._pf: Optional[tuple] = None
        self._inject_flag = 0  # set to 1 for one row right after publishing inject

        self._pos_window: deque = deque(maxlen=self.WINDOW)
        self._head_window: deque = deque(maxlen=self.WINDOW)

        self.create_subscription(
            PoseStamped, "/gt_pose", self._on_gt, 10)
        self.create_subscription(
            PoseWithCovarianceStamped, "/pf/pose", self._on_pf, 10)

        self._cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self._inj_pub = self.create_publisher(
            Float64MultiArray, "/inject_map_change", 10)

        ts = int(time.time())
        suffix = "_baseline" if args.baseline else ""
        self._csv_path = f"/tmp/adaptive_runner_exp{args.experiment}{suffix}_{ts}.csv"
        self._csv = open(self._csv_path, "w", newline="")
        self._writer = csv.writer(self._csv)
        self._writer.writerow([
            "t", "gt_x", "gt_y", "gt_theta",
            "pf_x", "pf_y", "pf_theta",
            "rmse_position", "rmse_heading",
            "best_w", "mean_w", "n_updated", "n_hot",
            "change_injected",
        ])
        self._csv.flush()

        self._t0 = self.get_clock().now().nanoseconds / 1e9
        self.create_timer(1.0 / self.LOG_HZ, self._tick_log)

        # Per-experiment timeline (list of (t_seconds, fn) callbacks)
        self._events = self._build_timeline(args.experiment)
        self._next_event = 0
        self.create_timer(0.05, self._tick_events)
        self.create_timer(0.10, self._tick_drive)

        # End the experiment after this many seconds
        self._end_at = args.duration

        self.get_logger().info(
            f"[exp{args.experiment}] runner up — logging to {self._csv_path}")

    # ── ROS callbacks ─────────────────────────────────────────────────────
    def _on_gt(self, msg: PoseStamped):
        yaw = quat_to_yaw(msg.pose.orientation.x, msg.pose.orientation.y,
                          msg.pose.orientation.z, msg.pose.orientation.w)
        self._gt = (msg.pose.position.x, msg.pose.position.y, yaw)

    def _on_pf(self, msg: PoseWithCovarianceStamped):
        yaw = quat_to_yaw(msg.pose.pose.orientation.x, msg.pose.pose.orientation.y,
                          msg.pose.pose.orientation.z, msg.pose.pose.orientation.w)
        self._pf = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)

    # ── periodic tickers ──────────────────────────────────────────────────
    def _tick_log(self):
        if self._gt is None or self._pf is None:
            return
        gx, gy, gth = self._gt
        px, py, pth = self._pf
        dx, dy = gx - px, gy - py
        pos_err  = math.hypot(dx, dy)
        head_err = abs(wrap_angle(gth - pth))
        self._pos_window.append(pos_err)
        self._head_window.append(head_err)
        rmse_pos = math.sqrt(sum(e*e for e in self._pos_window) / len(self._pos_window))
        rmse_head = math.sqrt(sum(e*e for e in self._head_window) / len(self._head_window))

        t_rel = self.get_clock().now().nanoseconds / 1e9 - self._t0
        self._writer.writerow([
            f"{t_rel:.4f}", gx, gy, gth, px, py, pth,
            f"{rmse_pos:.4f}", f"{rmse_head:.4f}",
            "", "", "", "",  # maintainer columns — joined post-run
            self._inject_flag,
        ])
        self._csv.flush()

        if self._inject_flag:
            self._inject_flag = 0

        if t_rel > self._end_at:
            self.get_logger().info(f"[exp] done — {self._csv_path}")
            self._finalize()

    def _tick_events(self):
        if self._next_event >= len(self._events):
            return
        t_rel = self.get_clock().now().nanoseconds / 1e9 - self._t0
        while (self._next_event < len(self._events)
               and self._events[self._next_event][0] <= t_rel):
            _, fn = self._events[self._next_event]
            try:
                fn()
            except Exception as e:
                self.get_logger().warn(f"event error: {e}")
            self._next_event += 1

    def _tick_drive(self):
        # Default scripted trajectory: gentle figure-8 (sinusoidal angular).
        if self._gt is None and self._pf is None:
            return
        t = self.get_clock().now().nanoseconds / 1e9 - self._t0
        msg = Twist()
        msg.linear.x = 0.18
        msg.angular.z = 0.6 * math.sin(0.4 * t)
        self._cmd_pub.publish(msg)

    # ── timelines ─────────────────────────────────────────────────────────
    def _inject(self, cx: int, cy: int, value: float, radius: int):
        m = Float64MultiArray()
        m.data = [float(cx), float(cy), float(value), float(radius)]
        self._inj_pub.publish(m)
        self._inject_flag = 1
        self.get_logger().info(
            f"[exp] injected [{cx},{cy}] v={value} r={radius}")

    def _build_timeline(self, exp: int):
        """Return a list of (t_seconds, callback) events."""
        if exp == 1:
            # Permanent wall injection at t=10s.
            # Pick a cell roughly in the middle of an open room (symmetric env
            # is 272×272 @ 0.05 m/px, origin (-6.8, -6.8) → centre ~136,136).
            return [(10.0, lambda: self._inject(170, 136, 1.0, 3))]
        if exp == 2:
            return [
                (10.0, lambda: self._inject(170, 136, 1.0, 3)),
                (40.0, lambda: self._inject(170, 136, 0.0, 3)),
            ]
        if exp == 3:
            # Grid-search is intentionally NOT scripted in events — instead
            # the user re-launches with different theta_thresh / K params and
            # we re-run a single-injection experiment per combination.
            # So treat exp 3 like exp 1 here. The driver script should loop.
            return [(10.0, lambda: self._inject(170, 136, 1.0, 3))]
        return []

    # ── teardown / post-run join ──────────────────────────────────────────
    def _finalize(self):
        self._csv.close()
        try:
            joined = self._join_maintainer_csv(self._csv_path)
            if joined:
                self.get_logger().info(f"[exp] enriched CSV: {joined}")
        except Exception as e:
            self.get_logger().warn(f"join failed: {e}")
        rclpy.shutdown()

    def _join_maintainer_csv(self, runner_csv: str) -> Optional[str]:
        """Find the most recent /tmp/adaptive_run_*.csv and merge by nearest t."""
        candidates = sorted(glob("/tmp/adaptive_run_*.csv"),
                            key=os.path.getmtime, reverse=True)
        if not candidates:
            return None
        maintainer_csv = candidates[0]
        if not os.path.exists(maintainer_csv):
            return None
        with open(maintainer_csv) as f:
            mr = list(csv.DictReader(f))
        if not mr:
            return None

        # mr['t'] is wall-clock seconds (rclcpp::Time::seconds()) — convert to
        # the runner's t_rel by subtracting the mr-row earliest sample.
        try:
            mr_t = [float(r["t"]) for r in mr]
            mr_t0 = mr_t[0]
            mr_rel = [t - mr_t0 for t in mr_t]
        except Exception:
            return None

        out = runner_csv.replace(".csv", "_joined.csv")
        with open(runner_csv) as f_in, open(out, "w", newline="") as f_out:
            reader = csv.DictReader(f_in)
            writer = csv.DictWriter(f_out, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                t = float(row["t"])
                # nearest-time merge
                idx = min(range(len(mr_rel)), key=lambda i: abs(mr_rel[i] - t))
                row["best_w"]    = mr[idx].get("best_w", "")
                row["mean_w"]    = mr[idx].get("mean_w", "")
                row["n_updated"] = mr[idx].get("n_updated", "")
                row["n_hot"]     = mr[idx].get("n_hot", "")
                writer.writerow(row)
        return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--baseline", action="store_true",
                        help="Run with adaptive disabled — for A/B comparison.")
    parser.add_argument("--duration", type=float, default=60.0,
                        help="Seconds to run before exit.")
    args = parser.parse_args()

    rclpy.init()
    node = ExperimentRunner(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
