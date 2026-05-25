#!/usr/bin/env python3
"""joy_teleop.py — gamepad teleop for TurtleBot3 in Isaac Sim.

Subscribes: /joy      (sensor_msgs/Joy)        from `ros2 run joy joy_node`
Publishes:  /cmd_vel  (geometry_msgs/Twist)

Mapping:
  Left stick  Y  → linear.x     (push forward = forward)
  Right stick X  → angular.z    (push left   = CCW / +z)

Run:
  ros2 run joy joy_node                             # publishes /joy
  python3 research_work/joy_teleop.py               # this node
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy
from geometry_msgs.msg import Twist


class JoyTeleop(Node):
    def __init__(self):
        super().__init__("joy_teleop")

        self.declare_parameter("axis_linear",    1)     # left stick Y
        self.declare_parameter("axis_angular",   3)     # right stick X
        self.declare_parameter("linear_scale",   0.3)   # m/s at full deflection
        self.declare_parameter("angular_scale",  1.0)   # rad/s at full deflection
        self.declare_parameter("deadzone",       0.08)
        self.declare_parameter("publish_rate_hz", 30.0)

        self._linear = 0.0
        self._angular = 0.0

        self._sub = self.create_subscription(Joy, "/joy", self._on_joy, 10)
        self._pub = self.create_publisher(Twist, "/cmd_vel", 10)

        rate = float(self.get_parameter("publish_rate_hz").value)
        self.create_timer(1.0 / rate, self._tick)

        self.get_logger().info("joy_teleop ready — move sticks to drive.")

    def _deadzone(self, v: float) -> float:
        dz = float(self.get_parameter("deadzone").value)
        return 0.0 if abs(v) < dz else v

    def _on_joy(self, msg: Joy):
        ax_lin = int(self.get_parameter("axis_linear").value)
        ax_ang = int(self.get_parameter("axis_angular").value)

        lin_raw = self._deadzone(msg.axes[ax_lin]) if ax_lin < len(msg.axes) else 0.0
        ang_raw = self._deadzone(msg.axes[ax_ang]) if ax_ang < len(msg.axes) else 0.0

        self._linear  = lin_raw * float(self.get_parameter("linear_scale").value)
        self._angular = ang_raw * float(self.get_parameter("angular_scale").value)

    def _tick(self):
        t = Twist()
        t.linear.x = self._linear
        t.angular.z = self._angular
        self._pub.publish(t)


def main():
    rclpy.init()
    try:
        rclpy.spin(JoyTeleop())
    except KeyboardInterrupt:
        pass
    rclpy.shutdown()


if __name__ == "__main__":
    main()
