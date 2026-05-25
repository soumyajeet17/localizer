#!/usr/bin/env python3
"""publish_map.py — simple map publisher, no lifecycle needed.
Run: python3 research_work/publish_map.py
"""

import os, sys
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from nav_msgs.msg import OccupancyGrid

_DEFAULT_YAML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "map_asymmetric", "map.yaml")
YAML_PATH = sys.argv[1] if len(sys.argv) > 1 else _DEFAULT_YAML


def load_map():
    import yaml
    with open(YAML_PATH) as f:
        meta = yaml.safe_load(f)

    pgm_path = os.path.join(os.path.dirname(YAML_PATH), meta["image"])
    res      = float(meta["resolution"])
    origin   = meta["origin"]

    with open(pgm_path, "rb") as f:
        assert f.readline().strip() == b"P5", "need P5 PGM"
        line = f.readline()
        while line.startswith(b"#"):
            line = f.readline()
        w, h   = map(int, line.split())
        maxval = int(f.readline().strip())
        raw = np.frombuffer(f.read(), dtype=np.uint8).reshape(h, w)

    # PGM row 0 = top = max-y world.
    # ROS OccupancyGrid data[0] = bottom-left = min-y world  →  flip vertically.
    raw = np.flipud(raw)

    # Our encoding: 255=free, 0=occupied, 205=unknown
    # ROS encoding:   0=free, 100=occupied,  -1=unknown
    data = np.full(h * w, -1, dtype=np.int8)
    flat = raw.flatten()
    data[flat == 255] = 0
    data[flat == 0]   = 100

    return data.tolist(), w, h, res, origin


class MapPub(Node):
    def __init__(self):
        super().__init__("map_publisher")

        qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self._pub = self.create_publisher(OccupancyGrid, "/map", qos)

        data, w, h, res, origin = load_map()
        self._msg = OccupancyGrid()
        self._msg.header.frame_id       = "map"
        self._msg.info.resolution       = res
        self._msg.info.width            = w
        self._msg.info.height           = h
        self._msg.info.origin.position.x = float(origin[0])
        self._msg.info.origin.position.y = float(origin[1])
        self._msg.info.origin.orientation.w = 1.0
        self._msg.data = data

        self._publish()
        self.create_timer(1.0, self._publish)
        self.get_logger().info(f"Map ready: {w}×{h} px, {res} m/px, "
                               f"origin=({origin[0]:.2f}, {origin[1]:.2f})")

    def _publish(self):
        self._msg.header.stamp = self.get_clock().now().to_msg()
        self._pub.publish(self._msg)


def main():
    if not os.path.exists(YAML_PATH):
        print(f"Map not found: {YAML_PATH}")
        print("Run:  python3 research_work/generate_map.py  first.")
        sys.exit(1)
    rclpy.init()
    rclpy.spin(MapPub())
    rclpy.shutdown()


if __name__ == "__main__":
    main()
