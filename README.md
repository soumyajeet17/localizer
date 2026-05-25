# Particle Filter Localizer — Isaac Sim 4-Room Environment

ROS2 particle filter localization for a mobile robot (TurtleBot3) navigating a symmetric 4-room environment simulated in NVIDIA Isaac Sim.

---

## Overview

This repository contains:

- **`localizer/`** — ROS2 C++ package implementing a particle filter with a **likelihood field sensor model** (full occupancy-grid geometry, no explicit landmarks)
- **`particle_filter_node.py`** — Python prototype using a **landmark-based range-only sensor model** (mirrors the original MATLAB PF logic)
- **`map/`** — Occupancy grid map of the symmetric 4-room environment (`.pgm` + `.yaml`)
- **`map_asymmetric/`** — Occupancy grid map of an asymmetric variant
- Environment builder scripts (`build_symmetric_env.py`, `build_asymmetric_env.py`, etc.)

---

## Environment

A 4-room maze built in Isaac Sim with interconnected corridors. The robot navigates using LiDAR (`/scan`) and wheel odometry (`/odom`).

**Frozen occupancy-grid map (12.4 m × 12.4 m, 0.05 m/cell):**

![Frozen Map](frozen_map.png)

---

## Results

Particle cloud converging on the robot's true position during live localisation in Isaac Sim (left: 3-D sim view, right: 2-D map with particle cloud in red):

![Localisation Results](results1.png)

---

## Package: `localizer` (C++)

### Algorithm

- **Motion model** — odometry delta with Gaussian noise (`motion_noise_xy`, `motion_noise_theta`)
- **Sensor model** — likelihood field: a distance transform of the occupancy grid scores each particle by how well the predicted scan matches the map
- **Resampling** — systematic resampling followed by roughening jitter

### Topics

| Direction | Topic | Type |
|-----------|-------|------|
| Subscribe | `/odom` | `nav_msgs/Odometry` |
| Subscribe | `/scan` | `sensor_msgs/LaserScan` |
| Subscribe | `/map` | `nav_msgs/OccupancyGrid` |
| Publish | `/pf/pose` | `geometry_msgs/PoseWithCovarianceStamped` |
| Publish | `/pf/particles` | `geometry_msgs/PoseArray` |
| Publish | `/scan_map` | `sensor_msgs/LaserScan` |

### Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_particles` | 3000 | Number of particles |
| `likelihood_sigma` | 0.2 | Sensor model σ [m] |
| `scan_subsample` | 10 | Use every Nth LiDAR beam |
| `max_occ_dist` | 2.0 | Distance-transform cap [m] |
| `motion_noise_xy` | 0.02 | Translation noise σ [m] |
| `motion_noise_theta` | 0.01 | Rotation noise σ [rad] |

---

## Dependencies

- ROS2 (Humble or later)
- `rclcpp`, `nav_msgs`, `sensor_msgs`, `geometry_msgs`, `tf2_ros`
- Eigen3
- NVIDIA Isaac Sim (for simulation)

---

## Build & Run

```bash
# Build
cd <your_ros2_ws>
colcon build --packages-select localizer

# Launch (symmetric map)
ros2 launch localizer localize_symmetric.launch.py

# Launch (asymmetric map)
ros2 launch localizer localize_apf.launch.py
```

To run the Python prototype standalone:

```bash
python3 particle_filter_node.py
```
