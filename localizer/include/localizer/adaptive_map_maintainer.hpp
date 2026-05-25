// adaptive_map_maintainer.hpp ───────────────────────────────────────────────
// Evidence-gated selective occupancy-grid updater that lives in-process with
// the particle filter. The maintainer reads the PF's existing occupancy grid
// and pre-computed Euclidean Distance Transform (EDT) — by const reference,
// no copies — and produces a parallel "adaptive" map (m_) updated by
// posterior-weighted scan evidence.
//
// The PF continues to localize against the original static map; this class
// never modifies the PF's EDT. Cells whose adaptive value diverges from the
// PF's view are tracked in dirty_cells_ for future incremental EDT rebuild.
//
// Outputs:
//   /adaptive_map  (nav_msgs/OccupancyGrid, TRANSIENT_LOCAL)
//   /evidence_map  (nav_msgs/OccupancyGrid, TRANSIENT_LOCAL) — E[c] × 100
//   CSV at csv_path (or /tmp/adaptive_run_<unix_ts>.csv if path is empty)
//
// Inputs:
//   /inject_map_change (std_msgs/Float64MultiArray = [cell_x, cell_y, value, radius])

#pragma once

#include <Eigen/Dense>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

namespace localizer {

struct MapMeta {
  int    width{0};
  int    height{0};
  float  res{0.05f};
  double ox{0.0};
  double oy{0.0};
};

class AdaptiveMapMaintainer {
 public:
  // The parent node owns parameters, clock, and ROS handles. Caller retains
  // ownership of the node — this class holds a non-owning pointer.
  explicit AdaptiveMapMaintainer(rclcpp::Node * parent);

  // Called once per /map message (PF's map_cb), AFTER the PF has built its
  // dist_transform_. Stores const pointers to PF members; valid until the
  // next /map arrives or the node is destroyed.
  void on_map(const std::vector<int8_t> & map_data,
              const std::vector<float>  & dist_transform,
              const MapMeta             & meta);

  // Per-scan hook: invoke from PF scan_cb between measurement_update()
  // and resample(). Weights are the *posterior* (non-uniform) at this point.
  void update(const Eigen::MatrixXd     & particles,    // 3 × N
              const Eigen::VectorXd     & weights,      // N (normalized)
              const std::vector<double> & beam_angles,  // K (scan frame)
              const std::vector<double> & beam_ranges,  // K
              const Eigen::Vector3d     & best_particle,
              double                      best_weight,
              double                      mean_weight);

 private:
  // ── parent node (non-owning) ───────────────────────────────────────────
  rclcpp::Node * node_;

  // ── PF map handles (non-owning, refresh on every /map) ─────────────────
  const std::vector<int8_t> * map_data_{nullptr};
  const std::vector<float>  * dt_{nullptr};
  MapMeta                     meta_;
  bool                        map_ready_{false};
  // Hash of the last accepted map_data_ — skip state reset on republished
  // (identical) /map messages. publish_map.py republishes at 1 Hz.
  size_t                      map_hash_{0};

  // ── adaptive state, sized W*H once map arrives ─────────────────────────
  Eigen::ArrayXf  m_;           // adaptive occupancy in [0, 1]
  Eigen::ArrayXf  e_;           // last evidence ratio E[c]
  Eigen::ArrayXi  kappa_;       // persistence counter

  // dirty_cells_ accumulates indices of all cells whose adaptive value m_[c]
  // diverged from the PF's static EDT view. The PF continues to use the
  // original EDT for localization (intentional — see scan_cb hook).
  // Future work: incremental EDT rebuild over dirty_cells_ to feed back
  // into the PF likelihood field, which would convert this into a SLAM loop.
  std::unordered_set<int>     dirty_cells_;

  size_t step_{0};

  // ── live-tunable parameters (re-read every update) ─────────────────────
  double       tau_d_{0.15};
  double       theta_thresh_{0.6};
  int          K_{10};
  double       alpha_{0.3};
  int          csv_every_{10};
  std::string  csv_path_;

  // ── ROS handles ────────────────────────────────────────────────────────
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr        adaptive_map_pub_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr        evidence_map_pub_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr inject_sub_;

  // ── CSV ────────────────────────────────────────────────────────────────
  std::ofstream csv_;

  // ── helpers ────────────────────────────────────────────────────────────
  inline int  world_to_idx(double wx, double wy) const;          // -1 if OOB
  void        pull_params();                                     // ros2 param set support
  void        publish_maps(const rclcpp::Time & stamp);
  void        on_inject(const std_msgs::msg::Float64MultiArray::SharedPtr msg);
  void        init_csv();
};

}  // namespace localizer
