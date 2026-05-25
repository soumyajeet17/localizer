/**
 * particle_filter_node.cpp
 * ────────────────────────────────────────────────────────────────────────────
 * ROS2 Particle Filter localisation using the likelihood field sensor model.
 * No landmarks — the full room geometry from the occupancy-grid map is used.
 *
 * SUBSCRIPTIONS
 *   /odom   (nav_msgs/Odometry)       – motion model (delta x/y/θ)
 *   /scan   (sensor_msgs/LaserScan)   – measurement model (full scan)
 *   /map    (nav_msgs/OccupancyGrid)  – distance transform source
 *
 * PUBLICATIONS
 *   /pf/pose      (geometry_msgs/PoseWithCovarianceStamped) – best estimate
 *   /pf/particles (geometry_msgs/PoseArray)                  – particle cloud
 *   /scan_map     (sensor_msgs/LaserScan)  – scan re-stamped with wall time
 *
 * PARAMETERS
 *   num_particles       int    3000
 *   map_x_min/max       double ±4.5
 *   map_y_min/max       double −3.5 / +3.5
 *   likelihood_sigma    double 0.2   – sensor model σ [m]
 *   scan_subsample      int    10    – use every Nth beam (360/10 = 36 beams)
 *   max_occ_dist        double 2.0   – dist-transform cap [m]
 *   motion_noise_xy     double 0.02
 *   motion_noise_theta  double 0.01
 *   roughening_noise    double 0.01
 *   max_particles_pub   int    500
 */

#include <rclcpp/rclcpp.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <tf2_ros/transform_broadcaster.hpp>
#include <tf2_ros/static_transform_broadcaster.hpp>

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <memory>
#include <numeric>
#include <queue>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "localizer/adaptive_map_maintainer.hpp"

// ── Helpers ───────────────────────────────────────────────────────────────────

static double quat_to_yaw(const geometry_msgs::msg::Quaternion & q)
{
  double siny = 2.0 * (q.w * q.z + q.x * q.y);
  double cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
  return std::atan2(siny, cosy);
}

static double wrap_angle(double a)
{
  return std::atan2(std::sin(a), std::cos(a));
}

// ─────────────────────────────────────────────────────────────────────────────

class ParticleFilterNode : public rclcpp::Node
{
public:
  explicit ParticleFilterNode(const rclcpp::NodeOptions & options = rclcpp::NodeOptions())
  : Node("particle_filter", options), rng_(std::random_device{}())
  {
    // ── Declare parameters ──────────────────────────────────────────────────
    declare_parameter("num_particles",      3000);
    declare_parameter("map_x_min",         -4.5);
    declare_parameter("map_x_max",          4.5);
    declare_parameter("map_y_min",         -3.5);
    declare_parameter("map_y_max",          3.5);
    declare_parameter("likelihood_sigma",   0.2);   // sensor model σ [m]
    declare_parameter("scan_subsample",     10);    // use every Nth beam
    declare_parameter("max_occ_dist",       2.0);   // distance transform cap [m]
    declare_parameter("motion_noise_xy",    0.02);
    declare_parameter("motion_noise_theta", 0.01);
    declare_parameter("roughening_noise",   0.01);
    declare_parameter("recovery_fraction",  0.05);  // fraction of random particles injected per resample
    declare_parameter("max_particles_pub",  500);

    // ── Odometry-proportional motion model (Probabilistic Robotics ch.5) ────
    // AMCL-style alphas: noise variance scales with actual motion magnitude,
    // so a stationary robot adds zero spread.
    declare_parameter("alpha1",       0.2);   // rot noise from rot
    declare_parameter("alpha2",       0.2);   // rot noise from trans
    declare_parameter("alpha3",       0.2);   // trans noise from trans
    declare_parameter("alpha4",       0.2);   // trans noise from rot

    // ── Update gating (skip measurement_update + resample below thresholds) ─
    declare_parameter("update_min_d", 0.25);  // [m]
    declare_parameter("update_min_a", 0.2);   // [rad]

    // ── Augmented MCL (Probabilistic Robotics ch.8 / Nav2 AMCL parity) ──────
    // Tracks slow/fast EMAs of mean particle likelihood; injects random
    // particles only when fast<<slow (= sudden observation-model divergence).
    // Set both to 0 to disable. AMCL defaults: 0.001 / 0.1.
    declare_parameter("recovery_alpha_slow", 0.001);
    declare_parameter("recovery_alpha_fast", 0.1);

    // ── Initial pose (Nav2 AMCL parity) ──────────────────────────────────────
    // When true, seed all particles from a Gaussian around (x, y, yaw) on
    // first /map arrival instead of uniformly across free cells. Avoids
    // global-localization ambiguity in symmetric envs. Matches AMCL behavior.
    // Always honors /initialpose (RViz "2D Pose Estimate") regardless.
    declare_parameter("set_initial_pose",   false);
    declare_parameter("initial_pose.x",     0.0);
    declare_parameter("initial_pose.y",     0.0);
    declare_parameter("initial_pose.yaw",   0.0);
    declare_parameter("initial_pose.cov_xx", 0.25);   // (0.5 m)² σ²
    declare_parameter("initial_pose.cov_yy", 0.25);
    declare_parameter("initial_pose.cov_aa", 0.0685); // ~(15°)² σ²

    // ── Adaptive Map Maintenance parameters (consumed by AdaptiveMapMaintainer)
    declare_parameter("enable_adaptive_map", false);
    declare_parameter("tau_d",               0.15);   // mismatch distance threshold [m]
    declare_parameter("theta_thresh",        0.6);    // evidence ratio threshold
    declare_parameter("K",                   10);     // persistence count before update
    declare_parameter("alpha",               0.3);    // map learning rate
    declare_parameter("csv_every",           10);     // log every Nth scan
    declare_parameter("csv_path",            std::string{});  // empty → /tmp/adaptive_run_<ts>.csv

    // ── Read parameters ─────────────────────────────────────────────────────
    N_               = get_parameter("num_particles").as_int();
    double x_min     = get_parameter("map_x_min").as_double();
    double x_max     = get_parameter("map_x_max").as_double();
    double y_min     = get_parameter("map_y_min").as_double();
    double y_max     = get_parameter("map_y_max").as_double();
    lk_sigma_        = get_parameter("likelihood_sigma").as_double();
    scan_subsample_  = get_parameter("scan_subsample").as_int();
    max_occ_dist_    = static_cast<float>(get_parameter("max_occ_dist").as_double());
    sig_xy_          = get_parameter("motion_noise_xy").as_double();
    sig_th_          = get_parameter("motion_noise_theta").as_double();
    // sig_xy_ / sig_th_ are retained for backwards compat with launches that
    // still set motion_noise_xy/theta — the new motion_update uses alpha1..4.
    roughening_       = get_parameter("roughening_noise").as_double();
    recovery_fraction_= get_parameter("recovery_fraction").as_double();
    max_pub_          = get_parameter("max_particles_pub").as_int();

    alpha1_           = get_parameter("alpha1").as_double();
    alpha2_           = get_parameter("alpha2").as_double();
    alpha3_           = get_parameter("alpha3").as_double();
    alpha4_           = get_parameter("alpha4").as_double();
    update_min_d_     = get_parameter("update_min_d").as_double();
    update_min_a_     = get_parameter("update_min_a").as_double();
    alpha_slow_       = get_parameter("recovery_alpha_slow").as_double();
    alpha_fast_       = get_parameter("recovery_alpha_fast").as_double();

    set_initial_pose_ = get_parameter("set_initial_pose").as_bool();
    init_x_           = get_parameter("initial_pose.x").as_double();
    init_y_           = get_parameter("initial_pose.y").as_double();
    init_yaw_         = get_parameter("initial_pose.yaw").as_double();
    init_cov_xx_      = get_parameter("initial_pose.cov_xx").as_double();
    init_cov_yy_      = get_parameter("initial_pose.cov_yy").as_double();
    init_cov_aa_      = get_parameter("initial_pose.cov_aa").as_double();

    // Particles will be properly reinitialised from free cells once /map
    // arrives (map_cb).  Allocate and fill with uniform bounding-box samples
    // as a temporary placeholder — scan_cb is gated on map_received_ so
    // these placeholder particles are never used for weighting.
    particles_.resize(3, N_);
    {
      std::uniform_real_distribution<double> ux(x_min, x_max);
      std::uniform_real_distribution<double> uy(y_min, y_max);
      std::uniform_real_distribution<double> uth(-M_PI, M_PI);
      for (int i = 0; i < N_; ++i) {
        particles_(0, i) = ux(rng_);
        particles_(1, i) = uy(rng_);
        particles_(2, i) = uth(rng_);
      }
    }
    weights_ = Eigen::VectorXd::Constant(N_, 1.0 / N_);
    log_w_.resize(N_);

    // ── ROS2 I/O ────────────────────────────────────────────────────────────
    auto sensor_qos = rclcpp::SensorDataQoS();

    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      "/odom", sensor_qos,
      std::bind(&ParticleFilterNode::odom_cb, this, std::placeholders::_1));

    scan_sub_ = create_subscription<sensor_msgs::msg::LaserScan>(
      "/scan", sensor_qos,
      std::bind(&ParticleFilterNode::scan_cb, this, std::placeholders::_1));

    // /map is published with TRANSIENT_LOCAL — match that QoS so we get the
    // latched message immediately on subscribe.
    rclcpp::QoS map_qos(1);
    map_qos.transient_local().reliable();
    map_sub_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
      "/map", map_qos,
      std::bind(&ParticleFilterNode::map_cb, this, std::placeholders::_1));

    // /initialpose — RViz "2D Pose Estimate" button (PoseWithCovarianceStamped).
    initialpose_sub_ = create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
      "/initialpose", 10,
      std::bind(&ParticleFilterNode::initialpose_cb, this, std::placeholders::_1));

    pose_pub_  = create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>(
      "/pf/pose", 10);
    parts_pub_ = create_publisher<geometry_msgs::msg::PoseArray>(
      "/pf/particles", 10);
    scan_restamped_pub_ = create_publisher<sensor_msgs::msg::LaserScan>(
      "/scan_map", 10);

    tf_broadcaster_        = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
    static_tf_broadcaster_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(*this);

    // ── Static TF: base_footprint → base_scan (TurtleBot3 burger) ────────────
    geometry_msgs::msg::TransformStamped static_tf;
    static_tf.header.stamp    = now();
    static_tf.header.frame_id = "base_footprint";
    static_tf.child_frame_id  = "base_scan";
    static_tf.transform.translation.x = -0.032;
    static_tf.transform.translation.z =  0.172;
    static_tf.transform.rotation.w = 1.0;
    static_tf_broadcaster_->sendTransform(static_tf);

    // ── Initial identity map → odom TF ──────────────────────────────────────
    publish_identity_map_odom();
    map_odom_timer_ = create_wall_timer(
      std::chrono::seconds(1),
      [this]() {
        if (!odom_init_) publish_identity_map_odom();
        else map_odom_timer_->cancel();
      });

    RCLCPP_INFO(get_logger(),
      "Particle Filter ready  |  N=%d  σ=%.2f m  subsample=%d  waiting for /map…",
      N_, lk_sigma_, scan_subsample_);

    // ── Optional: Adaptive Map Maintenance ──────────────────────────────────
    // Constructed lazily so non-adaptive launches are completely unaffected.
    // The maintainer holds a non-owning pointer to this node for params/clock.
    if (get_parameter("enable_adaptive_map").as_bool()) {
      adaptive_ = std::make_unique<localizer::AdaptiveMapMaintainer>(this);
    }
  }

private:
  // ── Callbacks ───────────────────────────────────────────────────────────────

  void map_cb(const nav_msgs::msg::OccupancyGrid::SharedPtr msg)
  {
    // publish_map.py republishes /map at 1 Hz with identical content.
    // Without this guard, every second we'd rebuild the EDT and reinitialise
    // particles — destroying convergence. Hash-skip on identical content.
    static_assert(sizeof(int8_t) == sizeof(char), "int8_t must be byte-sized");
    std::hash<std::string_view> hasher;
    const size_t new_hash = hasher(std::string_view(
      reinterpret_cast<const char *>(msg->data.data()), msg->data.size()));
    const bool size_changed =
      (map_width_  != static_cast<int>(msg->info.width)  ||
       map_height_ != static_cast<int>(msg->info.height) ||
       std::abs(map_res_ - msg->info.resolution)        > 1e-6f ||
       std::abs(map_ox_  - msg->info.origin.position.x) > 1e-6  ||
       std::abs(map_oy_  - msg->info.origin.position.y) > 1e-6);
    if (map_received_ && !size_changed && new_hash == map_hash_) {
      return;   // identical republish — keep PF state intact
    }
    map_hash_ = new_hash;

    map_width_  = static_cast<int>(msg->info.width);
    map_height_ = static_cast<int>(msg->info.height);
    map_res_    = msg->info.resolution;
    map_ox_     = msg->info.origin.position.x;
    map_oy_     = msg->info.origin.position.y;
    map_data_   = msg->data;   // copy: int8, 0=free 100=occ -1=unknown

    build_distance_transform();

    // Hand the static map snapshot to the AdaptiveMapMaintainer (if enabled).
    // The maintainer keeps const pointers into our members; it never modifies
    // them. PF localizes against this same dist_transform_ for the entire run.
    if (adaptive_) {
      adaptive_->on_map(map_data_, dist_transform_,
                        localizer::MapMeta{map_width_, map_height_,
                                           map_res_, map_ox_, map_oy_});
    }

    // Collect indices of all free cells for free-space sampling
    free_cells_.clear();
    for (int i = 0; i < map_width_ * map_height_; ++i) {
      if (map_data_[i] == 0) free_cells_.push_back(i);
    }

    // Rebuild sampling distributions now that free_cells_ is populated
    cell_dist_   = std::uniform_int_distribution<int>(0, static_cast<int>(free_cells_.size()) - 1);
    jitter_dist_ = std::uniform_real_distribution<double>(0.0, map_res_);

    // Reinitialise particle cloud — Gaussian seed if requested (AMCL-style),
    // otherwise uniform from free cells (global localization).
    if (set_initial_pose_) {
      seed_particles_gaussian(init_x_, init_y_, init_yaw_,
                              init_cov_xx_, init_cov_yy_, init_cov_aa_);
      best_particle_ = Eigen::Vector3d(init_x_, init_y_, init_yaw_);
      pose_for_tf_   = best_particle_;
      RCLCPP_INFO(get_logger(),
        "/map received (%d×%d @ %.3f m/px)  free cells: %zu  particles seeded "
        "Gaussian @ (%.2f, %.2f, %.1f°)",
        map_width_, map_height_, map_res_, free_cells_.size(),
        init_x_, init_y_, init_yaw_ * 180.0 / M_PI);
    } else {
      for (int i = 0; i < N_; ++i) {
        auto [x, y, th] = sample_free_pose();
        particles_(0, i) = x;
        particles_(1, i) = y;
        particles_(2, i) = th;
      }
      RCLCPP_INFO(get_logger(),
        "/map received (%d×%d @ %.3f m/px)  free cells: %zu  particles uniform.",
        map_width_, map_height_, map_res_, free_cells_.size());
    }
    weights_.setConstant(1.0 / N_);

    map_received_ = true;
  }

  void initialpose_cb(const geometry_msgs::msg::PoseWithCovarianceStamped::SharedPtr msg)
  {
    if (!map_received_) {
      RCLCPP_WARN(get_logger(),
        "/initialpose ignored — waiting for /map.");
      return;
    }
    const double yaw = quat_to_yaw(msg->pose.pose.orientation);
    // PoseWithCovariance covariance is row-major 6×6 [x,y,z,roll,pitch,yaw].
    const double cov_xx = msg->pose.covariance[0]   > 0.0 ? msg->pose.covariance[0]   : init_cov_xx_;
    const double cov_yy = msg->pose.covariance[7]   > 0.0 ? msg->pose.covariance[7]   : init_cov_yy_;
    const double cov_aa = msg->pose.covariance[35]  > 0.0 ? msg->pose.covariance[35]  : init_cov_aa_;
    seed_particles_gaussian(msg->pose.pose.position.x,
                            msg->pose.pose.position.y,
                            yaw, cov_xx, cov_yy, cov_aa);
    weights_.setConstant(1.0 / N_);
    best_particle_ = Eigen::Vector3d(msg->pose.pose.position.x,
                                     msg->pose.pose.position.y, yaw);
    pose_for_tf_   = best_particle_;
    log_ema_init_ = false;        // restart augmented MCL EMAs
    acc_d_ = acc_a_ = 0.0;        // force a fresh measurement update on next scan

    publish_particles();          // RViz cloud snaps to new prior immediately
    broadcast_map_odom(pose_for_tf_);

    RCLCPP_INFO(get_logger(),
      "/initialpose received — particles re-seeded Gaussian @ (%.2f, %.2f, %.1f°)",
      msg->pose.pose.position.x, msg->pose.pose.position.y, yaw * 180.0 / M_PI);
  }

  void seed_particles_gaussian(double x, double y, double yaw,
                               double cov_xx, double cov_yy, double cov_aa)
  {
    std::normal_distribution<double> nx(0.0, std::sqrt(std::max(cov_xx, 1e-9)));
    std::normal_distribution<double> ny(0.0, std::sqrt(std::max(cov_yy, 1e-9)));
    std::normal_distribution<double> na(0.0, std::sqrt(std::max(cov_aa, 1e-9)));
    for (int i = 0; i < N_; ++i) {
      particles_(0, i) = x + nx(rng_);
      particles_(1, i) = y + ny(rng_);
      particles_(2, i) = wrap_angle(yaw + na(rng_));
    }
  }

  void odom_cb(const nav_msgs::msg::Odometry::SharedPtr msg)
  {
    double x   = msg->pose.pose.position.x;
    double y   = msg->pose.pose.position.y;
    double yaw = quat_to_yaw(msg->pose.pose.orientation);

    // Broadcast odom → base_footprint TF
    {
      geometry_msgs::msg::TransformStamped tf;
      tf.header.stamp    = now();
      tf.header.frame_id = "odom";
      tf.child_frame_id  = "base_footprint";
      tf.transform.translation.x = x;
      tf.transform.translation.y = y;
      tf.transform.rotation = msg->pose.pose.orientation;
      tf_broadcaster_->sendTransform(tf);
    }

    if (!odom_init_) {
      odom_x_ = x;  odom_y_ = y;  odom_yaw_ = yaw;
      odom_init_ = true;
      return;
    }

    double dx  = x   - odom_x_;
    double dy  = y   - odom_y_;
    double dth = wrap_angle(yaw - odom_yaw_);
    const double prev_yaw = odom_yaw_;   // capture BEFORE mutation

    odom_x_ = x;  odom_y_ = y;  odom_yaw_ = yaw;

    // Re-broadcast map→odom using the latest cached pose estimate (set by
    // publish_estimate). At ~50 Hz this keeps the TF tree fresh for RViz
    // even between measurement updates (which fire every 25 cm of motion).
    broadcast_map_odom(pose_for_tf_);

    if (std::abs(dx) < 1e-4 && std::abs(dy) < 1e-4 && std::abs(dth) < 1e-4) return;

    motion_update(dx, dy, dth, prev_yaw);

    // Accumulate motion magnitude — scan_cb consumes & resets these to gate
    // measurement_update + resample (AMCL update_min_d / update_min_a).
    acc_d_ += std::sqrt(dx * dx + dy * dy);
    acc_a_ += std::abs(dth);

    publish_particles();
  }

  void scan_cb(const sensor_msgs::msg::LaserScan::SharedPtr msg)
  {
    // Re-stamp with wall time so RViz TF lookup works (Isaac Sim uses sim time)
    auto restamped = *msg;
    restamped.header.stamp = now();
    scan_restamped_pub_->publish(restamped);

    if (!odom_init_ || !map_received_) return;

    // ── Update gating (AMCL-style) ──────────────────────────────────────────
    // Skip the (expensive) measurement update + resample until the robot has
    // moved at least update_min_d / update_min_a. We don't publish_estimate
    // here — odom_cb broadcasts map→odom every callback (~50 Hz), and
    // publish_estimate would just re-publish the stale estimate at 50 Hz with
    // a spammy log line per call.
    if (acc_d_ < update_min_d_ && acc_a_ < update_min_a_) {
      return;
    }
    acc_d_ = 0.0;
    acc_a_ = 0.0;

    measurement_update(*msg);

    // ── Adaptive Map Maintenance hook ───────────────────────────────────────
    // PF localizes against the static dist_transform_ owned by this class.
    // The maintainer reads the same EDT but never modifies it — by design.
    // dirty_cells_ inside the maintainer accumulates cells whose adaptive
    // value m_[c] has diverged from the PF view; an incremental EDT rebuild
    // over those cells (which would close a SLAM loop) is left as future work.
    // We invoke the hook after measurement_update (so weights_ is the
    // posterior) and before resample (which would flatten weights_ to 1/N).
    if (adaptive_) {
      adaptive_->update(particles_, weights_,
                        beam_angles_, beam_ranges_,
                        best_particle_,
                        weights_.maxCoeff(), weights_.mean());
    }

    resample();
    publish_estimate();
    publish_particles();
  }

  // ── Particle filter core ────────────────────────────────────────────────────

  /**
   * Odometry-proportional motion model
   * (Probabilistic Robotics, Thrun et al., sample_motion_model_odometry).
   *
   * Decomposes the odom delta (dx, dy, dθ) into (δrot1, δtrans, δrot2)
   * relative to the previous odom yaw, samples noisy versions per particle,
   * and applies each in the particle's own frame.
   *
   * This corrects two issues with the old model:
   *   1. Each particle now propagates in its OWN heading, so wrong-room
   *      particles before convergence translate consistently with the room
   *      they're in (rather than all jumping in the same world direction).
   *   2. Noise scales with motion magnitude — a stationary robot adds zero
   *      spread, eliminating idle wobble.
   */
  void motion_update(double dx, double dy, double dth, double prev_yaw)
  {
    const double trans = std::sqrt(dx * dx + dy * dy);
    double rot1, rot2;
    if (trans < 0.01) {
      // Pure rotation (or no motion) — atan2 is ambiguous, treat all
      // angular delta as δrot2.
      rot1 = 0.0;
      rot2 = dth;
    } else {
      rot1 = wrap_angle(std::atan2(dy, dx) - prev_yaw);
      rot2 = wrap_angle(dth - rot1);
    }

    // Variance terms per Probabilistic Robotics. σ = std-dev (AMCL convention).
    const double s_rot1  = std::sqrt(alpha1_ * rot1 * rot1
                                   + alpha2_ * trans * trans);
    const double s_trans = std::sqrt(alpha3_ * trans * trans
                                   + alpha4_ * (rot1 * rot1 + rot2 * rot2));
    const double s_rot2  = std::sqrt(alpha1_ * rot2 * rot2
                                   + alpha2_ * trans * trans);

    // Floor σ above 0 — std::normal_distribution(σ=0) is technically OK in
    // C++ standard but flaky on some libc++ versions.
    std::normal_distribution<double> n_rot1 (0.0, std::max(s_rot1,  1e-6));
    std::normal_distribution<double> n_trans(0.0, std::max(s_trans, 1e-6));
    std::normal_distribution<double> n_rot2 (0.0, std::max(s_rot2,  1e-6));

    for (int i = 0; i < N_; ++i) {
      const double r1 = rot1  - n_rot1(rng_);
      const double tr = trans - n_trans(rng_);
      const double r2 = rot2  - n_rot2(rng_);
      const double th = particles_(2, i) + r1;
      particles_(0, i) += tr * std::cos(th);
      particles_(1, i) += tr * std::sin(th);
      particles_(2, i)  = wrap_angle(th + r2);
    }
  }

  /**
   * Likelihood field sensor model.
   *
   * For each particle, every Nth scan beam endpoint is projected into world
   * frame and the precomputed distance-to-nearest-obstacle is looked up.
   * The log-weight contribution is  −0.5 · d² / σ²  (Gaussian likelihood).
   * This uses the full room geometry — no landmarks needed.
   */
  void measurement_update(const sensor_msgs::msg::LaserScan & scan)
  {
    const int    n_beams = static_cast<int>(scan.ranges.size());
    const double sigma2  = lk_sigma_ * lk_sigma_;
    log_w_.setZero();

    // Pre-compute beam angles (independent of particle pose)
    beam_angles_.clear();
    beam_ranges_.clear();
    for (int b = 0; b < n_beams; b += scan_subsample_) {
      const float r = scan.ranges[b];
      if (!std::isfinite(r) || r < scan.range_min || r > scan.range_max) continue;
      beam_angles_.push_back(scan.angle_min + b * scan.angle_increment);
      beam_ranges_.push_back(static_cast<double>(r));
    }

    for (int i = 0; i < N_; ++i) {
      const double px   = particles_(0, i);
      const double py   = particles_(1, i);
      // Pre-compute sin/cos of particle heading once per particle
      const double cpth = std::cos(particles_(2, i));
      const double spth = std::sin(particles_(2, i));

      for (int k = 0; k < static_cast<int>(beam_angles_.size()); ++k) {
        const double ca = std::cos(beam_angles_[k]);
        const double sa = std::sin(beam_angles_[k]);
        // cos(pth+angle) = cpth*ca - spth*sa,  sin(pth+angle) = spth*ca + cpth*sa
        const double ex = px + beam_ranges_[k] * (cpth * ca - spth * sa);
        const double ey = py + beam_ranges_[k] * (spth * ca + cpth * sa);
        const double d  = lookup_dist(ex, ey);
        log_w_(i) += -0.5 * d * d / sigma2;
      }
    }

    const double max_log_w = log_w_.maxCoeff();
    log_w_.array() -= max_log_w;            // numerical stability
    weights_ = log_w_.array().exp();

    // ── Augmented MCL likelihood EMA tracking ────────────────────────────────
    // PR's algorithm needs the *unnormalized* mean particle weight to compare
    // across scans. Computing it directly (exp(max_log_w) * mean(post-shift))
    // can overflow, so we keep everything in log space:
    //   log(w_avg) = max_log_w + log(mean(post-shift weights))
    // Then p_inject = 1 - exp(log_w_fast - log_w_slow) (= 1 - w_fast/w_slow).
    {
      // Clamp the post-shift mean above 0 so log(·) never returns -inf.
      // This can happen if every particle's likelihood underflows to 0.
      const double mean_w = std::max(weights_.mean(), 1e-30);
      const double log_w_avg = max_log_w + std::log(mean_w);
      if (alpha_slow_ > 0.0) {
        log_w_slow_ = (!log_ema_init_) ? log_w_avg
                       : log_w_slow_ + alpha_slow_ * (log_w_avg - log_w_slow_);
      }
      if (alpha_fast_ > 0.0) {
        log_w_fast_ = (!log_ema_init_) ? log_w_avg
                       : log_w_fast_ + alpha_fast_ * (log_w_avg - log_w_fast_);
      }
      log_ema_init_ = true;
    }

    weights_ /= weights_.sum();

    // Save highest-weight particle for TF broadcast (avoids mean collapse
    // when 4 symmetric clusters are equally weighted).
    int best_idx;
    weights_.maxCoeff(&best_idx);
    best_particle_ = particles_.col(best_idx);
  }

  /**
   * Systematic resampling + roughening jitter.
   */
  void resample()
  {
    // Build cumulative weight distribution for systematic resampling.
    Eigen::VectorXd cumsum(N_);
    cumsum(0) = weights_(0);
    for (int i = 1; i < N_; ++i) cumsum(i) = cumsum(i - 1) + weights_(i);
    cumsum(N_ - 1) = 1.0;

    // Augmented MCL injection probability:
    //   p_inject = max(0, 1 - w_fast/w_slow)
    // Both EMAs are tracked in log-space to avoid over/underflow on the
    // unnormalized particle likelihoods. The ratio w_fast/w_slow becomes
    // exp(log_fast - log_slow); when fit suddenly drops, log_fast drops
    // below log_slow → ratio < 1 → injection probability > 0.
    double p_inject = 0.0;
    if (alpha_slow_ > 0.0 && log_ema_init_) {
      p_inject = std::max(0.0, 1.0 - std::exp(log_w_fast_ - log_w_slow_));
    }

    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_real_distribution<double> u_step(0.0, 1.0 / N_);
    const double u0 = u_step(rng_);

    Eigen::MatrixXd new_p(3, N_);
    int j = 0;
    int n_injected = 0;
    for (int i = 0; i < N_; ++i) {
      if (!free_cells_.empty() && u01(rng_) < p_inject) {
        auto [x, y, th] = sample_free_pose();
        new_p(0, i) = x;
        new_p(1, i) = y;
        new_p(2, i) = th;
        ++n_injected;
      } else {
        const double threshold = u0 + static_cast<double>(i) / N_;
        while (cumsum(j) < threshold && j < N_ - 1) ++j;
        new_p.col(i) = particles_.col(j);
      }
    }
    particles_ = std::move(new_p);

    // Roughening jitter — applied to all particles (injected ones get an
    // extra dose of noise; harmless because they're random anyway).
    std::normal_distribution<double> nxy(0.0, roughening_);
    std::normal_distribution<double> nth(0.0, roughening_ * 0.5);
    for (int i = 0; i < N_; ++i) {
      particles_(0, i) += nxy(rng_);
      particles_(1, i) += nxy(rng_);
      particles_(2, i)  = wrap_angle(particles_(2, i) + nth(rng_));
    }

    // Backwards-compat constant baseline: if recovery_fraction_ > 0, force
    // at least that fraction of free-space injections regardless of the
    // augmented MCL signal. Set to 0 to use augmented MCL alone (recommended).
    if (!free_cells_.empty() && recovery_fraction_ > 0.0) {
      int K = static_cast<int>(std::round(recovery_fraction_ * N_));
      for (int i = N_ - K; i < N_; ++i) {
        auto [x, y, th] = sample_free_pose();
        particles_(0, i) = x;
        particles_(1, i) = y;
        particles_(2, i) = th;
      }
    }

    weights_.setConstant(1.0 / N_);

    // After significant injection, reset the EMAs so they re-learn the
    // likelihood baseline (otherwise w_slow/w_fast would oscillate).
    if (n_injected > 0) {
      RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
        "[augmented-mcl] divergence — injected %d/%d particles "
        "(p=%.3f, log_slow=%.2f, log_fast=%.2f)",
        n_injected, N_, p_inject, log_w_slow_, log_w_fast_);
      // Reset EMAs so they re-learn the new baseline (PR ch.8).
      log_ema_init_ = false;
      log_w_slow_ = 0.0;
      log_w_fast_ = 0.0;
    }
  }

  // ── Distance transform ───────────────────────────────────────────────────────

  /**
   * Multi-source Dijkstra from every occupied cell.
   * Produces the Euclidean distance (in metres) to the nearest obstacle for
   * every grid cell, capped at max_occ_dist_ for efficiency.
   */
  void build_distance_transform()
  {
    const int   W   = map_width_, H = map_height_;
    const float d1  = map_res_;                            // cardinal step
    const float d2  = map_res_ * static_cast<float>(M_SQRT2);  // diagonal step

    const int   dr[8] = {-1,-1,-1, 0, 0, 1, 1, 1};
    const int   dc[8] = {-1, 0, 1,-1, 1,-1, 0, 1};
    const float dd[8] = {d2, d1, d2, d1, d1, d2, d1, d2};

    dist_transform_.assign(W * H, std::numeric_limits<float>::max());

    using Entry = std::pair<float, int>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> pq;

    for (int i = 0; i < H * W; ++i) {
      if (map_data_[i] == 100) {   // occupied
        dist_transform_[i] = 0.0f;
        pq.push({0.0f, i});
      }
    }

    while (!pq.empty()) {
      auto [d, idx] = pq.top(); pq.pop();
      if (d > dist_transform_[idx]) continue;   // stale entry

      const int r = idx / W, c = idx % W;
      for (int k = 0; k < 8; ++k) {
        const int nr = r + dr[k], nc = c + dc[k];
        if (nr < 0 || nr >= H || nc < 0 || nc >= W) continue;
        const float nd = d + dd[k];
        if (nd >= max_occ_dist_) continue;
        const int nidx = nr * W + nc;
        if (nd < dist_transform_[nidx]) {
          dist_transform_[nidx] = nd;
          pq.push({nd, nidx});
        }
      }
    }

    // Cells beyond max_occ_dist cap — treat as max distance
    for (auto & v : dist_transform_) {
      if (v == std::numeric_limits<float>::max()) v = max_occ_dist_;
    }
  }

  /**
   * Look up distance-to-nearest-obstacle for a world-frame point (wx, wy).
   * Returns max_occ_dist_ for points outside the map.
   */
  float lookup_dist(double wx, double wy) const
  {
    const int c = static_cast<int>(std::floor((wx - map_ox_) / map_res_));
    const int r = static_cast<int>(std::floor((wy - map_oy_) / map_res_));
    if (c < 0 || c >= map_width_ || r < 0 || r >= map_height_)
      return max_occ_dist_;
    return dist_transform_[r * map_width_ + c];
  }

  // ── Helpers ─────────────────────────────────────────────────────────────────

  /** Sample a random pose (x, y, θ) uniformly from the map's free cells. */
  std::tuple<double, double, double> sample_free_pose()
  {
    // Distributions are member variables — no per-call construction overhead.
    // cell_dist_ is rebuilt in map_cb whenever free_cells_ changes.
    int idx = free_cells_[cell_dist_(rng_)];
    int r   = idx / map_width_;
    int c   = idx % map_width_;
    double x = map_ox_ + c * map_res_ + jitter_dist_(rng_);
    double y = map_oy_ + r * map_res_ + jitter_dist_(rng_);
    return {x, y, uth_dist_(rng_)};
  }

  /**
   * Local-mode pose estimate: weighted mean over particles within a radius
   * of best_particle_. This is robust to multimodality — the global
   * weighted mean collapses to the centroid between clusters (often (0,0)
   * in symmetric envs) even when one cluster is dominant. The local mode
   * locks onto the dominant cluster.
   *
   * Falls back to best_particle_ if no particles are within the radius
   * (shouldn't happen, but defensive).
   */
  Eigen::Vector3d best_estimate() const
  {
    constexpr double LOCAL_R = 0.5;        // [m]  cluster gathering radius
    const double r2 = LOCAL_R * LOCAL_R;
    const double bx = best_particle_(0);
    const double by = best_particle_(1);

    double sum_w = 0.0;
    double sx = 0.0, sy = 0.0, ss = 0.0, sc = 0.0;
    for (int i = 0; i < N_; ++i) {
      const double dx = particles_(0, i) - bx;
      const double dy = particles_(1, i) - by;
      if (dx * dx + dy * dy > r2) continue;
      const double w = weights_(i);
      sum_w += w;
      sx += w * particles_(0, i);
      sy += w * particles_(1, i);
      ss += w * std::sin(particles_(2, i));
      sc += w * std::cos(particles_(2, i));
    }
    if (sum_w < 1e-9) return best_particle_;
    return {sx / sum_w, sy / sum_w, std::atan2(ss, sc)};
  }

  void publish_identity_map_odom()
  {
    geometry_msgs::msg::TransformStamped t;
    t.header.stamp    = now();
    t.header.frame_id = "map";
    t.child_frame_id  = "odom";
    t.transform.rotation.w = 1.0;
    tf_broadcaster_->sendTransform(t);
  }

  // ── Publishers ───────────────────────────────────────────────────────────────

  void publish_estimate()
  {
    // Local-mode estimate (weighted mean over particles within LOCAL_R of the
    // best particle) — robust to multimodality. The same pose is used for
    // both /pf/pose AND map→odom TF, so RViz visualization stays consistent
    // (lidar scan, robot model, and pose arrow all coincide).
    const Eigen::Vector3d est = best_estimate();
    pose_for_tf_ = est;

    geometry_msgs::msg::PoseWithCovarianceStamped msg;
    msg.header.stamp    = now();
    msg.header.frame_id = "map";
    msg.pose.pose.position.x    = est(0);
    msg.pose.pose.position.y    = est(1);
    msg.pose.pose.orientation.z = std::sin(est(2) * 0.5);
    msg.pose.pose.orientation.w = std::cos(est(2) * 0.5);
    pose_pub_->publish(msg);

    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
      "PF estimate  x=%.3f  y=%.3f  θ=%.1f°  |  best_particle  x=%.3f  y=%.3f",
      est(0), est(1), est(2) * 180.0 / M_PI, best_particle_(0), best_particle_(1));

    broadcast_map_odom(est);   // TF uses the same pose as /pf/pose
  }

  void broadcast_map_odom(const Eigen::Vector3d & est)
  {
    if (!odom_init_) return;
    double dth = wrap_angle(est(2) - odom_yaw_);
    double c   = std::cos(dth), s = std::sin(dth);
    double tx  = est(0) - (c * odom_x_ - s * odom_y_);
    double ty  = est(1) - (s * odom_x_ + c * odom_y_);

    geometry_msgs::msg::TransformStamped tf;
    tf.header.stamp    = now();
    tf.header.frame_id = "map";
    tf.child_frame_id  = "odom";
    tf.transform.translation.x = tx;
    tf.transform.translation.y = ty;
    tf.transform.rotation.z = std::sin(dth * 0.5);
    tf.transform.rotation.w = std::cos(dth * 0.5);
    tf_broadcaster_->sendTransform(tf);
  }

  void publish_particles()
  {
    int step = std::max(1, N_ / max_pub_);

    geometry_msgs::msg::PoseArray msg;
    msg.header.stamp    = now();
    msg.header.frame_id = "map";

    for (int i = 0; i < N_; i += step) {
      geometry_msgs::msg::Pose p;
      p.position.x    = particles_(0, i);
      p.position.y    = particles_(1, i);
      double th       = particles_(2, i);
      p.orientation.z = std::sin(th * 0.5);
      p.orientation.w = std::cos(th * 0.5);
      msg.poses.push_back(p);
    }

    parts_pub_->publish(msg);
  }

  // ── Member variables ─────────────────────────────────────────────────────────

  // Particle filter state
  int             N_{0};
  Eigen::MatrixXd particles_;   // 3 × N  (x, y, θ)
  Eigen::VectorXd weights_;     // N

  // Sensor model
  double lk_sigma_{0.2};
  int    scan_subsample_{10};

  // Motion noise — sig_xy_ / sig_th_ are unused by the new motion model
  // (kept for backwards compat with launches that still set those params).
  // roughening_ is still used in resample().
  double sig_xy_{0.02}, sig_th_{0.01}, roughening_{0.01};

  // Odometry-proportional motion model (AMCL alphas)
  double alpha1_{0.2}, alpha2_{0.2}, alpha3_{0.2}, alpha4_{0.2};

  // Update gating — skip measurement_update / resample until accumulated
  // motion since the last update crosses these thresholds.
  double update_min_d_{0.25};   // [m]
  double update_min_a_{0.2};    // [rad]
  double acc_d_{0.0};           // accumulated translation since last update
  double acc_a_{0.0};           // accumulated |Δθ|         since last update

  // Initial pose (Gaussian seed at startup + /initialpose support)
  bool   set_initial_pose_{false};
  double init_x_{0.0}, init_y_{0.0}, init_yaw_{0.0};
  double init_cov_xx_{0.25}, init_cov_yy_{0.25}, init_cov_aa_{0.0685};

  // Augmented MCL — slow / fast EMAs of log-mean unnormalized particle
  // likelihood. Tracked in log-space to avoid over/underflow on the raw
  // weights. Injection probability = max(0, 1 - exp(log_fast - log_slow)).
  // When fit suddenly drops (kidnap or scan-mismatch), log_fast drops
  // below log_slow → ratio < 1 → injection fires.
  double alpha_slow_{0.001};
  double alpha_fast_{0.1};
  double log_w_slow_{0.0};
  double log_w_fast_{0.0};
  bool   log_ema_init_{false};

  // Occupancy map + distance transform
  bool                  map_received_{false};
  int                   map_width_{0}, map_height_{0};
  float                 map_res_{0.05f};
  double                map_ox_{0}, map_oy_{0};
  std::vector<int8_t>   map_data_;
  std::vector<float>    dist_transform_;
  float                 max_occ_dist_{2.0f};
  size_t                map_hash_{0};   // skip rebuild on identical republished /map
  std::vector<int>      free_cells_;       // flat indices of free cells
  double                recovery_fraction_{0.05};

  // Measurement update scratch — preallocated to avoid per-scan heap churn
  Eigen::VectorXd          log_w_;          // N  (reused each scan)
  std::vector<double>      beam_angles_;    // valid beam angles this scan
  std::vector<double>      beam_ranges_;    // valid beam ranges this scan

  // Best (highest-weight) particle — saved after each measurement update.
  // Used as the *seed* for the local-mode pose estimate.
  Eigen::Vector3d          best_particle_{0.0, 0.0, 0.0};

  // Latest pose used for /pf/pose AND map→odom TF (kept consistent so the
  // RViz pose arrow, lidar visualization, and robot model all coincide).
  // Updated by publish_estimate() after every measurement update; re-broadcast
  // by odom_cb at ~50 Hz so TF stays fresh between measurement updates.
  Eigen::Vector3d          pose_for_tf_{0.0, 0.0, 0.0};

  // Distributions — constructed once, reused across all sampling calls
  std::uniform_int_distribution<int>    cell_dist_;   // rebuilt after map arrives
  std::uniform_real_distribution<double> uth_dist_{-M_PI, M_PI};
  std::uniform_real_distribution<double> jitter_dist_;  // set in map_cb

  // Odometry bookkeeping
  bool   odom_init_{false};
  double odom_x_{0}, odom_y_{0}, odom_yaw_{0};

  int max_pub_{500};

  std::mt19937 rng_;

  // ROS2 handles
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr       odom_sub_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr   scan_sub_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr  map_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr initialpose_sub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr                 parts_pub_;
  rclcpp::Publisher<sensor_msgs::msg::LaserScan>::SharedPtr                   scan_restamped_pub_;
  std::unique_ptr<tf2_ros::TransformBroadcaster>       tf_broadcaster_;
  std::unique_ptr<tf2_ros::StaticTransformBroadcaster> static_tf_broadcaster_;
  rclcpp::TimerBase::SharedPtr                         map_odom_timer_;

  // Adaptive Map Maintenance — null when enable_adaptive_map=false (default)
  std::unique_ptr<localizer::AdaptiveMapMaintainer>    adaptive_;
};

// ─────────────────────────────────────────────────────────────────────────────

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ParticleFilterNode>());
  rclcpp::shutdown();
  return 0;
}
