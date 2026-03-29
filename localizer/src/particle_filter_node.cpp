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
#include <numeric>
#include <queue>
#include <random>
#include <vector>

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
    roughening_       = get_parameter("roughening_noise").as_double();
    recovery_fraction_= get_parameter("recovery_fraction").as_double();
    max_pub_          = get_parameter("max_particles_pub").as_int();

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
  }

private:
  // ── Callbacks ───────────────────────────────────────────────────────────────

  void map_cb(const nav_msgs::msg::OccupancyGrid::SharedPtr msg)
  {
    map_width_  = static_cast<int>(msg->info.width);
    map_height_ = static_cast<int>(msg->info.height);
    map_res_    = msg->info.resolution;
    map_ox_     = msg->info.origin.position.x;
    map_oy_     = msg->info.origin.position.y;
    map_data_   = msg->data;   // copy: int8, 0=free 100=occ -1=unknown

    build_distance_transform();

    // Collect indices of all free cells for free-space sampling
    free_cells_.clear();
    for (int i = 0; i < map_width_ * map_height_; ++i) {
      if (map_data_[i] == 0) free_cells_.push_back(i);
    }

    // Rebuild sampling distributions now that free_cells_ is populated
    cell_dist_   = std::uniform_int_distribution<int>(0, static_cast<int>(free_cells_.size()) - 1);
    jitter_dist_ = std::uniform_real_distribution<double>(0.0, map_res_);

    // Reinitialise particle cloud from free cells only
    for (int i = 0; i < N_; ++i) {
      auto [x, y, th] = sample_free_pose();
      particles_(0, i) = x;
      particles_(1, i) = y;
      particles_(2, i) = th;
    }
    weights_.setConstant(1.0 / N_);

    map_received_ = true;
    RCLCPP_INFO(get_logger(),
      "/map received (%d×%d @ %.3f m/px)  free cells: %zu  particles reinitialised.",
      map_width_, map_height_, map_res_, free_cells_.size());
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

    odom_x_ = x;  odom_y_ = y;  odom_yaw_ = yaw;

    broadcast_map_odom(best_particle_);

    if (std::abs(dx) < 1e-4 && std::abs(dy) < 1e-4 && std::abs(dth) < 1e-4) return;

    motion_update(dx, dy, dth);
    publish_particles();
  }

  void scan_cb(const sensor_msgs::msg::LaserScan::SharedPtr msg)
  {
    // Re-stamp with wall time so RViz TF lookup works (Isaac Sim uses sim time)
    auto restamped = *msg;
    restamped.header.stamp = now();
    scan_restamped_pub_->publish(restamped);

    if (!odom_init_ || !map_received_) return;

    measurement_update(*msg);
    resample();
    publish_estimate();
    publish_particles();
  }

  // ── Particle filter core ────────────────────────────────────────────────────

  /**
   * Motion model: dx/dy are world-frame displacements from the odom pose
   * difference — applied directly without per-particle rotation.
   */
  void motion_update(double dx, double dy, double dth)
  {
    std::normal_distribution<double> nxy(0.0, sig_xy_);
    std::normal_distribution<double> nth(0.0, sig_th_);

    for (int i = 0; i < N_; ++i) {
      particles_(0, i) += dx  + nxy(rng_);
      particles_(1, i) += dy  + nxy(rng_);
      particles_(2, i)  = wrap_angle(particles_(2, i) + dth + nth(rng_));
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

    log_w_.array() -= log_w_.maxCoeff();   // numerical stability
    weights_ = log_w_.array().exp();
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
    Eigen::VectorXd cumsum(N_);
    cumsum(0) = weights_(0);
    for (int i = 1; i < N_; ++i) cumsum(i) = cumsum(i - 1) + weights_(i);
    cumsum(N_ - 1) = 1.0;

    std::uniform_real_distribution<double> u_dist(0.0, 1.0 / N_);
    double u0 = u_dist(rng_);

    std::vector<int> idx(N_);
    int j = 0;
    for (int i = 0; i < N_; ++i) {
      double threshold = u0 + static_cast<double>(i) / N_;
      while (cumsum(j) < threshold && j < N_ - 1) ++j;
      idx[i] = j;
    }

    Eigen::MatrixXd new_p(3, N_);
    for (int i = 0; i < N_; ++i) new_p.col(i) = particles_.col(idx[i]);
    particles_ = std::move(new_p);

    std::normal_distribution<double> nxy(0.0, roughening_);
    std::normal_distribution<double> nth(0.0, roughening_ * 0.5);
    for (int i = 0; i < N_; ++i) {
      particles_(0, i) += nxy(rng_);
      particles_(1, i) += nxy(rng_);
      particles_(2, i)  = wrap_angle(particles_(2, i) + nth(rng_));
    }

    // Random particle injection — replace the last K particles with fresh
    // free-space samples.  Keeps exploration alive and recovers from
    // particle deprivation (kidnapped-robot / wrong-convergence recovery).
    if (!free_cells_.empty()) {
      int K = static_cast<int>(std::round(recovery_fraction_ * N_));
      for (int i = N_ - K; i < N_; ++i) {
        auto [x, y, th]  = sample_free_pose();
        particles_(0, i) = x;
        particles_(1, i) = y;
        particles_(2, i) = th;
      }
    }

    weights_.setConstant(1.0 / N_);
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

  Eigen::Vector3d best_estimate() const
  {
    double ex = weights_.dot(particles_.row(0).transpose());
    double ey = weights_.dot(particles_.row(1).transpose());
    double es = weights_.dot(particles_.row(2).array().sin().matrix().transpose());
    double ec = weights_.dot(particles_.row(2).array().cos().matrix().transpose());
    return {ex, ey, std::atan2(es, ec)};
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
    const Eigen::Vector3d est = best_estimate();

    geometry_msgs::msg::PoseWithCovarianceStamped msg;
    msg.header.stamp    = now();
    msg.header.frame_id = "map";
    msg.pose.pose.position.x    = est(0);
    msg.pose.pose.position.y    = est(1);
    msg.pose.pose.orientation.z = std::sin(est(2) * 0.5);
    msg.pose.pose.orientation.w = std::cos(est(2) * 0.5);
    pose_pub_->publish(msg);

    RCLCPP_INFO(get_logger(),
      "PF estimate  x=%.3f  y=%.3f  θ=%.1f°  |  best_particle  x=%.3f  y=%.3f",
      est(0), est(1), est(2) * 180.0 / M_PI, best_particle_(0), best_particle_(1));

    broadcast_map_odom(best_particle_);   // use best particle, not weighted mean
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

  // Motion noise
  double sig_xy_{0.02}, sig_th_{0.01}, roughening_{0.01};

  // Occupancy map + distance transform
  bool                  map_received_{false};
  int                   map_width_{0}, map_height_{0};
  float                 map_res_{0.05f};
  double                map_ox_{0}, map_oy_{0};
  std::vector<int8_t>   map_data_;
  std::vector<float>    dist_transform_;
  float                 max_occ_dist_{2.0f};
  std::vector<int>      free_cells_;       // flat indices of free cells
  double                recovery_fraction_{0.05};

  // Measurement update scratch — preallocated to avoid per-scan heap churn
  Eigen::VectorXd          log_w_;          // N  (reused each scan)
  std::vector<double>      beam_angles_;    // valid beam angles this scan
  std::vector<double>      beam_ranges_;    // valid beam ranges this scan

  // Best (highest-weight) particle — saved after each measurement update,
  // used for map→odom TF so the broadcast is always a real pose hypothesis
  // rather than the weighted mean (which collapses to (0,0) with 4 equal clusters).
  Eigen::Vector3d          best_particle_{0.0, 0.0, 0.0};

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
  rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr                 parts_pub_;
  rclcpp::Publisher<sensor_msgs::msg::LaserScan>::SharedPtr                   scan_restamped_pub_;
  std::unique_ptr<tf2_ros::TransformBroadcaster>       tf_broadcaster_;
  std::unique_ptr<tf2_ros::StaticTransformBroadcaster> static_tf_broadcaster_;
  rclcpp::TimerBase::SharedPtr                         map_odom_timer_;
};

// ─────────────────────────────────────────────────────────────────────────────

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ParticleFilterNode>());
  rclcpp::shutdown();
  return 0;
}
