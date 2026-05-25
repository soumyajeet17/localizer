/**
 * particle_filter_apf_node.cpp
 * ────────────────────────────────────────────────────────────────────────────
 * Auxiliary Particle Filter (APF) localisation using the likelihood field
 * sensor model.
 *
 * vs. the standard PF (particle_filter_node.cpp):
 *   Standard PF (prior proposal):
 *     1. Spread particles with motion noise  (blind to scan)
 *     2. Weight by scan likelihood
 *     3. Resample
 *     → Most particles wasted in low-likelihood zones after spreading.
 *
 *   APF (scan-informed proposal):
 *     1. Score each particle at its PREDICTED position (mean motion, no noise)
 *        → first-stage weights λ_i
 *     2. First resample using λ  — kill low-likelihood ancestors early
 *     3. Apply full motion noise to surviving particles
 *     4. Score exact positions  → exact weights w_i
 *     5. Correction weights  w_i / λ_{ancestor_i}  (removes the bias
 *        introduced by sampling with the preview weights)
 *     6. Second systematic resample with correction weights
 *
 * Benefits for the symmetric 4-room environment:
 *   - Particles concentrate in rooms that actually match the scan.
 *   - Far fewer particles needed for the same quality — 4× improvement typical.
 *   - Faster convergence once the robot enters Room 1 and sees the landmark.
 *
 * SUBSCRIPTIONS / PUBLICATIONS / PARAMETERS: identical to particle_filter_node
 * (drop-in replacement — just launch localize_apf.launch.py instead).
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

class APFNode : public rclcpp::Node
{
public:
  explicit APFNode(const rclcpp::NodeOptions & options = rclcpp::NodeOptions())
  : Node("particle_filter_apf", options), rng_(std::random_device{}())
  {
    // ── Declare parameters (same set as particle_filter_node) ───────────────
    declare_parameter("num_particles",      3000);
    declare_parameter("map_x_min",         -4.5);
    declare_parameter("map_x_max",          4.5);
    declare_parameter("map_y_min",         -3.5);
    declare_parameter("map_y_max",          3.5);
    declare_parameter("likelihood_sigma",   0.2);
    declare_parameter("scan_subsample",     10);
    declare_parameter("max_occ_dist",       2.0);
    declare_parameter("motion_noise_xy",    0.02);
    declare_parameter("motion_noise_theta", 0.01);
    declare_parameter("roughening_noise",   0.01);
    declare_parameter("recovery_fraction",  0.05);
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
    roughening_      = get_parameter("roughening_noise").as_double();
    recovery_fraction_ = get_parameter("recovery_fraction").as_double();
    max_pub_         = get_parameter("max_particles_pub").as_int();

    sigma2_          = lk_sigma_ * lk_sigma_;

    // Placeholder initialisation — replaced once /map arrives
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

    // ── ROS2 I/O ────────────────────────────────────────────────────────────
    auto sensor_qos = rclcpp::SensorDataQoS();

    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      "/odom", sensor_qos,
      std::bind(&APFNode::odom_cb, this, std::placeholders::_1));

    scan_sub_ = create_subscription<sensor_msgs::msg::LaserScan>(
      "/scan", sensor_qos,
      std::bind(&APFNode::scan_cb, this, std::placeholders::_1));

    rclcpp::QoS map_qos(1);
    map_qos.transient_local().reliable();
    map_sub_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
      "/map", map_qos,
      std::bind(&APFNode::map_cb, this, std::placeholders::_1));

    pose_pub_  = create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>(
      "/pf/pose", 10);
    parts_pub_ = create_publisher<geometry_msgs::msg::PoseArray>(
      "/pf/particles", 10);
    scan_restamped_pub_ = create_publisher<sensor_msgs::msg::LaserScan>(
      "/scan_map", 10);

    tf_broadcaster_        = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
    static_tf_broadcaster_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(*this);

    // Static TF: base_footprint → base_scan (TurtleBot3 burger)
    geometry_msgs::msg::TransformStamped static_tf;
    static_tf.header.stamp    = now();
    static_tf.header.frame_id = "base_footprint";
    static_tf.child_frame_id  = "base_scan";
    static_tf.transform.translation.x = -0.032;
    static_tf.transform.translation.z =  0.172;
    static_tf.transform.rotation.w = 1.0;
    static_tf_broadcaster_->sendTransform(static_tf);

    // Initial identity map→odom TF until first APF cycle completes
    publish_identity_map_odom();
    map_odom_timer_ = create_wall_timer(
      std::chrono::seconds(1),
      [this]() {
        if (!odom_init_) publish_identity_map_odom();
        else map_odom_timer_->cancel();
      });

    RCLCPP_INFO(get_logger(),
      "APF ready  |  N=%d  σ=%.2f m  subsample=%d  waiting for /map…",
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
    map_data_   = msg->data;

    build_distance_transform();

    free_cells_.clear();
    for (int i = 0; i < map_width_ * map_height_; ++i)
      if (map_data_[i] == 0) free_cells_.push_back(i);

    cell_dist_   = std::uniform_int_distribution<int>(0, static_cast<int>(free_cells_.size()) - 1);
    jitter_dist_ = std::uniform_real_distribution<double>(0.0, map_res_);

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

  /**
   * odom_cb: accumulates motion delta for the next APF cycle.
   *
   * Key difference from standard PF:
   *   Standard PF calls motion_update() here (spreads particles immediately).
   *   APF defers motion until the scan arrives — the scan informs *which*
   *   particles deserve to be propagated (first-stage resample), so we must
   *   not spread particles before we have the scan.
   *
   *   We still broadcast the TF here for smooth RViz rendering.
   */
  void odom_cb(const nav_msgs::msg::Odometry::SharedPtr msg)
  {
    double x   = msg->pose.pose.position.x;
    double y   = msg->pose.pose.position.y;
    double yaw = quat_to_yaw(msg->pose.pose.orientation);

    // odom → base_footprint TF (always)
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

    // Accumulate — APF consumes these on next scan
    pending_dx_  += dx;
    pending_dy_  += dy;
    pending_dth_ += dth;

    broadcast_map_odom(best_particle_);
  }

  void scan_cb(const sensor_msgs::msg::LaserScan::SharedPtr msg)
  {
    auto restamped = *msg;
    restamped.header.stamp = now();
    scan_restamped_pub_->publish(restamped);

    if (!odom_init_ || !map_received_) return;

    apf_update(*msg);
    publish_estimate();
    publish_particles();
  }

  // ── APF core ─────────────────────────────────────────────────────────────────

  /**
   * Full Auxiliary Particle Filter cycle triggered by each scan.
   *
   * Algorithm (Liu & Chen 1998 / Pitt & Shephard 1999):
   *
   *   Let  x_{t-1}^i  = current particles (before motion)
   *        u_t         = accumulated odometry delta  (pending_dx/dy/dth)
   *        z_t         = current scan
   *
   *   Step 1 — Preview likelihood at predicted positions (mean motion, no noise):
   *       x̂^i = f(x_{t-1}^i, u_t)         (deterministic prediction)
   *       λ_i  = p(z_t | x̂^i)             (likelihood field score)
   *
   *   Step 2 — First systematic resample with λ → select N ancestors k_1..k_N
   *       Concentrates sampling effort on promising particles.
   *
   *   Step 3 — Motion propagation (add noise):
   *       x_t^i ~ p(x_t | x_{t-1}^{k_i}, u_t)
   *
   *   Step 4 — Exact likelihood at propagated positions:
   *       w_i = p(z_t | x_t^i)
   *
   *   Step 5 — Importance correction (removes first-stage bias):
   *       w_corr_i = w_i / λ_{k_i}
   *       (log form: log_w_i - log_λ_{k_i}, shifted for numerical stability)
   *
   *   Step 6 — Second systematic resample with w_corr → final particle set
   *
   *   Step 7 — Random recovery injection (kidnapping / deprivation guard)
   */
  void apf_update(const sensor_msgs::msg::LaserScan & scan)
  {
    prepare_beams(scan);

    if (beam_angles_.empty()) return;   // no valid beams this cycle

    const double dx  = pending_dx_;
    const double dy  = pending_dy_;
    const double dth = pending_dth_;
    pending_dx_ = pending_dy_ = pending_dth_ = 0.0;

    // ── Step 1: Preview likelihood at predicted (noise-free) positions ────────
    Eigen::VectorXd log_preview(N_);
    for (int i = 0; i < N_; ++i) {
      double px  = particles_(0, i) + dx;
      double py  = particles_(1, i) + dy;
      double pth = wrap_angle(particles_(2, i) + dth);
      log_preview(i) = compute_log_likelihood(px, py, pth);
    }

    // Normalise preview weights in log-space
    double lp_max = log_preview.maxCoeff();
    Eigen::VectorXd preview_w = (log_preview.array() - lp_max).exp();
    preview_w /= preview_w.sum();

    // ── Step 2: First systematic resample using preview weights ───────────────
    std::vector<int> ancestors = systematic_resample(preview_w);

    // ── Step 3: Propagate selected particles with motion noise ────────────────
    Eigen::MatrixXd propagated(3, N_);
    Eigen::VectorXd log_preview_ancestors(N_);

    std::normal_distribution<double> nxy(0.0, sig_xy_);
    std::normal_distribution<double> nth(0.0, sig_th_);

    for (int i = 0; i < N_; ++i) {
      int k = ancestors[i];
      propagated(0, i) = particles_(0, k) + dx  + nxy(rng_);
      propagated(1, i) = particles_(1, k) + dy  + nxy(rng_);
      propagated(2, i) = wrap_angle(particles_(2, k) + dth + nth(rng_));
      log_preview_ancestors(i) = log_preview(k);
    }
    particles_ = std::move(propagated);

    // ── Step 4: Exact likelihood at propagated positions ─────────────────────
    Eigen::VectorXd log_exact(N_);
    for (int i = 0; i < N_; ++i)
      log_exact(i) = compute_log_likelihood(particles_(0, i), particles_(1, i), particles_(2, i));

    // ── Step 5: Importance correction  w_corr = exact / preview_ancestor ─────
    //   Clamp log_preview_ancestors to avoid -inf blowing up the ratio.
    const double LOG_MIN = -200.0;
    Eigen::VectorXd log_corr(N_);
    for (int i = 0; i < N_; ++i) {
      double lp = std::max(log_preview_ancestors(i), LOG_MIN);
      log_corr(i) = log_exact(i) - lp;
    }

    double lc_max = log_corr.maxCoeff();
    weights_ = (log_corr.array() - lc_max).exp();
    weights_ /= weights_.sum();

    // Update best_particle_ with hysteresis — only switch to a new candidate
    // if its weight exceeds the current best's weight by a margin.
    // Without hysteresis, equal-weight clusters cause best_particle_ to jump
    // between rooms every scan cycle, making the map→odom TF unstable.
    int best_idx;
    double best_w = weights_.maxCoeff(&best_idx);
    double current_best_w = 0.0;
    {
      double min_dist = std::numeric_limits<double>::max();
      for (int i = 0; i < N_; ++i) {
        double dx = particles_(0, i) - best_particle_(0);
        double dy = particles_(1, i) - best_particle_(1);
        double d  = dx * dx + dy * dy;
        if (d < min_dist) { min_dist = d; current_best_w = weights_(i); }
      }
    }
    if (best_w > 2.0 * current_best_w || current_best_w < 1.5 / N_) {
      best_particle_ = particles_.col(best_idx);
    }

    // ── Step 6: Second systematic resample with correction weights ────────────
    std::vector<int> idx = systematic_resample(weights_);

    Eigen::MatrixXd new_p(3, N_);
    for (int i = 0; i < N_; ++i) new_p.col(i) = particles_.col(idx[i]);
    particles_ = std::move(new_p);

    // Roughening jitter
    std::normal_distribution<double> rxy(0.0, roughening_);
    std::normal_distribution<double> rth(0.0, roughening_ * 0.5);
    for (int i = 0; i < N_; ++i) {
      particles_(0, i) += rxy(rng_);
      particles_(1, i) += rxy(rng_);
      particles_(2, i)  = wrap_angle(particles_(2, i) + rth(rng_));
    }

    // ── Step 7: Recovery injection ────────────────────────────────────────────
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

  // ── Helpers ──────────────────────────────────────────────────────────────────

  void prepare_beams(const sensor_msgs::msg::LaserScan & scan)
  {
    beam_angles_.clear();
    beam_ranges_.clear();
    const int n_beams = static_cast<int>(scan.ranges.size());
    for (int b = 0; b < n_beams; b += scan_subsample_) {
      const float r = scan.ranges[b];
      if (!std::isfinite(r) || r < scan.range_min || r > scan.range_max) continue;
      beam_angles_.push_back(scan.angle_min + b * scan.angle_increment);
      beam_ranges_.push_back(static_cast<double>(r));
    }
  }

  double compute_log_likelihood(double px, double py, double pth) const
  {
    const double cpth = std::cos(pth);
    const double spth = std::sin(pth);
    double log_w = 0.0;
    for (int k = 0; k < static_cast<int>(beam_angles_.size()); ++k) {
      const double ca = std::cos(beam_angles_[k]);
      const double sa = std::sin(beam_angles_[k]);
      const double ex = px + beam_ranges_[k] * (cpth * ca - spth * sa);
      const double ey = py + beam_ranges_[k] * (spth * ca + cpth * sa);
      const double d  = lookup_dist(ex, ey);
      log_w += -0.5 * d * d / sigma2_;
    }
    return log_w;
  }

  std::vector<int> systematic_resample(const Eigen::VectorXd & w)
  {
    const int M = static_cast<int>(w.size());
    Eigen::VectorXd cumsum(M);
    cumsum(0) = w(0);
    for (int i = 1; i < M; ++i) cumsum(i) = cumsum(i - 1) + w(i);
    cumsum(M - 1) = 1.0;

    std::uniform_real_distribution<double> u(0.0, 1.0 / M);
    double u0 = u(rng_);

    std::vector<int> idx(M);
    int j = 0;
    for (int i = 0; i < M; ++i) {
      double threshold = u0 + static_cast<double>(i) / M;
      while (cumsum(j) < threshold && j < M - 1) ++j;
      idx[i] = j;
    }
    return idx;
  }

  // ── Distance transform ───────────────────────────────────────────────────────

  void build_distance_transform()
  {
    const int   W  = map_width_, H = map_height_;
    const float d1 = map_res_;
    const float d2 = map_res_ * static_cast<float>(M_SQRT2);

    const int   dr[8] = {-1,-1,-1, 0, 0, 1, 1, 1};
    const int   dc[8] = {-1, 0, 1,-1, 1,-1, 0, 1};
    const float dd[8] = {d2, d1, d2, d1, d1, d2, d1, d2};

    dist_transform_.assign(W * H, std::numeric_limits<float>::max());

    using Entry = std::pair<float, int>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> pq;

    for (int i = 0; i < H * W; ++i) {
      if (map_data_[i] == 100) {
        dist_transform_[i] = 0.0f;
        pq.push({0.0f, i});
      }
    }

    while (!pq.empty()) {
      auto [d, idx] = pq.top(); pq.pop();
      if (d > dist_transform_[idx]) continue;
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
    for (auto & v : dist_transform_)
      if (v == std::numeric_limits<float>::max()) v = max_occ_dist_;
  }

  float lookup_dist(double wx, double wy) const
  {
    const int c = static_cast<int>(std::floor((wx - map_ox_) / map_res_));
    const int r = static_cast<int>(std::floor((wy - map_oy_) / map_res_));
    if (c < 0 || c >= map_width_ || r < 0 || r >= map_height_)
      return max_occ_dist_;
    return dist_transform_[r * map_width_ + c];
  }

  std::tuple<double, double, double> sample_free_pose()
  {
    int idx = free_cells_[cell_dist_(rng_)];
    int r   = idx / map_width_;
    int c   = idx % map_width_;
    double x = map_ox_ + c * map_res_ + jitter_dist_(rng_);
    double y = map_oy_ + r * map_res_ + jitter_dist_(rng_);
    return {x, y, uth_dist_(rng_)};
  }

  // ── Estimate + TF ────────────────────────────────────────────────────────────

  Eigen::Vector3d weighted_mean() const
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

  void publish_estimate()
  {
    const Eigen::Vector3d est = weighted_mean();

    geometry_msgs::msg::PoseWithCovarianceStamped msg;
    msg.header.stamp    = now();
    msg.header.frame_id = "map";
    msg.pose.pose.position.x    = est(0);
    msg.pose.pose.position.y    = est(1);
    msg.pose.pose.orientation.z = std::sin(est(2) * 0.5);
    msg.pose.pose.orientation.w = std::cos(est(2) * 0.5);
    pose_pub_->publish(msg);

    RCLCPP_INFO(get_logger(),
      "APF estimate  x=%.3f  y=%.3f  θ=%.1f°  |  best  x=%.3f  y=%.3f",
      est(0), est(1), est(2) * 180.0 / M_PI, best_particle_(0), best_particle_(1));

    broadcast_map_odom(best_particle_);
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

  int             N_{0};
  Eigen::MatrixXd particles_;
  Eigen::VectorXd weights_;

  double lk_sigma_{0.2};
  double sigma2_{0.04};
  int    scan_subsample_{10};

  double sig_xy_{0.02}, sig_th_{0.01}, roughening_{0.01};
  double recovery_fraction_{0.05};

  double pending_dx_{0.0}, pending_dy_{0.0}, pending_dth_{0.0};
  Eigen::Vector3d best_particle_{0.0, 0.0, 0.0};

  bool                  map_received_{false};
  int                   map_width_{0}, map_height_{0};
  float                 map_res_{0.05f};
  double                map_ox_{0}, map_oy_{0};
  std::vector<int8_t>   map_data_;
  std::vector<float>    dist_transform_;
  float                 max_occ_dist_{2.0f};
  std::vector<int>      free_cells_;

  std::vector<double>   beam_angles_;
  std::vector<double>   beam_ranges_;

  std::uniform_int_distribution<int>    cell_dist_;
  std::uniform_real_distribution<double> uth_dist_{-M_PI, M_PI};
  std::uniform_real_distribution<double> jitter_dist_;

  bool   odom_init_{false};
  double odom_x_{0}, odom_y_{0}, odom_yaw_{0};

  int max_pub_{500};
  std::mt19937 rng_;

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
  rclcpp::spin(std::make_shared<APFNode>());
  rclcpp::shutdown();
  return 0;
}
