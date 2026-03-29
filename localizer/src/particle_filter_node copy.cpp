/**
 * particle_filter_node.cpp
 * ────────────────────────────────────────────────────────────────────────────
 * ROS2 C++ Particle Filter localisation for TurtleBot3 in the symmetric
 * 4-room Isaac Sim environment.  Directly mirrors the MATLAB PF logic:
 *   • Range-only landmark measurements
 *   • Gaussian motion + sensor models
 *   • Systematic resampling
 *
 * SUBSCRIPTIONS
 *   /odom   (nav_msgs/Odometry)     – motion model (delta x/y/θ)
 *   /scan   (sensor_msgs/LaserScan) – measurement model (range to landmarks)
 *
 * PUBLICATIONS
 *   /pf/pose      (geometry_msgs/PoseWithCovarianceStamped) – best estimate
 *   /pf/particles (geometry_msgs/PoseArray)                  – particle cloud
 *
 * PARAMETERS  (all have sensible defaults matching the Isaac Sim environment)
 *   num_particles       int    3000
 *   map_x_min/max       double ±6.2
 *   map_y_min/max       double ±6.2
 *   landmark_x/y        double[] {1.8} / {1.8}    – blue pillar in Room 1
 *   sensor_noise_r      double 0.5
 *   motion_noise_xy     double 0.02
 *   motion_noise_theta  double 0.01
 *   roughening_noise    double 0.01
 *   max_particles_pub   int    500
 */

#include <rclcpp/rclcpp.hpp>
#include <nav_msgs/msg/odometry.hpp>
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
#include <optional>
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
    declare_parameter("map_x_min",         -6.2);
    declare_parameter("map_x_max",          6.2);
    declare_parameter("map_y_min",         -6.2);
    declare_parameter("map_y_max",          6.2);
    declare_parameter("landmark_x",        std::vector<double>{1.8});
    declare_parameter("landmark_y",        std::vector<double>{1.8});
    declare_parameter("sensor_noise_r",     0.5);
    declare_parameter("motion_noise_xy",    0.02);
    declare_parameter("motion_noise_theta", 0.01);
    declare_parameter("roughening_noise",   0.01);
    declare_parameter("max_particles_pub",  500);

    // ── Read parameters ─────────────────────────────────────────────────────
    N_           = get_parameter("num_particles").as_int();
    double x_min = get_parameter("map_x_min").as_double();
    double x_max = get_parameter("map_x_max").as_double();
    double y_min = get_parameter("map_y_min").as_double();
    double y_max = get_parameter("map_y_max").as_double();
    R_           = get_parameter("sensor_noise_r").as_double();
    sig_xy_      = get_parameter("motion_noise_xy").as_double();
    sig_th_      = get_parameter("motion_noise_theta").as_double();
    roughening_  = get_parameter("roughening_noise").as_double();
    max_pub_     = get_parameter("max_particles_pub").as_int();

    auto lm_x = get_parameter("landmark_x").as_double_array();
    auto lm_y = get_parameter("landmark_y").as_double_array();
    int  L    = static_cast<int>(lm_x.size());
    landmarks_.resize(L, 2);
    for (int i = 0; i < L; ++i) {
      landmarks_(i, 0) = lm_x[i];
      landmarks_(i, 1) = lm_y[i];
    }

    // ── Initialise particle cloud ────────────────────────────────────────────
    // particles_: 3 × N  (rows: x, y, theta)  — mirrors MATLAB rand init
    particles_.resize(3, N_);
    std::uniform_real_distribution<double> ux(x_min, x_max);
    std::uniform_real_distribution<double> uy(y_min, y_max);
    std::uniform_real_distribution<double> uth(-M_PI, M_PI);
    for (int i = 0; i < N_; ++i) {
      particles_(0, i) = ux(rng_);
      particles_(1, i) = uy(rng_);
      particles_(2, i) = uth(rng_);
    }
    weights_ = Eigen::VectorXd::Constant(N_, 1.0 / N_);

    // ── ROS2 I/O ────────────────────────────────────────────────────────────
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      "/odom", 10,
      std::bind(&ParticleFilterNode::odom_cb, this, std::placeholders::_1));

    scan_sub_ = create_subscription<sensor_msgs::msg::LaserScan>(
      "/scan", 10,
      std::bind(&ParticleFilterNode::scan_cb, this, std::placeholders::_1));

    pose_pub_ = create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>(
      "/pf/pose", 10);

    parts_pub_ = create_publisher<geometry_msgs::msg::PoseArray>(
      "/pf/particles", 10);

    tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
    static_tf_broadcaster_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(*this);

    // ── Static TF: base_footprint → base_scan (TurtleBot3 burger geometry) ────
    // Lidar sits at x=-0.032m, z=0.172m from base_footprint, no rotation.
    geometry_msgs::msg::TransformStamped static_tf;
    static_tf.header.stamp    = now();
    static_tf.header.frame_id = "base_footprint";
    static_tf.child_frame_id  = "base_scan";
    static_tf.transform.translation.x = -0.032;
    static_tf.transform.translation.y =  0.0;
    static_tf.transform.translation.z =  0.172;
    static_tf.transform.rotation.w = 1.0;
    static_tf_broadcaster_->sendTransform(static_tf);

    // ── Initial identity map → odom TF so RViz can resolve the map frame ────
    // The PF will overwrite this with the real estimate once scans arrive.
    geometry_msgs::msg::TransformStamped map_odom_tf;
    map_odom_tf.header.stamp    = now();
    map_odom_tf.header.frame_id = "map";
    map_odom_tf.child_frame_id  = "odom";
    map_odom_tf.transform.rotation.w = 1.0;
    tf_broadcaster_->sendTransform(map_odom_tf);

    // Re-publish it every second until the PF takes over (avoids TF expiry)
    map_odom_timer_ = create_wall_timer(
      std::chrono::seconds(1),
      [this]() {
        if (!odom_init_) {
          geometry_msgs::msg::TransformStamped t;
          t.header.stamp    = now();
          t.header.frame_id = "map";
          t.child_frame_id  = "odom";
          t.transform.rotation.w = 1.0;
          tf_broadcaster_->sendTransform(t);
        } else {
          // PF is running — cancel this timer
          map_odom_timer_->cancel();
        }
      });

    RCLCPP_INFO(get_logger(),
      "Particle Filter ready  |  N=%d  landmarks=%d", N_, L);
  }

private:
  // ── Callbacks ───────────────────────────────────────────────────────────────

  void odom_cb(const nav_msgs::msg::Odometry::SharedPtr msg)
  {
    double x   = msg->pose.pose.position.x;
    double y   = msg->pose.pose.position.y;
    double yaw = quat_to_yaw(msg->pose.pose.orientation);

    // ── Broadcast odom → base_footprint TF ──────────────────────────────────
    {
      geometry_msgs::msg::TransformStamped tf;
      tf.header.stamp    = msg->header.stamp;
      tf.header.frame_id = "odom";
      tf.child_frame_id  = "base_footprint";
      tf.transform.translation.x = x;
      tf.transform.translation.y = y;
      tf.transform.translation.z = 0.0;
      tf.transform.rotation = msg->pose.pose.orientation;
      tf_broadcaster_->sendTransform(tf);
    }

    if (!odom_init_) {
      last_x_ = x; last_y_ = y; last_yaw_ = yaw;
      odom_init_ = true;
      return;
    }

    double dx  = x   - last_x_;
    double dy  = y   - last_y_;
    double dth = wrap_angle(yaw - last_yaw_);
    last_x_ = x; last_y_ = y; last_yaw_ = yaw;

    // Skip trivial updates to suppress noise accumulation at rest
    if (std::abs(dx) < 1e-4 && std::abs(dy) < 1e-4 && std::abs(dth) < 1e-4) {
      return;
    }

    motion_update(dx, dy, dth);
    publish_particles();
  }

  void scan_cb(const sensor_msgs::msg::LaserScan::SharedPtr msg)
  {
    if (!odom_init_) return;

    auto z = extract_ranges(*msg);
    if (!z.has_value()) return;

    measurement_update(z.value());
    resample();
    publish_estimate();
    publish_particles();
  }

  // ── Particle filter core ────────────────────────────────────────────────────

  /**
   * MATLAB equivalent:
   *   particles(1,:) += motion(1) + 0.02*randn(1,N)
   *   particles(2,:) += motion(2) + 0.02*randn(1,N)
   *   particles(3,:) += dth       + 0.01*randn(1,N)
   */
  void motion_update(double dx, double dy, double dth)
  {
    std::normal_distribution<double> nxy(0.0, sig_xy_);
    std::normal_distribution<double> nth(0.0, sig_th_);

    for (int i = 0; i < N_; ++i) {
      particles_(0, i) += dx  + nxy(rng_);
      particles_(1, i) += dy  + nxy(rng_);
      particles_(2, i) += dth + nth(rng_);
      particles_(2, i)  = wrap_angle(particles_(2, i));
    }
  }

  /**
   * MATLAB equivalent (vectorised):
   *   d_pred = sqrt(sum((landmarks - particles(1:2,i)').^2, 2))
   *   inno   = z - d_pred
   *   wght(i)= exp(-0.5 * sum(inno.^2) / R^2)
   *
   * z : (L,) measured ranges to each landmark
   */
  void measurement_update(const Eigen::VectorXd & z)
  {
    int L = static_cast<int>(landmarks_.rows());
    Eigen::VectorXd log_w = Eigen::VectorXd::Zero(N_);

    for (int l = 0; l < L; ++l) {
      // Predicted range for every particle: (N,)
      Eigen::ArrayXd dx = landmarks_(l, 0) - particles_.row(0).array();
      Eigen::ArrayXd dy = landmarks_(l, 1) - particles_.row(1).array();
      Eigen::ArrayXd d_pred = (dx.square() + dy.square()).sqrt();

      // Innovation and log-likelihood
      Eigen::ArrayXd inno = z(l) - d_pred;
      log_w.array() += -0.5 * inno.square() / (R_ * R_);
    }

    // Numerical stability: shift by max before exp
    log_w.array() -= log_w.maxCoeff();
    weights_ = log_w.array().exp();
    weights_ /= weights_.sum();
  }

  /**
   * Systematic resampling (O(N), unbiased) — mirrors the MATLAB cumsum loop.
   * Followed by roughening jitter:  particles += 0.01*randn(3,N)
   */
  void resample()
  {
    // Build CDF
    Eigen::VectorXd cumsum(N_);
    cumsum(0) = weights_(0);
    for (int i = 1; i < N_; ++i) {
      cumsum(i) = cumsum(i - 1) + weights_(i);
    }
    cumsum(N_ - 1) = 1.0;  // guard floating-point edge

    // Systematic positions: u₀ ~ U[0, 1/N],  uᵢ = u₀ + i/N
    std::uniform_real_distribution<double> u_dist(0.0, 1.0 / N_);
    double u0 = u_dist(rng_);

    std::vector<int> idx(N_);
    int j = 0;
    for (int i = 0; i < N_; ++i) {
      double threshold = u0 + static_cast<double>(i) / N_;
      while (cumsum(j) < threshold && j < N_ - 1) ++j;
      idx[i] = j;
    }

    // Apply resample
    Eigen::MatrixXd new_p(3, N_);
    for (int i = 0; i < N_; ++i) {
      new_p.col(i) = particles_.col(idx[i]);
    }
    particles_ = std::move(new_p);

    // Roughening — mirrors:  particles += 0.01*randn(3,N)
    std::normal_distribution<double> nxy(0.0, roughening_);
    std::normal_distribution<double> nth(0.0, roughening_ * 0.5);
    for (int i = 0; i < N_; ++i) {
      particles_(0, i) += nxy(rng_);
      particles_(1, i) += nxy(rng_);
      particles_(2, i)  = wrap_angle(particles_(2, i) + nth(rng_));
    }

    weights_.setConstant(1.0 / N_);
  }

  // ── Sensor extraction ───────────────────────────────────────────────────────

  /**
   * For each landmark, find the LiDAR beam pointing toward it from the
   * current best-estimate pose, then return that range reading.
   * A ±5-beam window handles discretisation and minor pose error.
   * Returns nullopt if any landmark has no valid hit.
   */
  std::optional<Eigen::VectorXd> extract_ranges(
    const sensor_msgs::msg::LaserScan & scan)
  {
    Eigen::Vector3d est = best_estimate();
    int n_beams = static_cast<int>(scan.ranges.size());
    int L = static_cast<int>(landmarks_.rows());
    Eigen::VectorXd z(L);

    for (int l = 0; l < L; ++l) {
      // Bearing to landmark in world frame, then robot frame
      double bw = std::atan2(landmarks_(l, 1) - est(1),
                             landmarks_(l, 0) - est(0));
      double br = wrap_angle(bw - est(2));

      // Nearest beam index
      int centre = static_cast<int>(
        std::round((br - scan.angle_min) / scan.angle_increment));
      centre = ((centre % n_beams) + n_beams) % n_beams;

      // Search ±5-beam window
      float best_r = std::numeric_limits<float>::quiet_NaN();
      for (int d = -5; d <= 5; ++d) {
        int idx = ((centre + d) % n_beams + n_beams) % n_beams;
        float r = scan.ranges[idx];
        if (std::isfinite(r) && r >= scan.range_min && r <= scan.range_max) {
          best_r = r;
          break;
        }
      }

      if (!std::isfinite(best_r)) {
        return std::nullopt;   // landmark occluded or out of range
      }
      z(l) = static_cast<double>(best_r);
    }

    return z;
  }

  // ── Helpers ─────────────────────────────────────────────────────────────────

  /**
   * Weighted mean of particles — mirrors MATLAB:  est = mean(particles, 2)
   * Uses circular mean for theta to avoid wrap-around artefacts.
   */
  Eigen::Vector3d best_estimate() const
  {
    double ex  = weights_.dot(particles_.row(0).transpose());
    double ey  = weights_.dot(particles_.row(1).transpose());
    double es  = weights_.dot(particles_.row(2).array().sin().matrix().transpose());
    double ec  = weights_.dot(particles_.row(2).array().cos().matrix().transpose());
    return {ex, ey, std::atan2(es, ec)};
  }

  // ── Publishers ───────────────────────────────────────────────────────────────

  void publish_estimate()
  {
    Eigen::Vector3d est = best_estimate();

    geometry_msgs::msg::PoseWithCovarianceStamped msg;
    msg.header.stamp    = now();
    msg.header.frame_id = "map";
    msg.pose.pose.position.x    = est(0);
    msg.pose.pose.position.y    = est(1);
    msg.pose.pose.orientation.z = std::sin(est(2) * 0.5);
    msg.pose.pose.orientation.w = std::cos(est(2) * 0.5);
    pose_pub_->publish(msg);

    RCLCPP_INFO(get_logger(),
      "PF estimate  x=%.3f  y=%.3f  θ=%.1f°",
      est(0), est(1), est(2) * 180.0 / M_PI);

    // ── Broadcast map → odom TF ──────────────────────────────────────────────
    // T_map_odom = T_map_base * inv(T_odom_base)
    // Rotation:    θ_mo = θ_m - θ_o
    // Translation: t_mo = t_m + R(θ_m) * (-R(-θ_o) * t_o)
    //            = t_m - R(θ_m - θ_o) * t_o  (using R(a)*R(-b) = R(a-b))
    if (odom_init_) {
      double c = std::cos(est(2) - last_yaw_);
      double s = std::sin(est(2) - last_yaw_);
      double tx = est(0) - (c * last_x_ - s * last_y_);
      double ty = est(1) - (s * last_x_ + c * last_y_);
      double dth = est(2) - last_yaw_;

      geometry_msgs::msg::TransformStamped tf;
      tf.header.stamp    = now();
      tf.header.frame_id = "map";
      tf.child_frame_id  = "odom";
      tf.transform.translation.x = tx;
      tf.transform.translation.y = ty;
      tf.transform.translation.z = 0.0;
      tf.transform.rotation.z = std::sin(dth * 0.5);
      tf.transform.rotation.w = std::cos(dth * 0.5);
      tf_broadcaster_->sendTransform(tf);
    }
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
  int               N_{0};
  Eigen::MatrixXd   particles_;   // 3 × N
  Eigen::VectorXd   weights_;     // N × 1
  Eigen::MatrixXd   landmarks_;   // L × 2

  // Noise params
  double R_{0.5}, sig_xy_{0.02}, sig_th_{0.01}, roughening_{0.01};

  // Odometry bookkeeping
  bool   odom_init_{false};
  double last_x_{0}, last_y_{0}, last_yaw_{0};

  // Publish limit
  int max_pub_{500};

  // RNG
  std::mt19937 rng_;

  // ROS2 handles
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr   odom_sub_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr parts_pub_;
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
