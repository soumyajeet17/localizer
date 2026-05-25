// adaptive_map_maintainer.cpp ───────────────────────────────────────────────
// See adaptive_map_maintainer.hpp for the algorithm overview and contract.
//
// Direction convention (locked in with user):
//   beam endpoint distance d > tau_d   → mismatch with map  → m_obs[c] = 1.0
//                                       (interpretation: new obstacle present;
//                                        push m[c] toward 1.0)
//   d ≤ tau_d                          → agreement          → m_obs[c] vote = 0
//
// dirty_cells_ accumulates indices whose m_[c] has diverged from the PF's
// EDT. The PF deliberately keeps localizing against the original EDT — that
// architectural separation is what lets us A/B compare adaptive output
// against a static-map baseline. Incremental EDT rebuild over dirty_cells_
// is left as future work.

#include "localizer/adaptive_map_maintainer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <sstream>

namespace localizer {

AdaptiveMapMaintainer::AdaptiveMapMaintainer(rclcpp::Node * parent)
  : node_(parent)
{
  pull_params();

  rclcpp::QoS map_qos(1);
  map_qos.transient_local().reliable();
  adaptive_map_pub_ = node_->create_publisher<nav_msgs::msg::OccupancyGrid>(
    "/adaptive_map", map_qos);
  evidence_map_pub_ = node_->create_publisher<nav_msgs::msg::OccupancyGrid>(
    "/evidence_map", map_qos);

  inject_sub_ = node_->create_subscription<std_msgs::msg::Float64MultiArray>(
    "/inject_map_change", 10,
    std::bind(&AdaptiveMapMaintainer::on_inject, this, std::placeholders::_1));

  init_csv();

  RCLCPP_INFO(node_->get_logger(),
              "[adaptive] AdaptiveMapMaintainer up: tau_d=%.3f theta=%.2f K=%d alpha=%.2f csv=%s",
              tau_d_, theta_thresh_, K_, alpha_, csv_path_.c_str());
}

void AdaptiveMapMaintainer::pull_params()
{
  auto get_d = [&](const char * n, double & out) {
    if (node_->has_parameter(n)) out = node_->get_parameter(n).as_double();
  };
  auto get_i = [&](const char * n, int & out) {
    if (node_->has_parameter(n)) out = static_cast<int>(node_->get_parameter(n).as_int());
  };

  get_d("tau_d",        tau_d_);
  get_d("theta_thresh", theta_thresh_);
  get_i("K",            K_);
  get_d("alpha",        alpha_);
  get_i("csv_every",    csv_every_);
  if (csv_every_ < 1) csv_every_ = 1;

  if (csv_path_.empty() && node_->has_parameter("csv_path")) {
    csv_path_ = node_->get_parameter("csv_path").as_string();
  }
}

void AdaptiveMapMaintainer::init_csv()
{
  if (csv_path_.empty()) {
    const auto t = std::chrono::duration_cast<std::chrono::seconds>(
                     std::chrono::system_clock::now().time_since_epoch()).count();
    std::ostringstream oss;
    oss << "/tmp/adaptive_run_" << t << ".csv";
    csv_path_ = oss.str();
  }
  csv_.open(csv_path_, std::ios::out | std::ios::trunc);
  if (!csv_.is_open()) {
    RCLCPP_WARN(node_->get_logger(), "[adaptive] could not open CSV at %s",
                csv_path_.c_str());
    return;
  }
  csv_ << "t,pf_x,pf_y,pf_theta,best_w,mean_w,n_updated,n_hot,dirty_cells_total\n";
  csv_.flush();
  RCLCPP_INFO(node_->get_logger(), "[adaptive] logging to %s", csv_path_.c_str());
}

void AdaptiveMapMaintainer::on_map(const std::vector<int8_t> & map_data,
                                   const std::vector<float>  & dist_transform,
                                   const MapMeta             & meta)
{
  // Always refresh the const pointers — PF may have rebuilt them in place.
  map_data_ = &map_data;
  dt_       = &dist_transform;

  // publish_map.py republishes /map at 1 Hz with identical content. Compute
  // a fast hash and skip state reset if the map hasn't actually changed —
  // otherwise we'd lose accumulated evidence every second.
  std::hash<std::string_view> hasher;
  const size_t new_hash = hasher(std::string_view(
    reinterpret_cast<const char *>(map_data.data()), map_data.size()));
  const bool size_changed =
    (meta_.width != meta.width || meta_.height != meta.height ||
     std::abs(meta_.res - meta.res) > 1e-6f ||
     std::abs(meta_.ox - meta.ox)   > 1e-6  ||
     std::abs(meta_.oy - meta.oy)   > 1e-6);

  if (map_ready_ && !size_changed && new_hash == map_hash_) {
    return;  // identical republish — keep accumulated state
  }

  meta_     = meta;
  map_hash_ = new_hash;

  const int WH = meta_.width * meta_.height;

  // Initialize adaptive map from the static map: 0=free → 0.0, 100=occ → 1.0,
  // unknown (-1) → 0.5. Keeps the published /adaptive_map looking sensible
  // even before the first selective update fires.
  m_     = Eigen::ArrayXf::Constant(WH, 0.5f);
  e_     = Eigen::ArrayXf::Zero(WH);
  kappa_ = Eigen::ArrayXi::Zero(WH);
  for (int i = 0; i < WH; ++i) {
    const int8_t v = (*map_data_)[i];
    if      (v == 0)   m_(i) = 0.0f;
    else if (v == 100) m_(i) = 1.0f;
  }

  dirty_cells_.clear();
  map_ready_ = true;

  RCLCPP_INFO(node_->get_logger(),
              "[adaptive] map snapshot: %dx%d @ %.3f m/px origin (%.2f, %.2f)",
              meta_.width, meta_.height, meta_.res, meta_.ox, meta_.oy);

  publish_maps(node_->now());
}

inline int AdaptiveMapMaintainer::world_to_idx(double wx, double wy) const
{
  const int c = static_cast<int>(std::floor((wx - meta_.ox) / meta_.res));
  const int r = static_cast<int>(std::floor((wy - meta_.oy) / meta_.res));
  if (c < 0 || c >= meta_.width || r < 0 || r >= meta_.height) return -1;
  return r * meta_.width + c;
}

void AdaptiveMapMaintainer::update(const Eigen::MatrixXd     & particles,
                                   const Eigen::VectorXd     & weights,
                                   const std::vector<double> & beam_angles,
                                   const std::vector<double> & beam_ranges,
                                   const Eigen::Vector3d     & best_particle,
                                   double                      best_weight,
                                   double                      mean_weight)
{
  if (!map_ready_) return;
  pull_params();

  const int N = static_cast<int>(particles.cols());
  const int B = static_cast<int>(beam_angles.size());
  if (N == 0 || B == 0) return;

  const auto t_start = std::chrono::steady_clock::now();

  // ── 1. Vectorized endpoint computation (N × B) ─────────────────────────
  // ex(i,k) = px(i) + r(k) * cos(θ(i) + φ(k))
  //         = px(i) + r(k) * (cos θ_i cos φ_k − sin θ_i sin φ_k)
  Eigen::ArrayXd cos_th = particles.row(2).transpose().array().cos();
  Eigen::ArrayXd sin_th = particles.row(2).transpose().array().sin();
  Eigen::ArrayXd cos_a  = Eigen::Map<const Eigen::ArrayXd>(beam_angles.data(), B).cos();
  Eigen::ArrayXd sin_a  = Eigen::Map<const Eigen::ArrayXd>(beam_angles.data(), B).sin();
  Eigen::ArrayXd ranges = Eigen::Map<const Eigen::ArrayXd>(beam_ranges.data(), B);

  // Outer-product builders: rcA(i,k) = cos_th(i) * (ranges(k)*cos_a(k))
  Eigen::ArrayXd rcos = ranges * cos_a;   // (B,)
  Eigen::ArrayXd rsin = ranges * sin_a;   // (B,)

  Eigen::MatrixXd rcA = cos_th.matrix() * rcos.matrix().transpose(); // (N,B)
  Eigen::MatrixXd rsB = sin_th.matrix() * rsin.matrix().transpose(); // (N,B)
  Eigen::MatrixXd rsA = sin_th.matrix() * rcos.matrix().transpose(); // (N,B)
  Eigen::MatrixXd rcB = cos_th.matrix() * rsin.matrix().transpose(); // (N,B)

  Eigen::ArrayXXd ex = particles.row(0).transpose().array().replicate(1, B)
                     + rcA.array() - rsB.array();
  Eigen::ArrayXXd ey = particles.row(1).transpose().array().replicate(1, B)
                     + rsA.array() + rcB.array();

  // ── 2. Per-(i,k) cell index + EDT distance ─────────────────────────────
  const int NB = N * B;
  std::vector<int>   cells(NB);
  std::vector<float> dist(NB);
  // Eigen ArrayXXd is column-major. Iterate (k outer, i inner) so that
  // writes are sequential into ex/ey storage.
  // We treat the linear index n = k*N + i for the access pattern below.
  for (int n = 0; n < NB; ++n) {
    const double wx = ex.data()[n];
    const double wy = ey.data()[n];
    const int idx = world_to_idx(wx, wy);
    cells[n] = idx;
    // OOB → treat as agreement (safer than punishing): 0 distance vote
    dist[n] = (idx >= 0) ? (*dt_)[idx] : 0.0f;
  }

  // ── 3. Scatter-add evidence per cell (weighted by particle posterior) ──
  const int WH = meta_.width * meta_.height;
  Eigen::ArrayXf V_mis = Eigen::ArrayXf::Zero(WH);
  Eigen::ArrayXf V_agr = Eigen::ArrayXf::Zero(WH);

  Eigen::VectorXf w_f = weights.cast<float>();
  const float tau = static_cast<float>(tau_d_);

  for (int n = 0; n < NB; ++n) {
    const int c = cells[n];
    if (c < 0) continue;
    // Recover particle index from linear column-major index n = k*N + i
    const int p_idx = n % N;
    const float w = w_f(p_idx);
    if (dist[n] > tau) V_mis(c) += w;
    else               V_agr(c) += w;
  }

  // ── 4. Evidence ratio E[c] ─────────────────────────────────────────────
  e_ = V_mis / (V_mis + V_agr + 1e-6f);

  // ── 5. Persistence counter κ ───────────────────────────────────────────
  // hot if E[c] > θ; soft decay otherwise (max(0, κ-1))
  const float theta = static_cast<float>(theta_thresh_);
  for (int c = 0; c < WH; ++c) {
    if (e_(c) > theta) kappa_(c) += 1;
    else               kappa_(c) = std::max(0, kappa_(c) - 1);
  }

  // Count hot cells *before* the selective update resets them
  const int n_hot = static_cast<int>((kappa_ > K_).count());

  // ── 6. Selective update where κ > K ────────────────────────────────────
  // EWMA target is the weighted evidence ratio E[c] (matches derivation):
  //   m[c] ← clip((1-α)·m[c] + α·E[c], 0, 1)
  int n_updated = 0;
  const float a = static_cast<float>(alpha_);
  for (int c = 0; c < WH; ++c) {
    if (kappa_(c) > K_) {
      const float m_new =
        std::clamp((1.0f - a) * m_(c) + a * e_(c), 0.0f, 1.0f);
      if (std::fabs(m_new - m_(c)) > 1e-6f) {
        m_(c) = m_new;
        dirty_cells_.insert(c);
      }
      kappa_(c) = 0;
      ++n_updated;
    }
  }

  // ── 7. Publish + log ───────────────────────────────────────────────────
  publish_maps(node_->now());

  if (++step_ % static_cast<size_t>(csv_every_) == 0) {
    if (csv_.is_open()) {
      const double t_now = node_->now().seconds();
      csv_ << t_now              << ','
           << best_particle(0)   << ','
           << best_particle(1)   << ','
           << best_particle(2)   << ','
           << best_weight        << ','
           << mean_weight        << ','
           << n_updated          << ','
           << n_hot              << ','
           << dirty_cells_.size()
           << '\n';
      csv_.flush();
    }
  }

  // Performance log (throttled)
  const auto t_end = std::chrono::steady_clock::now();
  const double dt_ms =
    std::chrono::duration<double, std::milli>(t_end - t_start).count();
  RCLCPP_INFO_THROTTLE(node_->get_logger(),
                       *node_->get_clock(), 1000,
                       "[adaptive] update %.2f ms  N=%d B=%d  hot=%d updated=%d dirty=%zu",
                       dt_ms, N, B, n_hot, n_updated, dirty_cells_.size());
}

void AdaptiveMapMaintainer::on_inject(
  const std_msgs::msg::Float64MultiArray::SharedPtr msg)
{
  if (!map_ready_) {
    RCLCPP_WARN(node_->get_logger(),
                "[adaptive] /inject_map_change ignored — map not ready");
    return;
  }
  if (msg->data.size() < 4) {
    RCLCPP_WARN(node_->get_logger(),
                "[adaptive] /inject_map_change needs 4 values [cx, cy, value, radius]");
    return;
  }
  const int   cx = static_cast<int>(msg->data[0]);
  const int   cy = static_cast<int>(msg->data[1]);
  const float v  = static_cast<float>(msg->data[2]);
  const int   r  = static_cast<int>(msg->data[3]);

  int touched = 0;
  for (int dy = -r; dy <= r; ++dy) {
    for (int dx = -r; dx <= r; ++dx) {
      const int x = cx + dx;
      const int y = cy + dy;
      if (x < 0 || x >= meta_.width || y < 0 || y >= meta_.height) continue;
      const int idx = y * meta_.width + x;
      m_(idx)    = v;
      kappa_(idx) = 0;
      dirty_cells_.insert(idx);
      ++touched;
    }
  }
  publish_maps(node_->now());
  RCLCPP_INFO(node_->get_logger(),
              "[adaptive] injected v=%.2f at (%d,%d) r=%d  (%d cells)",
              v, cx, cy, r, touched);
}

void AdaptiveMapMaintainer::publish_maps(const rclcpp::Time & stamp)
{
  if (!map_ready_) return;
  const int W = meta_.width;
  const int H = meta_.height;
  const int WH = W * H;

  // ── /adaptive_map ──────────────────────────────────────────────────────
  nav_msgs::msg::OccupancyGrid msg;
  msg.header.stamp        = stamp;
  msg.header.frame_id     = "map";
  msg.info.resolution     = meta_.res;
  msg.info.width          = W;
  msg.info.height         = H;
  msg.info.origin.position.x    = meta_.ox;
  msg.info.origin.position.y    = meta_.oy;
  msg.info.origin.orientation.w = 1.0;
  msg.data.resize(WH);
  for (int i = 0; i < WH; ++i) {
    const float v = std::clamp(m_(i), 0.0f, 1.0f);
    msg.data[i] = static_cast<int8_t>(std::lround(v * 100.0f));
  }
  adaptive_map_pub_->publish(msg);

  // ── /evidence_map (E[c] × 100, clamped) ─────────────────────────────────
  nav_msgs::msg::OccupancyGrid emsg = msg;  // copy header + info
  emsg.data.resize(WH);
  for (int i = 0; i < WH; ++i) {
    const float v = std::clamp(e_(i), 0.0f, 1.0f);
    emsg.data[i] = static_cast<int8_t>(std::lround(v * 100.0f));
  }
  evidence_map_pub_->publish(emsg);
}

}  // namespace localizer
