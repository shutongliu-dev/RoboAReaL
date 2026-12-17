// Fixed-size Panda OSC. Keep only the controlled 7x7 block of the sparse
// mass matrix. Eigen and NumPy need not round alike; this is a distinct
// numerical backend, explicitly opted into by the training configuration.
#include "osc.h"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/Cholesky>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace roboareal {
namespace {
using Vector3 = Eigen::Vector3d;
using Vector6 = Eigen::Matrix<double, 6, 1>;
using Vector7 = Eigen::Matrix<double, 7, 1>;
using Matrix3 = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;
using Matrix6 = Eigen::Matrix<double, 6, 6>;
using Matrix7 = Eigen::Matrix<double, 7, 7>;
using Jacobian = Eigen::Matrix<double, 6, 7>;
using FullJac = Eigen::Matrix<double, 6, Eigen::Dynamic, Eigen::RowMajor>;

template <int N>
Eigen::Matrix<double, N, N> inverse_task(const Eigen::Matrix<double, N, N>& task) {
  using Square = Eigen::Matrix<double, N, N>;
  Eigen::JacobiSVD<Square> svd(task, Eigen::ComputeFullU | Eigen::ComputeFullV);
  svd.setThreshold(1e-15);
  return svd.solve(Square::Identity());
}

template <std::size_t N>
void distinct(const std::array<int, N>& ids, std::int64_t limit) {
  for (std::size_t i = 0; i < N; ++i) {
    if (ids[i] < 0 || ids[i] >= limit ||
        std::find(ids.begin(), ids.begin() + i, ids[i]) != ids.begin() + i)
      throw std::invalid_argument("Invalid or repeated Panda address");
  }
}
}  // namespace

struct OperationalSpace::Workspace {
  Panda p;
  std::vector<double> jac;
  std::array<std::array<int, 7>, 7> mass_index{};
  Workspace(const mjModel* m, const Panda& panda) : p(panda), jac(6 * m->nv) {
    distinct(p.arm, m->nu);
    distinct(p.grip, m->nu);
    distinct(p.qpos, m->nq);
    distinct(p.qvel, m->nv);
    if (p.site < 0 || p.site >= m->nsite || !std::isfinite(p.speed) || p.speed <= 0)
      throw std::invalid_argument("Invalid Panda end effector or gripper");
    for (int i = 0; i < 7; ++i) {
      if (p.low[i] > p.high[i] || p.arm[i] == p.grip[0] || p.arm[i] == p.grip[1])
        throw std::invalid_argument("Invalid Panda actuator layout");
      mass_index[i].fill(-1);
    }
    // qM stores each DOF and its ancestors. Precompute this small gather once
    // per action chunk instead of expanding the mass matrix of every body.
    for (int i = 0; i < 7; ++i) {
      int address = m->dof_Madr[p.qvel[i]];
      for (int v = p.qvel[i]; v >= 0; v = m->dof_parentid[v], ++address) {
        const auto where = std::find(p.qvel.begin(), p.qvel.end(), v);
        if (where == p.qvel.end()) continue;
        if (address >= m->nM || address < 0) throw std::invalid_argument("Invalid inertia index");
        const int j = static_cast<int>(where - p.qvel.begin());
        mass_index[i][j] = mass_index[j][i] = address;
      }
    }
  }
};

OperationalSpace::OperationalSpace(const mjModel* m, const Panda& p)
    : work_(std::make_unique<Workspace>(m, p)) {}
OperationalSpace::~OperationalSpace() = default;

void OperationalSpace::control(const mjModel* m, mjData* d, Goal& goal, double gripper) {
  auto& w = *work_;
  const auto& p = w.p;
  mj_jacSite(m, d, w.jac.data(), w.jac.data() + 3 * m->nv, p.site);
  const Eigen::Map<const FullJac> whole(w.jac.data(), 6, m->nv);
  const Vector6 velocity = whole * Eigen::Map<const Eigen::VectorXd>(d->qvel, m->nv);
  Jacobian jac;
  Matrix7 mass;
  Vector7 bias, posture;
  for (int i = 0; i < 7; ++i) {
    jac.col(i) = whole.col(p.qvel[i]);
    bias(i) = d->qfrc_bias[p.qvel[i]];
    posture(i) = 10.0 * (p.initial[i] - d->qpos[p.qpos[i]]) - 2.0 * std::sqrt(10.) * d->qvel[p.qvel[i]];
    for (int j = 0; j < 7; ++j) {
      int offset = w.mass_index[i][j];
      mass(i,j) = offset < 0 ? 0. : d->qM[offset];
    }
  }
  const Eigen::Map<const Matrix3> current(d->site_xmat + 9 * p.site);
  const Eigen::Map<const Matrix3> desired(goal.rotation.data());
  Vector6 error;
  error.head<3>() = Eigen::Map<const Vector3>(goal.position.data()) -
                    Eigen::Map<const Vector3>(d->site_xpos + 3 * p.site);
  error.tail<3>().setZero();
  for (int axis = 0; axis < 3; ++axis)
    error.tail<3>() += 0.5 * current.col(axis).cross(desired.col(axis));
  const Vector6 effort = Eigen::Map<const Vector6>(p.kp.data()).cwiseProduct(error) -
                         Eigen::Map<const Vector6>(p.kd.data()).cwiseProduct(velocity);

  Eigen::LLT<Matrix7> factor(mass);
  if (factor.info() != Eigen::Success) throw std::runtime_error("Non-positive Panda inertia block");
  const Eigen::Matrix<double, 7, 6> solved = factor.solve(jac.transpose());
  const Matrix6 inv_lambda = jac * solved;
  if (!inv_lambda.allFinite()) throw std::runtime_error("Nonfinite operational-space inertia");
  const Matrix6 lambda = inverse_task<6>(inv_lambda);
  Vector6 wrench;
  if (p.uncoupled) {
    wrench.head<3>() = inverse_task<3>(inv_lambda.topLeftCorner<3,3>()) * effort.head<3>();
    wrench.tail<3>() = inverse_task<3>(inv_lambda.bottomRightCorner<3,3>()) * effort.tail<3>();
  } else {
    wrench = lambda * effort;
  }
  const Matrix7 projection = Matrix7::Identity() - (solved * lambda) * jac;
  const Vector7 tau = jac.transpose() * wrench + bias + projection.transpose() * (mass * posture);
  if (!tau.allFinite()) throw std::runtime_error("Nonfinite Panda torque");
  for (int i = 0; i < 7; ++i) {
    goal.torque[i] = std::clamp(tau(i), p.low[i], p.high[i]);
    d->ctrl[p.arm[i]] = goal.torque[i];
  }
  const double direction = (gripper > 0) - (gripper < 0);
  for (int i = 0; i < 2; ++i) {
    const double change = (i == 0 ? -p.speed : p.speed) * direction;
    goal.fingers[i] = std::clamp(goal.fingers[i] + change, -1., 1.);
    const double* range = m->actuator_ctrlrange + 2 * p.grip[i];
    d->ctrl[p.grip[i]] = 0.5 * (range[1] + range[0]) + 0.5 * (range[1] - range[0]) * goal.fingers[i];
  }
}

}  // namespace roboareal
