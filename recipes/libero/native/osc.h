#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <mujoco/mujoco.h>
#include <stdexcept>

namespace roboareal {

// Inputs copied once per chunk. All actuator and state addresses are model-local.
struct Panda {
  int site;
  std::array<int, 7> qpos, qvel, arm;
  std::array<int, 2> grip;
  std::array<double, 7> low, high, initial;
  std::array<double, 6> kp, kd;
  double speed;
  bool uncoupled;
};

struct Goal {
  std::array<double, 3> position;
  std::array<double, 9> rotation;
  std::array<double, 2> fingers;
  std::array<double, 7> torque;
};

// All arm and finger addresses are checked before the first simulation tick.
// Read the actual compiled limits instead of accepting limits from Python.
inline void bind_actuators(const mjModel* m, Panda& p) {
  if (!(p.speed > 0) || !std::isfinite(p.speed))
    throw std::invalid_argument("Invalid Panda finger speed");
  std::array<int, 9> ids{};
  std::copy(p.arm.begin(), p.arm.end(), ids.begin());
  std::copy(p.grip.begin(), p.grip.end(), ids.begin() + 7);
  for (int i = 0; i < 9; ++i) {
    int id = ids[i];
    if (id < 0 || id >= m->nu || std::find(ids.begin(), ids.begin() + i, id) != ids.begin() + i)
      throw std::invalid_argument("Invalid or repeated Panda actuator");
    const auto* range = m->actuator_ctrlrange + 2 * id;
    if (!std::isfinite(range[0]) || !std::isfinite(range[1]) || range[0] > range[1])
      throw std::invalid_argument("Invalid Panda control range");
    if (i < 7) {
      p.low[i] = range[0];
      p.high[i] = range[1];
    }
  }
}

// Retain the order of clipping, binary finger integration and conversion
// to actuator units used by the stock Panda controller and gripper.
inline void actuate(const mjModel* m, mjData* d, const Panda& p, Goal& goal, double gripper) {
  for (int i = 0; i < 7; ++i) {
    goal.torque[i] = std::clamp(goal.torque[i], p.low[i], p.high[i]);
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

class OperationalSpace {
 public:
  explicit OperationalSpace(const mjModel* model, const Panda& panda);
  ~OperationalSpace();
  void control(const mjModel* model, mjData* data, Goal& goal, double gripper);

 private:
  struct Workspace;
  std::unique_ptr<Workspace> work_;
};

}  // namespace roboareal
