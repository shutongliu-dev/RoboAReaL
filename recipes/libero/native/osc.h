#pragma once

#include <array>
#include <memory>
#include <mujoco/mujoco.h>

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
