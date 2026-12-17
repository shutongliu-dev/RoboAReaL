// One entry per action matrix. The default path uses the stock Python OSC
// callback on every tick. Optional compiled OSC takes over only AFTER the
// first policy tick has consumed any restored controller and gripper cache.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "osc.h"
#include "rigid.h"

namespace py = pybind11;
namespace {
using Matrix = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Clock = std::chrono::steady_clock;
static_assert(std::is_same_v<mjtNum, double>, "Use a double precision MuJoCo wheel");

struct Timing {
  std::int64_t ns = 0;
  std::int64_t calls = 0;
  template <class F>
  void measure(bool on, F&& fn) {
    if (!on) { fn(); return; }
    const auto begin = Clock::now();
    fn();
    ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
    ++calls;
  }

  void emit(py::dict& dst, const char* name) const {
    if (calls) dst[py::str(name)] = py::make_tuple(ns, calls);
  }
};

template <std::size_t N>
std::array<double, N> values(py::handle obj) {
  auto array = Matrix::ensure(obj);
  if (!array || array.size() != static_cast<py::ssize_t>(N))
    throw py::value_error("Invalid OSC vector length");
  std::array<double, N> result{};
  std::copy_n(array.data(), N, result.data());
  for (double v : result)
    if (!std::isfinite(v)) throw py::value_error("Nonfinite OSC parameter");
  return result;
}

roboareal::Panda actuators(const mjModel* model, const py::dict& cfg) {
  roboareal::Panda p{};
  p.arm = cfg["arm"].cast<decltype(p.arm)>();
  p.grip = cfg["grip"].cast<decltype(p.grip)>();
  p.speed = cfg["speed"].cast<double>();
  roboareal::bind_actuators(model, p);
  return p;
}

#ifdef ROBOAREAL_WITH_OSC
roboareal::Panda panda(const mjModel* model, const py::dict& cfg) {
  auto p = actuators(model, cfg);
  p.site = cfg["site"].cast<int>();
  p.qpos = cfg["qpos"].cast<decltype(p.qpos)>();
  p.qvel = cfg["qvel"].cast<decltype(p.qvel)>();
  p.initial = values<7>(cfg["initial"]);
  p.kp = values<6>(cfg["kp"]);
  p.kd = values<6>(cfg["kd"]);
  p.uncoupled = cfg["uncoupled"].cast<bool>();
  return p;
}
#endif

// Strong references to the model and its data remain live for the entire
// call. Never accept a pointer value from the wire or a different wheel.
py::dict advance(py::object model, py::object data, Matrix rows, int ticks,
                 py::function begin, py::function controller, py::function end,
                 bool coalesce, bool refresh, bool profile, bool split_step, bool rigid, py::object settings,
                 py::function get_goal, py::function finish) {
  auto api = py::module_::import("mujoco");
  if (mj_version() != mjVERSION_HEADER || api.attr("mj_version")().cast<int>() != mj_version() ||
      py::type::of(model).ptr() != api.attr("MjModel").ptr() ||
      py::type::of(data).ptr() != api.attr("MjData").ptr() ||
      data.attr("model").ptr() != model.ptr())
    throw py::value_error("Require matching MuJoCo model, data and library versions");
  auto* m = reinterpret_cast<const mjModel*>(model.attr("_address").cast<std::uintptr_t>());
  auto* d = reinterpret_cast<mjData*>(data.attr("_address").cast<std::uintptr_t>());
  if (!m || !d || ticks < 1 || ticks > 10000 || rows.ndim() != 2 || rows.shape(1) != 7 ||
      rows.shape(0) < 1 || rows.shape(0) > 100)
    throw py::value_error("Invalid native controls or substep count");
  if (split_step && (mjcb_control ||
      (m->opt.integrator != mjINT_EULER && m->opt.integrator != mjINT_IMPLICIT &&
       m->opt.integrator != mjINT_IMPLICITFAST)))
    throw py::value_error("Split control needs Euler or implicit integration and no global controller");
  if (rigid) {
    if (!split_step) throw py::value_error("Rigid execution requires split control");
    roboareal::validate_rigid(m, d);
  }
  const auto actions = rows.unchecked<2>();
  for (int i = 0; i < rows.size(); ++i)
    if (!std::isfinite(rows.data()[i]) || std::abs(rows.data()[i]) > 1)
      throw py::value_error("Expected normalized OSC commands");
  Timing forward, physics, osc, actuation;
  const auto cfg = settings.is_none() ? py::dict() : settings.cast<py::dict>();
  const bool drive = cfg.contains("actuation_only") && cfg["actuation_only"].cast<bool>();
  const bool use_osc = !settings.is_none() && !drive;
  roboareal::Panda pins{};
  roboareal::Goal command{};
  if (drive) {
    pins = actuators(m, cfg);
    command.fingers = values<2>(cfg["fingers"]);
  }
#ifdef ROBOAREAL_WITH_OSC
  std::unique_ptr<roboareal::OperationalSpace> driver;
  if (use_osc)
    driver = std::make_unique<roboareal::OperationalSpace>(m, panda(m, cfg));
#else
  if (use_osc) throw py::value_error("Build with --osc to enable the Panda kernel");
#endif
  auto update = [&] { forward.measure(profile, [&] { mj_forward(m, d); }); };
  auto integrate = [&] { physics.measure(profile, [&] { mj_step(m, d); }); };
  auto before = [&] {
    if (rigid) roboareal::rigid_begin(m, d);
    else mj_step1(m, d);
  };
  auto after = [&] {
    if (rigid) roboareal::rigid_end(m, d);
    else mj_step2(m, d);
  };
  for (py::ssize_t i = 0; i < rows.shape(0); ++i) {
    py::object action = rows.attr("__getitem__")(i);
    begin();
    const int python_ticks = use_osc ? 1 : ticks;
    for (int j = 0; j < python_ticks; ++j) {
      // The extra forward is required by the reference wrapper. A cached
      // initial controller sample does not refresh on the first tick.
      if (split_step)
        forward.measure(profile, before);
      else if (!coalesce || !refresh)
        update();
      auto torque = controller(action, j == 0);
      if (drive) {
        actuation.measure(profile, [&] {
          command.torque = values<7>(torque);
          roboareal::actuate(m, d, pins, command, actions(i, 6));
        });
      }
      refresh = true;
      if (split_step)
        physics.measure(profile, after);
      else
        integrate();
    }
    if (drive) finish(command.torque, command.fingers);
#ifdef ROBOAREAL_WITH_OSC
    if (driver && ticks > 1) {
      auto vector = get_goal().cast<py::tuple>();
      if (vector.size() != 3) throw py::value_error("Invalid goal callback");
      roboareal::Goal goal{values<3>(vector[0]), values<9>(vector[1]),
                           values<2>(vector[2]), {}};
      const double gripper = actions(i, 6);
      {
        py::gil_scoped_release release;
        for (int j = 1; j < ticks; ++j) {
          if (split_step) {
            // Position and velocity are sufficient for OSC. The constraint
            // solve is deferred until after the new torques have been set.
            forward.measure(profile, before);
          } else {
            if (!coalesce) update();
            update();  // original OSC state refresh
          }
          osc.measure(profile, [&] { driver->control(m, d, goal, gripper); });
          if (split_step)
            physics.measure(profile, after);
          else
            integrate();
        }
      }
      finish(goal.torque, goal.fingers);
    }
#endif
    // Stop at the first successful control or horizon, including mid-chunk.
    if (end(action).cast<bool>()) break;
  }
  py::dict result;
  forward.emit(result, rigid ? "rigid_begin" : split_step ? "step1" : "forward");
  physics.emit(result, rigid ? "rigid_end" : split_step ? "step2" : "physics");
  osc.emit(result, "controller");
  actuation.emit(result, "actuation");
  return result;
}
}  // namespace

PYBIND11_MODULE(_chunk, module) {
  if (mj_version() != mjVERSION_HEADER) throw py::import_error("MuJoCo ABI version mismatch");
  module.attr("mujoco_version") = mj_version();
  module.attr("execution_api") = 2;
  module.attr("has_actuation") = true;
#ifdef ROBOAREAL_WITH_OSC
  module.attr("has_osc") = true;
#else
  module.attr("has_osc") = false;
#endif
  module.def("advance", &advance);
}
