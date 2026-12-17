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
#include <memory>
#include <stdexcept>
#include <string>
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
    if (!on) {
      fn();
      return;
    }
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

// The caller retains both Python owners throughout advance(). A wire message
// can never supply raw pointers or mix state with a different model.
struct World {
  const mjModel* model;
  mjData* data;
};

World checked_world(py::handle model, py::handle data) {
  auto api = py::module_::import("mujoco");
  if (mj_version() != mjVERSION_HEADER || api.attr("mj_version")().cast<int>() != mj_version() ||
      py::type::of(model).ptr() != api.attr("MjModel").ptr() ||
      py::type::of(data).ptr() != api.attr("MjData").ptr() || data.attr("model").ptr() != model.ptr()) {
    throw py::value_error("Require matching MuJoCo model, data and library versions");
  }
  auto* m = reinterpret_cast<const mjModel*>(model.attr("_address").cast<std::uintptr_t>());
  auto* d = reinterpret_cast<mjData*>(data.attr("_address").cast<std::uintptr_t>());
  if (!m || !d) throw py::value_error("Missing native model or data");
  return {m, d};
}

void validate_controls(const Matrix& rows, int ticks) {
  if (ticks < 1 || ticks > 10000 || rows.ndim() != 2 || rows.shape(1) != 7 || rows.shape(0) < 1 ||
      rows.shape(0) > 100) {
    throw py::value_error("Invalid native controls or substep count");
  }
  for (py::ssize_t i = 0; i < rows.size(); ++i) {
    if (!std::isfinite(rows.data()[i]) || std::abs(rows.data()[i]) > 1)
      throw py::value_error("Expected normalized OSC commands");
  }
}

// Both controllers use the same ordering and the same timers. Only the
// ordinary mj_step path needs a separate forward pass before feedback.
class Physics {
 public:
  Physics(World world, const std::string& pipeline, bool profile)
      : m(world.model),
        d(world.data),
        split(pipeline != "step"),
        rigid(pipeline == "rigid"),
        profile(profile) {
    if (split && !rigid && pipeline != "split")
      throw py::value_error("Unknown native stepping pipeline");
    if (split &&
        (mjcb_control || (m->opt.integrator != mjINT_EULER && m->opt.integrator != mjINT_IMPLICIT &&
                          m->opt.integrator != mjINT_IMPLICITFAST)))
      throw py::value_error(
          "Split control needs Euler or implicit integration and no global controller");
    if (rigid) roboareal::validate_rigid(m, d);
  }

  void before_control(bool wrapper_forward) {
    if (!split && !wrapper_forward) return;
    forward.measure(profile, [&] {
      if (rigid)
        roboareal::rigid_begin(m, d);
      else if (split)
        mj_step1(m, d);
      else
        mj_forward(m, d);
    });
  }

  void after_control() {
    physics.measure(profile, [&] {
      if (rigid)
        roboareal::rigid_end(m, d);
      else if (split)
        mj_step2(m, d);
      else
        mj_step(m, d);
    });
  }

  void report(py::dict& result) const {
    forward.emit(result, rigid ? "rigid_begin" : split ? "step1" : "forward");
    physics.emit(result, rigid ? "rigid_end" : split ? "step2" : "physics");
  }

  const mjModel* const m;
  mjData* const d;
  const bool split;

 private:
  const bool rigid, profile;
  Timing forward, physics;
};

#ifdef ROBOAREAL_WITH_OSC
void continue_osc(Physics& steps, roboareal::OperationalSpace& driver, const py::tuple& vector,
                  int ticks, double gripper, bool coalesce, const py::object& finish, Timing& osc,
                  bool profile) {
  if (vector.size() != 3) throw py::value_error("Invalid goal callback");
  roboareal::Goal goal{values<3>(vector[0]), values<9>(vector[1]), values<2>(vector[2]), {}};
  {
    py::gil_scoped_release release;
    for (int j = 1; j < ticks; ++j) {
      steps.before_control(!coalesce);
      // The Python OSC normally refreshes its own sample on an unsplit step.
      if (!steps.split) steps.before_control(true);
      osc.measure(profile, [&] { driver.control(steps.m, steps.d, goal, gripper); });
      steps.after_control();
    }
  }
  finish(goal.torque, goal.fingers);
}
#endif

py::dict advance(py::object model, py::object data, Matrix rows, int ticks, py::function begin,
                 py::function controller, py::function end, const std::string& pipeline, bool coalesce,
                 bool refresh, bool profile, py::object settings, py::object get_goal,
                 py::object finish) {
  validate_controls(rows, ticks);
  Physics steps(checked_world(model, data), pipeline, profile);
  if (steps.split && coalesce)
    throw py::value_error("Split stepping already replaces forward coalescing");

  const auto cfg = settings.is_none() ? py::dict() : settings.cast<py::dict>();
  const bool drive = cfg.contains("actuation_only") && cfg["actuation_only"].cast<bool>();
  const bool use_osc = !settings.is_none() && !drive;
  if ((!settings.is_none() && !PyCallable_Check(finish.ptr())) ||
      (use_osc && !PyCallable_Check(get_goal.ptr())))
    throw py::value_error("Missing native controller callback");

  roboareal::Panda pins{};
  roboareal::Goal command{};
  if (drive) {
    pins = actuators(steps.m, cfg);
    command.fingers = values<2>(cfg["fingers"]);
  }
#ifdef ROBOAREAL_WITH_OSC
  std::unique_ptr<roboareal::OperationalSpace> driver;
  if (use_osc) driver = std::make_unique<roboareal::OperationalSpace>(steps.m, panda(steps.m, cfg));
#else
  if (use_osc) throw py::value_error("Build with --osc to enable the Panda kernel");
#endif

  Timing osc, actuation;
  const auto actions = rows.unchecked<2>();
  const int python_ticks = use_osc ? 1 : ticks;
  for (py::ssize_t i = 0; i < rows.shape(0); ++i) {
    py::object action = rows.attr("__getitem__")(i);
    begin();
    for (int j = 0; j < python_ticks; ++j) {
      // A restored controller can consume a cached sample on the first tick.
      steps.before_control(!coalesce || !refresh);
      auto torque = controller(action, j == 0);
      if (drive) {
        actuation.measure(profile, [&] {
          command.torque = values<7>(torque);
          roboareal::actuate(steps.m, steps.d, pins, command, actions(i, 6));
        });
      }
      refresh = true;
      steps.after_control();
    }
    if (drive) finish(command.torque, command.fingers);
#ifdef ROBOAREAL_WITH_OSC
    if (driver && ticks > 1) {
      continue_osc(steps, *driver, get_goal().cast<py::tuple>(), ticks, actions(i, 6), coalesce, finish,
                   osc, profile);
    }
#endif
    // Stop at the first successful control or horizon, including mid-chunk.
    if (end(action).cast<bool>()) break;
  }
  py::dict result;
  steps.report(result);
  osc.emit(result, "controller");
  actuation.emit(result, "actuation");
  return result;
}
}  // namespace

PYBIND11_MODULE(_chunk, module) {
  if (mj_version() != mjVERSION_HEADER) throw py::import_error("MuJoCo ABI version mismatch");
  module.attr("mujoco_version") = mj_version();
  module.attr("execution_api") = 3;
#ifdef ROBOAREAL_WITH_OSC
  module.attr("has_osc") = true;
#else
  module.attr("has_osc") = false;
#endif
  module.def("advance", &advance, py::arg("model"), py::arg("data"), py::arg("controls"),
             py::arg("ticks"), py::kw_only(), py::arg("begin"), py::arg("controller"), py::arg("end"),
             py::arg("pipeline") = "step", py::arg("coalesce") = false, py::arg("refresh") = true,
             py::arg("profile") = false, py::arg("settings") = py::none(),
             py::arg("get_goal") = py::none(), py::arg("finish") = py::none());
}
