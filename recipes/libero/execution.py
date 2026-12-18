"""Execution choices for the supported LIBERO Panda, isolated from the trainer.

The reference path uses the public environment step. The opt-in paths bypass
robosuite's per-substep observable graph. They still close the control loop
on every physical tick and check task outcomes after every 20 Hz command.
"""

from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from functools import partial
from time import perf_counter


@dataclass(frozen=True)
class Execution:
    backend: str = "reference"
    profile: bool = False
    engine_timers: bool = False
    lazy_render: bool = False
    cache_render: bool = False
    bundle_reads: bool = False
    direct_controller: bool = False
    native_actuation: bool = False
    fused_osc: bool = False
    compact_kinematics: bool = False
    disable_sensors: bool = False
    disable_energy: bool = False
    coalesce_forward: bool = False
    split_step: bool = False
    rigid_pipeline: bool = False
    strip_visual_assets: bool = False
    allow_numerical_changes: bool = False

    def __post_init__(self):
        if self.backend not in ("reference", "lean", "native", "native_osc"):
            raise ValueError("Choose reference, lean, native or native_osc")
        for name, value in asdict(self).items():
            if name != "backend" and type(value) is not bool:
                raise ValueError(f"execution.{name} must be a boolean")
        if self.engine_timers and not self.profile:
            raise ValueError("Engine timers need profile=true")
        self._validate_controller()
        self._validate_pipeline()

    def _validate_controller(self):
        if self.backend == "reference" and (
            self.direct_controller
            or self.disable_sensors
            or self.disable_energy
            or self.coalesce_forward
            or self.strip_visual_assets
        ):
            raise ValueError("Keep reference physics unchanged or choose an optimized backend")
        if (self.disable_sensors or self.backend == "native_osc") and not self.direct_controller:
            raise ValueError(
                "Skipping Panda force sensors or using native OSC requires direct_controller=true"
            )
        if self.native_actuation and (self.backend != "native" or not self.direct_controller):
            raise ValueError("Native actuation requires the native backend and direct_controller=true")
        if self.fused_osc and (self.backend not in ("lean", "native") or not self.compact_kinematics):
            raise ValueError("Fused OSC requires lean or native execution with compact kinematics")
        if (self.coalesce_forward or self.compact_kinematics) and not self.direct_controller:
            raise ValueError("Forward coalescing and compact kinematics require direct_controller=true")

    def _validate_pipeline(self):
        if self.split_step and (not self.compact_kinematics or self.coalesce_forward):
            raise ValueError("split_step requires compact_kinematics and replaces coalesce_forward")
        if self.rigid_pipeline and (
            self.backend not in ("native", "native_osc")
            or not self.split_step
            or not self.disable_energy
            or not self.disable_sensors
        ):
            raise ValueError("rigid_pipeline requires native split stepping with energy and sensors off")
        if (self.backend == "native_osc" or self.coalesce_forward) and not self.allow_numerical_changes:
            raise ValueError("Native OSC and forward coalescing require allow_numerical_changes=true")

    @classmethod
    def parse(cls, value):
        if isinstance(value, cls):
            return value
        if value is None:
            return cls()
        if not isinstance(value, dict) or set(value) - {f.name for f in fields(cls)}:
            raise ValueError("Provide a mapping of supported LIBERO execution options")
        return cls(**value)

    def options(self):
        """Keep disabled additions out of jobs sent to older, strict workers."""
        return {key: value for key, value in asdict(self).items() if value is not False}

    @property
    def pipeline(self):
        if self.rigid_pipeline:
            return "rigid"
        return "split" if self.split_step else "step"

    def physics_contract(self):
        # Instrumentation and image demand do not select different physics.
        if self.backend == "reference":
            return {}
        return dict(
            backend=self.backend,
            direct_controller=self.direct_controller,
            disable_sensors=self.disable_sensors,
            disable_energy=self.disable_energy,
            coalesce_forward=self.coalesce_forward,
            compact_kinematics=self.compact_kinematics,
            split_step=self.split_step,
            rigid_pipeline=self.rigid_pipeline,
            version=1,
            **({"native_actuation": True} if self.native_actuation else {}),
            **({"fused_osc": True} if self.fused_osc else {}),
            **({"strip_visual_assets": True} if self.strip_visual_assets else {}),
        )


class EngineTimers:
    """MuJoCo timers are inclusive. Install the global callback only in this worker."""

    names = (
        "STEP",
        "FORWARD",
        "POSITION",
        "VELOCITY",
        "ACTUATION",
        "CONSTRAINT",
        "ADVANCE",
        "POS_KINEMATICS",
        "POS_INERTIA",
        "POS_COLLISION",
        "POS_MAKE",
        "POS_PROJECT",
        "COL_BROAD",
        "COL_NARROW",
    )

    def __init__(self, mj, data, meter):
        self.mj, self.meter = mj, meter
        self.timers = {
            f"mj_{s.lower()}": data.timer[int(getattr(mj.mjtTimer, "mjTIMER_" + s))]
            for s in self.names
            if hasattr(mj.mjtTimer, "mjTIMER_" + s)
        }

    @contextmanager
    def measure(self):
        if self.mj.get_mjcb_time() is not None:
            raise RuntimeError("A MuJoCo timer is already installed in this process")
        before = {k: (t.duration, t.number) for k, t in self.timers.items()}
        self.mj.set_mjcb_time(perf_counter)
        try:
            yield
        finally:
            self.mj.set_mjcb_time(None)
            for name, item in self.timers.items():
                elapsed, calls = before[name]
                count = item.number - calls
                if count > 0:
                    self.meter.add(name, max(0, round((item.duration - elapsed) * 1e9)), count)


class Executor:
    """One executor per simulator. All callbacks run in its owning process."""

    def __init__(self, wrapper, mj, np, config, meter):
        self.wrapper, self.config, self.meter = wrapper, config, meter
        self.mj, self.np = mj, np
        self.env = env = wrapper.env
        (self.robot,) = env.robots
        self.sim = env.sim
        self.model = self.sim.model._model
        self.data = self.sim.data._data
        self.substeps = int(env.control_timestep / env.model_timestep)
        if self.substeps < 1:
            raise ValueError("The controller period must span a physics step")
        self.native = None
        self.kinematics = None
        self.feedback = None
        self.timers = EngineTimers(mj, self.data, meter) if config.engine_timers else None
        self.hooks = []
        if config.backend != "reference":
            self._check_profile()
        if config.compact_kinematics:
            from .kinematics import ArmKinematics

            self.kinematics = ArmKinematics(mj, np, self.sim, self.robot.controller)
        if config.fused_osc:
            from .feedback import FusedOSC

            self.feedback = FusedOSC()
        if config.backend in ("native", "native_osc"):
            from .native import NativeChunk

            self.native = NativeChunk(self)
        if config.profile:
            self._instrument()

    def _check_profile(self):
        import robosuite

        env, robot, ctrl = self.env, self.robot, self.robot.controller
        if (
            robosuite.__version__.split(".")[:2] != ["1", "4"]
            or env.use_camera_obs
            or env.action_dim != 7
            or not robot.has_gripper
            or type(robot.gripper).__name__ != "PandaGripper"
            or type(ctrl).__name__ != "OperationalSpaceController"
            or ctrl.joint_dim != 7
            or ctrl.control_dim != 6
            or ctrl.interpolator_pos
            or ctrl.interpolator_ori
            or ctrl.impedance_mode != "fixed"
            or not ctrl.use_delta
            or not ctrl.use_ori
            or env.has_renderer
            or self.model.nplugin
        ):
            raise ValueError("Fast execution requires stock headless robosuite 1.4 Panda OSC_POSE")
        if self.config.disable_sensors:
            # This recipe reads geometry/state directly. Other sensors could
            # be consumed by task hooks. Do not suppress unknown sensor types.
            allowed = {int(self.mj.mjtSensor.mjSENS_FORCE), int(self.mj.mjtSensor.mjSENS_TORQUE)}
            if (
                any(int(t) not in allowed for t in self.model.sensor_type)
                or self.mj.get_mjcb_sensor() is not None
                or self.mj.get_mjcb_control() is not None
            ):
                raise ValueError("Only unconsumed stock Panda force/torque sensors may be skipped")
        if self.config.split_step or self.config.coalesce_forward:
            callbacks = ("control", "sensor", "contactfilter", "passive", "act_dyn", "act_gain", "act_bias")
            if any(getattr(self.mj, "get_mjcb_" + name)() is not None for name in callbacks):
                raise ValueError("Cannot elide a forward pass with custom MuJoCo callbacks")
        if self.config.split_step:
            integrator = self.mj.mjtIntegrator
            if self.model.opt.integrator not in (
                integrator.mjINT_EULER,
                integrator.mjINT_IMPLICIT,
                integrator.mjINT_IMPLICITFAST,
            ):
                raise ValueError("mj_step2 does not preserve RK4 integration")

    def _instrument(self):
        # Instance hooks only. The reference path keeps its original call order.
        for obj, name, stage in (
            (self.sim, "forward", "forward"),
            (self.sim, "step", "physics"),
            (self.env, "_pre_action", "controller"),
            (self.env, "_post_action", "post_action"),
            (self.env, "_update_observables", "observable_update"),
            (self.env, "_get_observations", "observation_build"),
            (self.env, "_check_success", "success_check"),
        ):
            self.hooks.append((obj, name, vars(obj).get(name)))
            setattr(obj, name, partial(self.meter.call, stage, getattr(obj, name)))

    def close(self):
        for obj, name, value in reversed(self.hooks):
            if value is None:
                delattr(obj, name)
            else:
                setattr(obj, name, value)
        self.hooks.clear()

    @contextmanager
    def _physics_options(self):
        options = self.model.opt
        old_disable, old_enable = options.disableflags, options.enableflags
        try:
            if self.config.disable_sensors:
                options.disableflags = old_disable | int(self.mj.mjtDisableBit.mjDSBL_SENSOR)
            if self.config.disable_energy:
                options.enableflags = old_enable & ~int(self.mj.mjtEnableBit.mjENBL_ENERGY)
            yield
        finally:
            options.disableflags, options.enableflags = old_disable, old_enable

    def _direct(self, action, first):
        """Preserve OSC, torque clipping and gripper integration. Omit history buffers."""
        robot = self.robot
        if self.kinematics is not None:
            self.kinematics.refresh(robot.controller, forwarded=self.config.split_step)
        if first:
            robot.controller.set_goal(action[:6])
        torque = self.feedback(robot.controller) if self.feedback else robot.controller.run_controller()
        if self.config.native_actuation:
            # The chunk driver applies these exact torques and integrates the
            # fingers now, before the constraint solve on this same tick.
            return torque
        robot.torques = self.np.clip(torque, *robot.torque_limits)
        robot.grip_action(gripper=robot.gripper, gripper_action=action[6:])
        self.sim.data.ctrl[robot._ref_joint_actuator_indexes] = robot.torques

    def controller(self, action, first):
        if not self.config.direct_controller:
            return self.env._pre_action(action, first)
        if self.config.profile:
            return self.meter.call("controller", self._direct, action, first)
        return self._direct(action, first)

    def begin(self):
        if self.env.done:
            raise ValueError("Tried to advance a terminated world")
        self.env.timestep += 1

    def end(self, action, complete):
        self.env.cur_time += self.env.control_timestep
        # Stock LIBERO computes reward BEFORE its object-state hooks, then
        # checks success AFTER them. Never substitute bool(reward) for success.
        score, _, _ = self.env._post_action(action)
        return complete(score, bool(self.wrapper.check_success()))

    def _advance(self, actions, complete):
        if self.config.backend == "reference":
            for action in actions:
                _, score, _, _ = self.wrapper.step(action)
                if complete(score, bool(self.wrapper.check_success())):
                    break
            return
        if self.native is not None:
            self.native.run(actions, complete)
            return
        for action in actions:
            self.begin()
            for index in range(self.substeps):
                # Position and velocity suffice for the stock OSC. Solve the
                # constraints once, after writing the new closed-loop torques.
                if self.config.split_step:
                    self.meter.call("step1", self.mj.mj_step1, self.model, self.data)
                    self.controller(action, index == 0)
                    self.meter.call("step2", self.mj.mj_step2, self.model, self.data)
                    continue
                if not self.config.coalesce_forward or not self.robot.controller.new_update:
                    self.sim.forward()
                self.controller(action, index == 0)
                self.sim.step()
            if self.end(action, complete):
                break

    def run(self, actions, complete):
        before = self.env.timestep
        if self.config.backend != "reference":
            self._check_profile()
        with self._physics_options():
            if self.timers:
                with self.timers.measure():
                    self.meter.call("advance", self._advance, actions, complete)
            else:
                self.meter.call("advance", self._advance, actions, complete)
        completed = self.env.timestep - before
        self.meter.count("chunks")
        self.meter.count("controls", completed)
        self.meter.count("physics_substeps", completed * self.substeps)
        self.meter.count("skipped_after_terminal", len(actions) - completed)
