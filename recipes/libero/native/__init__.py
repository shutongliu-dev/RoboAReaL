"""Explicitly built, optional native control stepping. No JIT or package installs."""

from functools import partial

EXECUTION_API = 2


class NativeChunk:
    def __init__(self, executor):
        try:
            from . import _chunk
        except ImportError as exc:
            raise RuntimeError(
                "Build the LIBERO extension in the worker interpreter with "
                "python -m recipes.libero.native.build (add --osc for native_osc)"
            ) from exc

        self.executor = executor
        self.osc = executor.config.backend == "native_osc"
        if getattr(_chunk, "execution_api", None) != EXECUTION_API:
            raise RuntimeError("Rebuild the native extension after updating RoboAReaL")
        if self.osc and not _chunk.has_osc:
            raise RuntimeError("native_osc requires a build with --osc")
        if _chunk.mujoco_version != executor.mj.mj_version():
            raise RuntimeError("MuJoCo headers, runtime and Python wheel must have the same version")
        if executor.config.rigid_pipeline and _chunk.mujoco_version != 3009000:
            raise ValueError("rigid_pipeline requires MuJoCo 3.9.0")
        self.native = _chunk

    def _panda(self):
        # The wrapper can replace the controller at reset. Rebind once per
        # chunk, after reset, using actual model IDs rather than assuming order.
        robot = self.executor.robot
        ctrl, gripper = robot.controller, robot.gripper
        if (type(gripper).__name__ != "PandaGripper" or ctrl.joint_dim != 7
                or len(gripper.actuators) != 2 or gripper.dof != 1):
            raise ValueError("Native OSC supports the standard seven-joint Panda and PandaGripper only")
        sim = self.executor.sim
        low, high = robot.torque_limits
        return dict(site=sim.model.site_name2id(ctrl.eef_name),
                    qpos=list(map(int, ctrl.qpos_index)), qvel=list(map(int, ctrl.qvel_index)),
                    arm=list(map(int, robot._ref_joint_actuator_indexes)),
                    grip=[sim.model.actuator_name2id(name) for name in gripper.actuators],
                    speed=float(gripper.speed), low=low, high=high, uncoupled=bool(ctrl.uncoupling),
                    initial=ctrl.initial_joint, kp=ctrl.kp, kd=ctrl.kd)

    def _goal(self):
        robot = self.executor.robot
        ctrl = robot.controller
        return ctrl.goal_pos, ctrl.goal_ori, robot.gripper.current_action

    def _finish(self, torque, grip):
        robot = self.executor.robot
        robot.torques = self.executor.np.asarray(torque)
        robot.gripper.current_action = self.executor.np.asarray(grip)
        # The next set_goal refreshes kinematics, Jacobians, velocity and mass.
        robot.controller.new_update = True

    def run(self, actions, complete):
        ex = self.executor
        timings = self.native.advance(
            ex.model, ex.data, actions, ex.substeps, ex.begin, ex.controller,
            partial(ex.end, complete=complete), ex.config.coalesce_forward,
            bool(ex.robot.controller.new_update), ex.config.profile, ex.config.split_step,
            ex.config.rigid_pipeline,
            self._panda() if self.osc else None, self._goal, self._finish,
        )
        for name, (ns, calls) in timings.items():
            ex.meter.add(name, ns, calls)
