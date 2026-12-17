"""Portable LIBERO physical state, independent of rendering and worker transport."""

import random
from dataclasses import dataclass

from roboareal.states import digest

CONTROLLER_FIELDS = ("initial_joint", "goal_pos", "goal_ori", "kp", "kd")
# After set_init_state, the first set_goal may still consume a sample from
# before reset. Recomputing it unconditionally changes the first torque.
OSC_SAMPLE = (
    "ee_pos",
    "ee_ori_mat",
    "ee_pos_vel",
    "ee_ori_vel",
    "joint_pos",
    "joint_vel",
    "J_pos",
    "J_ori",
    "J_full",
    "mass_matrix",
)


@dataclass
class EpisodeState:
    """Task bookkeeping that is absent from MuJoCo's integration vector."""

    reward: float = 0.0
    success: bool = False
    terminal: bool = False
    contacts: int = 0
    gripper_contacts: int = 0
    inside_chunk: bool = False

    @classmethod
    def from_snapshot(cls, state, *, horizon, terminal):
        step = state["step"]
        success = state["success"]
        inside = state.get("inside_chunk", False)
        if (
            type(step) is not int
            or not 0 <= step <= horizon
            or type(success) is not bool
            or type(inside) is not bool
            or (inside and terminal)
            or state["terminal"] is not terminal
            or (success or step >= horizon) != terminal
        ):
            raise ValueError("Mismatched live or terminal LIBERO checkpoint")
        return cls(
            reward=state["reward"],
            success=success,
            terminal=terminal,
            contacts=state["contacts"],
            gripper_contacts=state["gripper_contacts"],
            inside_chunk=inside,
        )


class PandaCheckpoint:
    """Read and reinstall one world's physics, controller and random streams."""

    def __init__(self, env, *, mj, np):
        self.env = env
        (self.robot,) = env.robots
        self.mj, self.np = mj, np
        self.model = env.sim.model._model
        self.data = env.sim.data._data
        self.spec = mj.mjtState.mjSTATE_INTEGRATION
        self.size = mj.mj_stateSize(self.model, self.spec)

    def _controller_sample(self, controller):
        if controller.new_update:
            return None
        # NumPy may dispatch different reductions on C and Fortran arrays.
        # A changed Jacobian stride can alter a subsequent contact decision.
        arrays = {name: self.np.asarray(getattr(controller, name)) for name in OSC_SAMPLE}
        return {
            "values": {name: value.tolist() for name, value in arrays.items()},
            "column_major": [
                name
                for name, value in arrays.items()
                if value.flags.f_contiguous and not value.flags.c_contiguous
            ],
        }

    def _random_state(self):
        name, values, offset, has_gauss, cached = self.np.random.get_state()
        return {"numpy": [name, values.tolist(), offset, has_gauss, cached], "python": random.getstate()}

    def snapshot(self, contract, episode):
        if episode is None:
            raise ValueError("Reset or restore before saving")
        np = self.np
        vector = np.empty(self.size, dtype=np.float64)
        self.mj.mj_getState(self.model, self.data, vector, self.spec)
        if not np.isfinite(vector).all():
            raise ValueError("Nonfinite integration state")
        controller = self.robot.controller
        physical = {
            "vector": vector.tolist(),
            "terminal": episode.terminal,
            "reward": episode.reward,
            "success": episode.success,
            "step": self.env.timestep,
            "cur_time": self.env.cur_time,
            "contacts": episode.contacts,
            "gripper_contacts": episode.gripper_contacts,
            "fixtures": {"pos": self.model.body_pos.tolist(), "quat": self.model.body_quat.tolist()},
            "controller": {k: np.asarray(getattr(controller, k)).tolist() for k in CONTROLLER_FIELDS},
            "controller_cache": self._controller_sample(controller),
            "gripper": self.robot.gripper.current_action.tolist(),
            "rng": self._random_state(),
        }
        if episode.inside_chunk:
            physical["inside_chunk"] = True
        return {"contract": contract, "physical": physical}

    def _restore_integration(self, state):
        np = self.np
        vector = np.asarray(state["vector"], dtype=np.float64)
        if vector.shape != (self.size,) or not np.isfinite(vector).all():
            raise ValueError("Invalid integration state")
        self.model.body_pos[:] = state["fixtures"]["pos"]
        self.model.body_quat[:] = state["fixtures"]["quat"]
        self.mj.mj_setState(self.model, self.data, vector, self.spec)
        self.env.sim.forward()
        # mj_forward refreshes kinematics, but also updates the solver warm
        # start. Put back the saved integration vector before the next step.
        self.mj.mj_setState(self.model, self.data, vector, self.spec)

    def _restore_controller(self, state):
        np = self.np
        controller = self.robot.controller
        for name in CONTROLLER_FIELDS:
            setattr(controller, name, np.asarray(state["controller"][name], dtype=np.float64))
        sample = state["controller_cache"]
        controller.new_update = sample is None
        if sample is not None:
            for name in OSC_SAMPLE:
                order = "F" if name in sample["column_major"] else "C"
                value = np.asarray(sample["values"][name], dtype=np.float64, order=order)
                setattr(controller, name, value)
        self.robot.gripper.current_action = np.asarray(state["gripper"], dtype=np.float64)

    def _restore_random_state(self, rng):
        version, values, gaussian = rng["python"]
        random.setstate((version, tuple(values), gaussian))
        name, values, *rest = rng["numpy"]
        self.np.random.set_state((name, self.np.asarray(values, dtype=self.np.uint32), *rest))

    def restore(self, snapshot, *, contract, terminal):
        if snapshot["contract"] != contract:
            raise ValueError("Incompatible LIBERO model or controls")
        state = snapshot["physical"]
        episode = EpisodeState.from_snapshot(state, horizon=self.env.horizon, terminal=terminal)
        self._restore_integration(state)
        self._restore_controller(state)
        self.env.timestep = state["step"]
        self.env.cur_time = state["cur_time"]
        self.env.done = terminal
        self._restore_random_state(state["rng"])
        installed = digest(self.snapshot(contract, episode))
        if installed != digest(snapshot):
            raise ValueError("LIBERO state changed at restore")
        return episode, {"verified": True, "digest": installed, "replayed_steps": 0}
