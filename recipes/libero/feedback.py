"""Fixed-gain Panda feedback. Imported only by an opt-in LIBERO simulator."""

import numpy as np
import robosuite
from numba import config, njit
from robosuite import macros
from robosuite.utils.control_utils import nullspace_torques, opspace_matrices, orientation_error


@njit(cache=True, fastmath=False)
def _torques(target, pose, dynamics, joints, uncoupled):
    """Fuse array operations around the same three robosuite numerical kernels."""
    goal_pos, goal_ori, kp, kd = target
    position, orientation, linear, angular = pose
    mass, jacobian, translation, rotation = dynamics
    initial, qpos, qvel, bias = joints

    error = orientation_error(goal_ori, orientation)
    force = (goal_pos - position) * kp[:3] + (-linear) * kd[:3]
    moment = error * kp[3:] + (-angular) * kd[3:]
    full, xyz, rot, null = opspace_matrices(mass, jacobian, translation, rotation)
    if uncoupled:
        wrench = np.concatenate((np.dot(xyz, force), np.dot(rot, moment)))
    else:
        wrench = np.dot(full, np.concatenate((force, moment)))

    # Keep the two additions distinct, including the bias before the nullspace term.
    torque = np.dot(jacobian.T, wrench) + bias
    torque += nullspace_torques(mass, null, initial, qpos, qvel)
    return torque


class FusedOSC:
    """Use the controller installed by the last reset, including any restored sample."""

    def __init__(self):
        if robosuite.__version__ not in ("1.4.0", "1.4.1") or not macros.ENABLE_NUMBA or config.DISABLE_JIT:
            raise ValueError("Fused OSC requires robosuite 1.4.0 or 1.4.1 with Numba enabled")
        self.checked = False

    def __call__(self, ctrl):
        if ctrl.new_update:
            raise RuntimeError("Fused OSC needs a refreshed kinematic sample")
        torque = _torques(
            (ctrl.goal_pos, ctrl.goal_ori, ctrl.kp, ctrl.kd),
            (ctrl.ee_pos, ctrl.ee_ori_mat, ctrl.ee_pos_vel, ctrl.ee_ori_vel),
            (ctrl.mass_matrix, ctrl.J_full, ctrl.J_pos, ctrl.J_ori),
            (ctrl.initial_joint, ctrl.joint_pos, ctrl.joint_vel, ctrl.torque_compensation),
            ctrl.uncoupling,
        )
        if not self.checked:
            # Different BLAS builds can round a small matrix-vector product
            # differently. Reject an incompatible first sample before actuation.
            reference = ctrl.run_controller()
            if not np.isfinite(torque).all() or torque.tobytes() != reference.tobytes():
                raise RuntimeError("Fused OSC disagrees with robosuite on the first feedback sample")
            self.checked = True
        ctrl.torques = torque
        ctrl.new_update = True
        return torque
