"""Compute the stock OSC inputs using one site Jacobian and an arm-only inertia gather."""


class ArmKinematics:
    """A single robot's scratch space. The controller's arrays remain independent."""

    def __init__(self, mj, np, sim, ctrl):
        self.mj, self.np, self.sim = mj, np, sim
        self.model, self.data = sim.model._model, sim.data._data
        self.site = sim.model.site_name2id(ctrl.eef_name)
        self.qpos = np.asarray(ctrl.qpos_index, dtype=np.intp)
        self.qvel = np.asarray(ctrl.qvel_index, dtype=np.intp)
        if (
            self.site < 0
            or self.qpos.shape != (7,)
            or self.qvel.shape != (7,)
            or len(set(self.qvel)) != 7
            or min(self.qvel) < 0
            or max(self.qvel) >= self.model.nv
        ):
            raise ValueError("Expected a seven-DOF arm with a valid end-effector site")
        self.linear = np.empty((3, self.model.nv))
        self.angular = np.empty_like(self.linear)
        # qM packs the diagonal followed by the chain of ancestors of each
        # DOF. Unrelated rows/columns such as free objects are not needed.
        self.index = np.full((7, 7), -1, dtype=np.intp)
        arm = {int(dof): col for col, dof in enumerate(self.qvel)}
        for row, dof in enumerate(self.qvel):
            cursor = int(self.model.dof_Madr[dof])
            while dof >= 0:
                if dof in arm:
                    col = arm[dof]
                    self.index[row, col] = self.index[col, row] = cursor
                dof = self.model.dof_parentid[dof]
                cursor += 1
        if self.index.max() >= len(self.data.qM):
            raise ValueError("Incompatible MuJoCo inertia layout")
        self.empty = self.index < 0
        self.sparse = bool(self.empty.any())

    def refresh(self, ctrl, *, forwarded=False):
        if not ctrl.new_update:
            return
        np, data = self.np, self.data
        if not forwarded:
            self.sim.forward()
        self.mj.mj_jacSite(self.model, data, self.linear, self.angular, self.site)
        ctrl.ee_pos = data.site_xpos[self.site].copy()
        ctrl.ee_ori_mat = data.site_xmat[self.site].reshape(3, 3).copy()
        ctrl.ee_pos_vel = np.dot(self.linear, data.qvel)
        ctrl.ee_ori_vel = np.dot(self.angular, data.qvel)
        ctrl.joint_pos = data.qpos[self.qpos]
        ctrl.joint_vel = data.qvel[self.qvel]
        # Keep the reference strides. BLAS reductions on C vs F layouts can
        # differ at the last bit, enough to change a contact continuation.
        ctrl.J_pos = self.linear[:, self.qvel]
        ctrl.J_ori = self.angular[:, self.qvel]
        ctrl.J_full = np.vstack((ctrl.J_pos, ctrl.J_ori))
        ctrl.mass_matrix = np.asfortranarray(data.qM[self.index])
        if self.sparse:
            ctrl.mass_matrix[self.empty] = 0.0
        ctrl.new_update = False
