"""Checkpoint a stock LIBERO Panda at whole control steps, including solver warm starts."""

import base64
import hashlib
import io
import os
from pathlib import Path
import random

from roboareal.capabilities import CapabilityOffer
from roboareal.states import digest


CAMERAS = ("agentview", "robot0_eye_in_hand")
SPATIAL = tuple(f"libero_spatial/pick_up_the_black_bowl_{location}_and_place_it_on_the_plate"
                for location in ("from_table_center", "next_to_the_cookie_box", "on_the_ramekin"))
# Tested single-arm tasks. Freezing the profile avoids pretending that arbitrary
# custom sensors, plugins and controller interpolators are checkpointable.
PROFILES = (
    "libero_goal/put_the_bowl_on_the_plate",
    "libero_goal/push_the_plate_to_the_front_of_the_stove",
    "libero_goal/open_the_middle_drawer_of_the_cabinet",
) + SPATIAL
CONTROLLER = ("initial_joint", "goal_pos", "goal_ori", "kp", "kd")
# A reset can leave OSC with a valid sample from before set_init_state.
# Its first set_goal() uses that cache when new_update is false. Refreshing
# unconditionally on restore changes the very first torque command.
OSC_CACHE = ("ee_pos", "ee_ori_mat", "ee_pos_vel", "ee_ori_vel", "joint_pos", "joint_vel",
             "J_pos", "J_ori", "J_full", "mass_matrix")


def environment(slot, gpu, *, task=SPATIAL[0], size=224):
    os.environ.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", MUJOCO_EGL_DEVICE_ID=str(gpu))
    if task not in PROFILES or not 64 <= size <= 512:
        raise ValueError("Unsupported LIBERO profile or camera size")
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    import robosuite
    import mujoco as mj
    import numpy as np
    from PIL import Image

    bddl = Path(get_libero_path("bddl_files"))/(task+".bddl")
    np.random.seed(0)
    random.seed(0)
    wrapper = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=size, camera_widths=size,
                                  hard_reset=False, use_camera_obs=False, control_freq=20, horizon=500)
    env = wrapper.env
    sim = env.sim
    robot, = env.robots
    initial_gripper = robot.gripper.current_action.copy()
    ctrl = robot.controller
    if ctrl.interpolator_pos or ctrl.interpolator_ori or env.action_dim != 7:
        raise ValueError("Expected seven-axis Panda OSC_POSE without interpolation")
    model, data = sim.model._model, sim.data._data
    spec = mj.mjtState.mjSTATE_INTEGRATION
    state_size = mj.mj_stateSize(model, spec)
    contract = dict(task=task, simulator="libero", mujoco=mj.__version__, robosuite=robosuite.__version__,
                    bddl=hashlib.sha256(bddl.read_bytes()).hexdigest(), state_size=state_size,
                    model=hashlib.sha256(env.model.get_xml().encode()).hexdigest(),
                    control="OSC_POSE", hz=20, horizon=500, codec=3, cameras=list(CAMERAS), size=size)
    ready = False
    done = success = False
    reward = 0.
    contacts = 0
    gripper_contacts = 0
    fingers = {model.geom(name).id for name in robot.gripper.contact_geoms}
    # Only contacts with movable, non-robot objects count for the branch audit.
    movable = {idx for idx in range(model.ngeom)
               if model.body_dofnum[model.geom_bodyid[idx]] > 0
               and not (model.body(int(model.geom_bodyid[idx])).name or "").startswith(("robot", "gripper"))}

    def image(camera):
        rgb = sim.render(width=size, height=size, camera_name=camera)
        stream = io.BytesIO()
        Image.fromarray(rgb[::-1]).save(stream, format="JPEG", quality=90)
        return base64.b64encode(stream.getvalue()).decode()

    def observation():
        return dict(images={name: image(name) for name in CAMERAS}, tcp=data.site_xpos[robot.eef_site_id].tolist(),
                    joint_positions=data.qpos[robot._ref_joint_pos_indexes].tolist(),
                    gripper=data.qpos[robot._ref_gripper_joint_pos_indexes].tolist(), step=env.timestep,
                    reward=reward, success=success, terminated=done)

    def snapshot():
        vector = np.empty(state_size, dtype=np.float64)
        mj.mj_getState(model, data, vector, spec)
        if not np.isfinite(vector).all():
            raise ValueError("Nonfinite integration state")
        name, values, offset, has_gauss, cached = np.random.get_state()
        osc = None
        if not ctrl.new_update:
            # NumPy can dispatch different reductions for C and Fortran arrays.
            # Losing the Jacobian layout changed a recorded control after reset.
            arrays = {k: np.asarray(getattr(ctrl, k)) for k in OSC_CACHE}
            osc = dict(values={k: a.tolist() for k, a in arrays.items()},
                       column_major=[k for k, a in arrays.items()
                                     if a.flags.f_contiguous and not a.flags.c_contiguous])
        return dict(contract=contract, physical=dict(vector=vector.tolist(), terminal=done, reward=reward,
                    success=success, step=env.timestep, cur_time=env.cur_time, contacts=contacts,
                    gripper_contacts=gripper_contacts,
                    fixtures=dict(pos=model.body_pos.tolist(), quat=model.body_quat.tolist()),
                    controller={k: np.asarray(getattr(ctrl, k)).tolist() for k in CONTROLLER},
                    controller_cache=osc,
                    gripper=robot.gripper.current_action.tolist(),
                    rng=dict(numpy=[name, values.tolist(), offset, has_gauss, cached], python=random.getstate())))

    def reset(seed, initial=None):
        nonlocal ready, reward, done, success, ctrl, contacts, gripper_contacts
        np.random.seed(seed)
        random.seed(seed)
        wrapper.seed(seed)
        # Use the environment directly. The outer compatibility wrapper
        # catches reset errors indefinitely on some releases.
        # robosuite 1.4 resets joint positions but leaves the gripper command
        # integrator at its previous value. Restore its actual constructor
        # value (the first command can even change the shape of this array).
        robot.gripper.current_action = initial_gripper.copy()
        env.reset()
        ctrl = robot.controller
        if initial is not None:
            values = np.asarray(initial, dtype=np.float64)
            if values.shape != sim.get_state().flatten().shape or not np.isfinite(values).all():
                raise ValueError("Incompatible demonstration state")
            wrapper.set_init_state(values)
        sim.forward()
        gripper_contacts = 0
        ready, reward, done, success, contacts = True, 0., False, False, 0

    def restore(state):
        nonlocal reward, done, success, contacts, gripper_contacts
        if state["contract"] != contract:
            raise ValueError("Incompatible LIBERO model or controls")
        s = state["physical"]
        if s["terminal"] or s["success"] or not 0 <= s["step"] < env.horizon:
            raise ValueError("Expected a live decision")
        if not ready:
            reset(0)
        vector = np.asarray(s["vector"], dtype=np.float64)
        if vector.shape != (state_size,) or not np.isfinite(vector).all():
            raise ValueError("Invalid integration state")
        model.body_pos[:] = s["fixtures"]["pos"]
        model.body_quat[:] = s["fixtures"]["quat"]
        mj.mj_setState(model, data, vector, spec)
        sim.forward()
        # mj_forward rebuilds derived kinematics. Keep the saved warm start.
        mj.mj_setState(model, data, vector, spec)
        for k in CONTROLLER:
            setattr(ctrl, k, np.asarray(s["controller"][k], dtype=np.float64))
        cached = s["controller_cache"]
        ctrl.new_update = cached is None
        if cached is not None:
            for k in OSC_CACHE:
                order = "F" if k in cached["column_major"] else "C"
                setattr(ctrl, k, np.asarray(cached["values"][k], dtype=np.float64, order=order))
        robot.gripper.current_action = np.asarray(s["gripper"], dtype=np.float64)
        env.timestep, env.cur_time, env.done = s["step"], s["cur_time"], False
        done, success, reward, contacts = False, False, s["reward"], s["contacts"]
        gripper_contacts = s["gripper_contacts"]
        version, values, gaussian = s["rng"]["python"]
        random.setstate((version, tuple(values), gaussian))
        name, values, *rest = s["rng"]["numpy"]
        np.random.set_state((name, np.asarray(values, dtype=np.uint32), *rest))
        check = digest(snapshot())
        if check != digest(state):
            raise ValueError("LIBERO state changed at restore")
        return dict(verified=True, digest=check, replayed_steps=0)

    class LiberoEnvironment:
        capabilities = CapabilityOffer(2, frozenset({
            "snapshot", "restore", "fork", "rng", "controller_state", "pending_ops", "migrate", "serialize",
        }), metadata={"strategy": "integration", "isolated_replay": True, "deterministic_transitions": True})

        @property
        def contract(self):
            return contract

        def reset(self, seed, options):
            if options.get("task", task) != task:
                raise ValueError("Mismatched LIBERO profile")
            reset(int(seed), options.get("initial"))
            return self.observe()

        def restore(self, state):
            return restore(state)

        def observe(self):
            if not ready:
                raise ValueError("Reset or restore before observing")
            return observation()

        def snapshot(self):
            if not ready:
                raise ValueError("Reset or restore before saving")
            return snapshot()

        def step(self, action):
            nonlocal reward, done, success, contacts, gripper_contacts
            if not ready or done:
                raise ValueError("Expected a live decision")
            actions = np.atleast_2d(np.asarray(action, dtype=np.float64))
            if (actions.ndim != 2 or not 1 <= len(actions) <= 100 or actions.shape[1] != 7
                    or not np.isfinite(actions).all() or np.max(np.abs(actions)) > 1):
                raise ValueError("Expected one to 100 normalized seven-dimensional OSC controls")
            for action in actions:
                _, score, _, _ = wrapper.step(action)
                contacts += int(data.ncon)
                gripper_contacts += int(any((a in fingers and b in movable) or (b in fingers and a in movable)
                                             for a, b in data.contact.geom))
                reward += float(score)
                success = bool(wrapper.check_success())
                done = success or env.timestep >= env.horizon
                if done:
                    break
            sim.forward()
            return observation()

        def close(self):
            wrapper.close()

    return LiberoEnvironment()
