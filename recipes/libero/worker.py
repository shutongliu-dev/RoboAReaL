"""LIBERO Panda environment. Import simulator dependencies only in a launched worker."""

import base64
import hashlib
import io
import os
import random
import sys
from pathlib import Path

from roboareal.capabilities import CapabilityOffer
from roboareal.simulation.controls import (
    RESET_VIEW,
    check_view,
    is_chunk,
    requested_view,
)
from roboareal.simulation.profiling import StageMeter

from .assets import physics_assets
from .checkpoint import EpisodeState, PandaCheckpoint
from .execution import Execution, Executor

CAMERAS = ("agentview", "robot0_eye_in_hand")
SPATIAL = tuple(
    f"libero_spatial/pick_up_the_black_bowl_{location}_and_place_it_on_the_plate"
    for location in ("from_table_center", "next_to_the_cookie_box", "on_the_ramekin")
)
GOAL = (
    "libero_goal/put_the_bowl_on_the_plate",
    "libero_goal/push_the_plate_to_the_front_of_the_stove",
    "libero_goal/open_the_middle_drawer_of_the_cabinet",
)
PROFILES = GOAL + SPATIAL
CONTROL_HZ = 20
HORIZON = 500
MAX_CONTROLS = 100
CONTROL_WIDTH = 7
MAX_RENDER_BATCH = 4


def environment(slot, gpu, *, task=SPATIAL[0], size=224, execution=None, role="local"):
    """Build one simulator in its owning process, with EGL configured before import."""
    config = Execution.parse(execution)
    if role not in ("local", "physics", "renderer"):
        raise ValueError("Unknown LIBERO worker role")
    if task not in PROFILES or type(size) is not int or not 64 <= size <= 512:
        raise ValueError("Unsupported LIBERO profile or camera size")
    if config.strip_visual_assets and (role == "local" or task not in SPATIAL):
        raise ValueError("Visual asset stripping requires separate LIBERO Spatial physics and camera workers")

    os.environ.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", MUJOCO_EGL_DEVICE_ID=str(gpu))
    import numpy as np
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from libero.libero.envs.env_wrapper import ControlEnv

    bddl = Path(get_libero_path("bddl_files")) / (task + ".bddl")
    np.random.seed(0)
    random.seed(0)
    factory = ControlEnv if role == "physics" else OffScreenRenderEnv
    with physics_assets(role == "physics" and config.strip_visual_assets):
        wrapper = factory(
            bddl_file_name=str(bddl),
            camera_heights=size,
            camera_widths=size,
            has_offscreen_renderer=role != "physics",
            hard_reset=False,
            use_camera_obs=False,
            control_freq=CONTROL_HZ,
            horizon=HORIZON,
        )
    try:
        return LiberoEnvironment(wrapper, task=task, bddl=bddl, size=size, config=config, role=role)
    except BaseException:
        wrapper.close()
        raise


def _capabilities(role, config):
    features = {
        "snapshot",
        "restore",
        "fork",
        "rng",
        "controller_state",
        "pending_ops",
        "migrate",
        "serialize",
    }
    return CapabilityOffer(
        2,
        frozenset(features),
        metadata={
            "strategy": "integration",
            "isolated_replay": True,
            "deterministic_transitions": role != "renderer",
            "control_chunks_v1": True,
            "state_projection_v1": True,
            "max_controls": MAX_CONTROLS,
            "control_width": CONTROL_WIDTH,
            "control_bound": 1,
            "terminal_restore": True,
            "bundled_reads": config.bundle_reads and role != "renderer",
            "deterministic_images": role != "physics",
            "render_batch": role == "renderer",
        },
    )


def _contract(codec, task, bddl, size, config):
    import mujoco as mj
    import robosuite

    contract = {
        "task": task,
        "simulator": "libero",
        "mujoco": mj.__version__,
        "robosuite": robosuite.__version__,
        "bddl": hashlib.sha256(bddl.read_bytes()).hexdigest(),
        "state_size": codec.size,
        "model": hashlib.sha256(codec.env.model.get_xml().encode()).hexdigest(),
        "control": "OSC_POSE",
        "hz": CONTROL_HZ,
        "horizon": HORIZON,
        "codec": 3,
        "cameras": list(CAMERAS),
        "size": size,
    }
    if execution := config.physics_contract():
        contract["execution"] = execution
    return contract


def _record_model(meter, role, model):
    if not meter.enabled:
        return
    meter.count(role + "_workers")
    meter.count(role + "_model_bytes", int(model.nbuffer))
    meter.count(role + "_texture_bytes", int(model.tex_data.nbytes))
    meter.count(role + "_meshes", int(model.nmesh))
    meter.count(role + "_geoms", int(model.ngeom))
    if sys.platform.startswith("linux"):
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        meter.count(role + "_startup_peak_rss_bytes", peak)


def _movable_geoms(model):
    """Non-robot geometry on moving bodies, used only for the contact audit."""
    movable = set()
    for geom, body in enumerate(model.geom_bodyid):
        if model.body_dofnum[body] > 0:
            name = model.body(int(body)).name or ""
            if not name.startswith(("robot", "gripper")):
                movable.add(geom)
    return movable


class LiberoEnvironment:
    """Own one live or sealed world. The executor advances it and the codec restores it."""

    def __init__(self, wrapper, *, task, bddl, size, config, role):
        import mujoco as mj
        import numpy as np

        self.wrapper = wrapper
        self.env = wrapper.env
        self.sim = self.env.sim
        (self.robot,) = self.env.robots
        self.initial_gripper = self.robot.gripper.current_action.copy()
        controller = self.robot.controller
        if controller.interpolator_pos or controller.interpolator_ori or self.env.action_dim != CONTROL_WIDTH:
            raise ValueError("Expected seven-axis Panda OSC_POSE without interpolation")

        self.config, self.role, self.size = config, role, size
        self.episode = None
        self.frames = {}
        self.meter = StageMeter(config.profile)
        self.codec = PandaCheckpoint(self.env, mj=mj, np=np)
        self.data = self.sim.data._data
        model = self.sim.model._model
        if role == "physics" and config.strip_visual_assets and model.ntex:
            raise ValueError("The headless scene retained unexpected texture data")
        _record_model(self.meter, role, model)
        self.contract = _contract(self.codec, task, bddl, size, config)
        self.capabilities = _capabilities(role, config)
        self.fingers = {model.geom(name).id for name in self.robot.gripper.contact_geoms}
        self.movable = _movable_geoms(model)
        self.executor = None if role == "renderer" else Executor(wrapper, mj, np, config, self.meter)

    def _reset(self, seed, initial=None):
        import numpy as np

        self.frames.clear()
        np.random.seed(seed)
        random.seed(seed)
        self.wrapper.seed(seed)
        # The compatibility wrapper can retry reset indefinitely. Robosuite
        # also leaves the previous gripper integrator and its shape in place.
        self.robot.gripper.current_action = self.initial_gripper.copy()
        self.env.reset()
        if initial is not None:
            values = np.asarray(initial, dtype=np.float64)
            if values.shape != self.sim.get_state().flatten().shape or not np.isfinite(values).all():
                raise ValueError("Incompatible demonstration state")
            self.wrapper.set_init_state(values)
        self.sim.forward()
        self.episode = EpisodeState()

    def reset(self, seed, options):
        task = self.contract["task"]
        if options.get("task", task) != task:
            raise ValueError("Mismatched LIBERO profile")
        view = check_view(options.get(RESET_VIEW, "full"))
        self.meter.call("reset", self._reset, int(seed), options.get("initial"))
        return self.observe_view(view)

    def snapshot(self):
        return self.meter.call("snapshot", self.codec.snapshot, self.contract, self.episode)

    def _install(self, state, *, terminal):
        if self.episode is None:
            self._reset(0)
        self.frames.clear()
        self.episode, receipt = self.codec.restore(state, contract=self.contract, terminal=terminal)
        return receipt

    def restore(self, state):
        return self.meter.call("restore", self._install, state, terminal=False)

    def restore_terminal(self, state):
        return self.meter.call("restore_terminal", self._install, state, terminal=True)

    def readback_view(self):
        return "progress" if self.episode.inside_chunk else "state"

    def _image(self, camera):
        if camera in self.frames:
            self.meter.count("camera_cache_hits")
            return self.frames[camera]

        from PIL import Image

        rgb = self.meter.call(
            "render", self.sim.render, width=self.size, height=self.size, camera_name=camera
        )
        with self.meter.span("jpeg"):
            stream = io.BytesIO()
            Image.fromarray(rgb[::-1]).save(stream, format="JPEG", quality=90)
            encoded = stream.getvalue()
        self.meter.count("jpeg_bytes", len(encoded))
        frame = self.meter.call("base64", base64.b64encode, encoded).decode()
        if self.config.cache_render:
            self.frames[camera] = frame
        return frame

    def observe(self):
        return self.observe_view("full")

    def observe_view(self, view):
        check_view(view)
        episode = self.episode
        if episode is None or (episode.inside_chunk and view != "progress"):
            raise ValueError("A decision observation requires a complete control boundary")
        self.meter.count("observations_" + view)
        result = dict(
            step=self.env.timestep,
            reward=episode.reward,
            success=episode.success,
            terminated=episode.terminal,
        )
        if view == "progress":
            return result
        if view == "full" and self.role != "physics":
            result["images"] = {name: self._image(name) for name in CAMERAS}
        with self.meter.span("proprioception"):
            result.update(
                tcp=self.data.site_xpos[self.robot.eef_site_id].tolist(),
                joint_positions=self.data.qpos[self.robot._ref_joint_pos_indexes].tolist(),
                gripper=self.data.qpos[self.robot._ref_gripper_joint_pos_indexes].tolist(),
            )
        return result

    def render_batch(self, states):
        if (
            self.role != "renderer"
            or not isinstance(states, list)
            or not 1 <= len(states) <= MAX_RENDER_BATCH
        ):
            raise ValueError("Expected up to four snapshots on a dedicated render worker")
        results = []
        for state in states:
            receipt = self.meter.call(
                "render_restore", self._install, state, terminal=state["physical"]["terminal"]
            )
            results.append(dict(digest=receipt["digest"], observation=self.observe()))
        return results

    def _complete(self, score, succeeded):
        episode = self.episode
        episode.contacts += int(self.data.ncon)
        episode.gripper_contacts += int(
            any(
                (a in self.fingers and b in self.movable) or (b in self.fingers and a in self.movable)
                for a, b in self.data.contact.geom
            )
        )
        episode.reward += float(score)
        episode.success = succeeded
        episode.terminal = succeeded or self.env.timestep >= self.env.horizon
        return episode.terminal

    def step(self, action):
        import numpy as np

        episode = self.episode
        if episode is None or episode.terminal or self.executor is None:
            raise ValueError("Expected a live decision")
        view = requested_view(action)
        controls = action["controls"] if is_chunk(action) else action
        rows = np.atleast_2d(np.asarray(controls, dtype=np.float64))
        if (
            rows.ndim != 2
            or not 1 <= len(rows) <= MAX_CONTROLS
            or rows.shape[1] != CONTROL_WIDTH
            or not np.isfinite(rows).all()
            or np.max(np.abs(rows)) > 1
        ):
            raise ValueError("Expected one to 100 normalized seven-dimensional OSC controls")
        self.frames.clear()
        self.executor.run(rows, self._complete)
        episode.inside_chunk = view == "progress" and not episode.terminal
        # An internal split must never add a solver or warm-start update.
        if not episode.inside_chunk:
            self.sim.forward()
        return self.observe_view("full" if episode.terminal else view)

    def drain_simulation_profile(self):
        return self.meter.drain()

    def close(self):
        if self.executor is not None:
            self.executor.close()
        self.frames.clear()
        self.wrapper.close()
