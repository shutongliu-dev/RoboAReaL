"""Headless benchmark instrumentation. Keep raw feedback off the normal worker path."""

from hashlib import sha256

from .execution import Execution
from .worker import environment

DOFS = 7
TICKS = 25
SAMPLE_BYTES = DOFS * 8


class TorqueAudit:
    """Record the seven raw torques after each feedback call, before any clipping."""

    def __init__(self, slot, gpu, *, role, execution, **kwargs):
        config = Execution.parse(execution)
        if role != "physics" or config.backend == "native_osc":
            raise ValueError("Torque audit requires a headless controller called on every tick")
        self.world = environment(slot, gpu, role=role, execution=config, **kwargs)
        self.contract = self.world.contract
        self.samples = bytearray()
        # A reset may replace the controller. Hook its caller on this world only.
        if config.backend == "reference":
            self.owner, self.name = self.world.env, "_pre_action"
        else:
            self.owner, self.name = self.world.executor, "controller"
        self.original = getattr(self.owner, self.name)
        setattr(self.owner, self.name, self._record)

    def _record(self, *args, **kwargs):
        result = self.original(*args, **kwargs)
        np = self.world.executor.np
        raw = np.asarray(self.world.robot.controller.torques, dtype="<f8")
        if raw.shape != (DOFS,) or not np.isfinite(raw).all():
            raise ValueError("Expected seven finite Panda feedback torques")
        self.samples.extend(raw.tobytes())
        return result

    def reset(self, seed, options):
        observation = self.world.reset(seed, options)
        self.samples.clear()
        return observation

    def step(self, action):
        observation = self.world.step(action)
        expected = observation["step"] * TICKS * SAMPLE_BYTES
        if len(self.samples) != expected:
            raise RuntimeError("Missing or duplicated torque samples")
        return observation

    def snapshot(self):
        # This worker is only used by dynamics_bench. Observations and the
        # physical checkpoint retain their ordinary schemas.
        return dict(self.world.snapshot(), torque_bytes=bytes(self.samples))

    def close(self):
        setattr(self.owner, self.name, self.original)
        self.world.close()


def compare_torques(reference, candidate):
    """Compare signed bit patterns directly. Persist only digests and the first mismatch."""
    streams = []
    for row in (reference, candidate):
        raw = row.pop("torque_bytes")
        ticks = row["controls"] * TICKS
        if not ticks or len(raw) != ticks * SAMPLE_BYTES:
            raise ValueError("A complete feedback trace is required for each trajectory")
        streams.append(raw)
        row.update(ticks=ticks, torque_sha256=sha256(raw).hexdigest())
    left, right = streams
    if left == right:
        return None
    size = min(len(left), len(right))
    offset = next((i for i in range(size) if left[i] != right[i]), size)
    tick, byte = divmod(offset, SAMPLE_BYTES)
    control, substep = divmod(tick, TICKS)
    return dict(control=control, substep=substep, joint=byte // 8 if offset < size else None)
