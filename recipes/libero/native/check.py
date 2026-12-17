"""Exercise the installed extension without LIBERO data, EGL or a training runtime."""

import json
from contextlib import contextmanager

SCENE = """<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <geom type="plane" size="1 1 0.1"/>
    <body pos="0 0 0.045">
      <joint name="z" type="slide" axis="0 0 1"/>
      <geom type="sphere" size="0.05" mass="1"/>
    </body>
  </worldbody>
  <actuator><motor joint="z"/></actuator>
</mujoco>"""


@contextmanager
def require_rejection(data):
    """Malformed requests must fail before advancing the physics clock."""
    before = data.time
    try:
        yield
    except ValueError as error:
        if data.time != before:
            raise RuntimeError("Invalid input advanced the world") from error
    else:
        raise RuntimeError("Invalid native inputs were accepted")


def check_actuation(mj, np, native):
    # Unequal limits and shuffled actuators catch both address assumptions
    # and accidental changes in the sign, bias or saturation of a finger.
    motors = "".join(f'<motor joint="z" ctrlrange="{-0.03 * (i + 1)} {0.02 * (i + 2)}"/>' for i in range(9))
    model = mj.MjModel.from_xml_string(SCENE.replace('<motor joint="z"/>', motors))
    rows = np.zeros((5, 7))
    rows[:, 6] = [1.0, 0.4, 0.0, -1.0, -0.8]
    ticks = 25
    arm, grip = [4, 0, 8, 6, 1, 2, 3], [7, 5]
    config = dict(actuation_only=True, arm=arm, grip=grip, speed=0.01, fingers=[-0.94, 0.89])
    data = mj.MjData(model)
    expected = np.zeros(model.nu)
    fingers = np.array(config["fingers"])
    count = completed = 0

    def verify():
        if data.ctrl.tobytes() != expected.tobytes():
            raise RuntimeError("Actuator values changed on a physics tick")

    def torque(action, first):
        nonlocal count, fingers
        verify()
        if first != (count % ticks == 0):
            raise RuntimeError("Incorrect Panda policy tick")
        count += 1
        raw = np.linspace(-0.6, 0.6, 7) * np.sin(count)
        expected[arm] = np.clip(raw, *model.actuator_ctrlrange[arm].T)
        fingers = np.clip(fingers + np.array([-1.0, 1.0]) * 0.01 * np.sign(action[6]), -1.0, 1.0)
        low, high = model.actuator_ctrlrange[grip].T
        expected[grip] = 0.5 * (high + low) + 0.5 * (high - low) * fingers
        return raw

    def finish(arm_command, gripper):
        nonlocal completed
        verify()
        if (
            np.asarray(gripper).tobytes() != fingers.tobytes()
            or np.asarray(arm_command).tobytes() != expected[arm].tobytes()
        ):
            raise RuntimeError("Panda state changed at a command boundary")
        completed += 1

    def run(settings):
        return native.advance(
            model,
            data,
            rows,
            ticks,
            begin=lambda: None,
            controller=torque,
            end=lambda _: False,
            pipeline="split",
            profile=True,
            settings=settings,
            finish=finish,
        )

    timings = run(config)
    if completed != len(rows) or count != ticks * len(rows) or timings["actuation"][1] != count:
        raise RuntimeError("Incorrect actuator cadence")
    invalid = [
        dict(grip=[0, 7]),
        dict(grip=[7, 7]),
        dict(arm=[*arm[:-1], 9]),
        dict(speed=-1.0),
        dict(fingers=[np.nan, 0.0]),
    ]
    for fields in invalid:
        with require_rejection(data):
            run(dict(config, **fields))
    return dict(ticks=count, invalid=len(invalid))


def check_integrators(mj, model, rows, ticks, control, native, state):
    variants = ["step", "split"]
    if mj.mj_version() == 3009000:
        variants.append("rigid")
    exact = 0
    for name in ("EULER", "IMPLICIT", "IMPLICITFAST"):
        model.opt.integrator = getattr(mj.mjtIntegrator, "mjINT_" + name)
        baseline = mj.MjData(model)
        contact = False
        for row in rows[:2]:
            for _ in range(ticks):
                control(baseline, row)
                mj.mj_step(model, baseline)
                contact |= baseline.ncon > 0
        if not contact:
            raise RuntimeError("Expected contact in the native self-test")
        for pipeline in variants:
            observed = native(mj.MjData(model), pipeline=pipeline)
            if observed.tobytes() != state(baseline).tobytes():
                raise RuntimeError(f"Native state mismatch for {name} using {pipeline}")
            exact += 1
    return exact


def check_invalid_requests(mj, np, model, rows, native):
    def reject(data, **kwargs):
        with require_rejection(data):
            native(data, **kwargs)

    reject(mj.MjData(mj.MjModel.from_xml_string(SCENE)))
    invalid = rows.copy()
    invalid[-1, -1] = np.nan
    reject(mj.MjData(model), actions=invalid)
    model.opt.integrator = mj.mjtIntegrator.mjINT_RK4
    reject(mj.MjData(model))
    model.opt.integrator = mj.mjtIntegrator.mjINT_EULER
    model.opt.disableflags = 0
    reject(mj.MjData(model), pipeline="rigid")
    reject(mj.MjData(model), pipeline="unknown")
    return 5


def check():
    import mujoco as mj
    import numpy as np

    from . import EXECUTION_API, _chunk

    if _chunk.mujoco_version != mj.mj_version() or getattr(_chunk, "execution_api", None) != EXECUTION_API:
        raise RuntimeError("Rebuild the worker extension for this interpreter and MuJoCo version")
    model = mj.MjModel.from_xml_string(SCENE)
    model.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_SENSOR)
    rows = np.zeros((3, 7))
    rows[:, 0] = [0.5, -0.8, 0.2]
    ticks = 5
    spec = mj.mjtState.mjSTATE_INTEGRATION

    def state(data):
        vector = np.empty(mj.mj_stateSize(model, spec))
        mj.mj_getState(model, data, vector, spec)
        return vector

    def control(data, action):
        data.ctrl[0] = action[0] - 0.25 * data.qvel[0]

    def native(data, *, pipeline="split", actions=rows):
        starts, calls = [], []

        def act(action, first):
            calls.append(first)
            control(data, action)

        _chunk.advance(
            model,
            data,
            actions,
            ticks,
            begin=lambda: starts.append(1),
            controller=act,
            end=lambda _: len(starts) == 2,
            pipeline=pipeline,
        )
        if calls != ([True] + [False] * (ticks - 1)) * 2:
            raise RuntimeError("Incorrect controller cadence or early stop")
        return state(data)

    exact = check_integrators(mj, model, rows, ticks, control, native, state)
    rejected = check_invalid_requests(mj, np, model, rows, native)
    return dict(
        mujoco=mj.mj_versionString(),
        exact=exact,
        rejected=rejected,
        has_osc=_chunk.has_osc,
        actuation=check_actuation(mj, np, _chunk),
    )


if __name__ == "__main__":
    print(json.dumps(check()))
