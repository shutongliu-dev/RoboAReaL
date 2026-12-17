"""Exercise the installed extension without LIBERO data, EGL or a training runtime."""

import json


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


def check_actuation(mj, np, native):
    # Unequal limits and shuffled actuators catch both address assumptions
    # and accidental changes in the sign, bias or saturation of a finger.
    motors = "".join(f'<motor joint="z" ctrlrange="{-0.03 * (i+1)} {0.02 * (i+2)}"/>'
                     for i in range(9))
    model = mj.MjModel.from_xml_string(SCENE.replace('<motor joint="z"/>', motors))
    rows = np.zeros((5, 7))
    rows[:, 6] = [1., .4, 0., -1., -.8]
    ticks = 25
    arm, grip = [4, 0, 8, 6, 1, 2, 3], [7, 5]
    config = dict(actuation_only=True, arm=arm, grip=grip, speed=.01, fingers=[-.94, .89])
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
        raw = np.linspace(-.6, .6, 7) * np.sin(count)
        expected[arm] = np.clip(raw, *model.actuator_ctrlrange[arm].T)
        fingers = np.clip(fingers + np.array([-1., 1.]) * .01 * np.sign(action[6]), -1., 1.)
        low, high = model.actuator_ctrlrange[grip].T
        expected[grip] = .5 * (high + low) + .5 * (high - low) * fingers
        return raw

    def finish(arm_command, gripper):
        nonlocal completed
        verify()
        if (np.asarray(gripper).tobytes() != fingers.tobytes()
                or np.asarray(arm_command).tobytes() != expected[arm].tobytes()):
            raise RuntimeError("Panda state changed at a command boundary")
        completed += 1

    def run(settings):
        return native.advance(model, data, rows, ticks, lambda: None, torque, lambda _: False,
                              False, True, True, True, False, settings, lambda: (), finish)

    timings = run(config)
    if completed != len(rows) or count != ticks * len(rows) or timings["actuation"][1] != count:
        raise RuntimeError("Incorrect actuator cadence")
    invalid = [dict(grip=[0, 7]), dict(grip=[7, 7]), dict(arm=[*arm[:-1], 9]),
               dict(speed=-1.), dict(fingers=[np.nan, 0.])]
    for fields in invalid:
        before = data.time
        try:
            run(dict(config, **fields))
        except ValueError:
            if data.time != before:
                raise RuntimeError("Invalid actuator layout advanced time")
        else:
            raise RuntimeError("Accepted invalid actuator inputs")
    return dict(ticks=count, invalid=len(invalid))


def check():
    import mujoco as mj
    import numpy as np
    from . import EXECUTION_API, _chunk

    if _chunk.mujoco_version != mj.mj_version() or getattr(_chunk, "execution_api", None) != EXECUTION_API:
        raise RuntimeError("Rebuild the worker extension for this interpreter and MuJoCo version")
    model = mj.MjModel.from_xml_string(SCENE)
    model.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_SENSOR)
    rows = np.zeros((3, 7))
    rows[:, 0] = [.5, -.8, .2]
    ticks = 5
    spec = mj.mjtState.mjSTATE_INTEGRATION

    def state(data):
        vector = np.empty(mj.mj_stateSize(model, spec))
        mj.mj_getState(model, data, vector, spec)
        return vector

    def control(data, action):
        data.ctrl[0] = action[0] - .25 * data.qvel[0]

    def native(data, *, split=True, rigid=False, actions=rows):
        starts, calls = [], []
        def act(action, first):
            calls.append(first)
            control(data, action)

        _chunk.advance(model, data, actions, ticks, lambda: starts.append(1), act,
                       lambda _: len(starts) == 2, False, True, False, split, rigid, None, lambda: (), lambda: None)
        if calls != ([True] + [False] * (ticks - 1)) * 2:
            raise RuntimeError("Incorrect controller cadence or early stop")
        return state(data)

    variants = [(False, False), (True, False)]
    if mj.mj_version() == 3009000:
        variants.append((True, True))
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
        for split, rigid in variants:
            observed = native(mj.MjData(model), split=split, rigid=rigid)
            if observed.tobytes() != state(baseline).tobytes():
                raise RuntimeError(f"Native state mismatch for {name}, split={split}, rigid={rigid}")
            exact += 1

    def reject(data, **kwargs):
        try:
            native(data, **kwargs)
        except ValueError:
            if data.time:
                raise RuntimeError("Invalid input advanced the world")
        else:
            raise RuntimeError("Invalid native inputs were accepted")

    reject(mj.MjData(mj.MjModel.from_xml_string(SCENE)))
    invalid = rows.copy()
    invalid[-1, -1] = np.nan
    reject(mj.MjData(model), actions=invalid)
    model.opt.integrator = mj.mjtIntegrator.mjINT_RK4
    reject(mj.MjData(model))
    model.opt.integrator = mj.mjtIntegrator.mjINT_EULER
    model.opt.disableflags = 0
    reject(mj.MjData(model), rigid=True)
    return dict(mujoco=mj.mj_versionString(), exact=exact, rejected=4, has_osc=_chunk.has_osc,
                actuation=check_actuation(mj, np, _chunk))


if __name__ == "__main__":
    print(json.dumps(check()))
