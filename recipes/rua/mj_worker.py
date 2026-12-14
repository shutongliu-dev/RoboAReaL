"""Portable, headless MuJoCo arm with two rotary joints and a sliding load."""

import hashlib
import os
import socket
import sys

from roboareal.backends.wire import frame, requests
from roboareal.states import validate

XML = """
<mujoco>
<option timestep="0.002" gravity="0 0 0" integrator="implicitfast"/>
<worldbody>
<body>
<joint type="hinge" axis="0 0 1" damping=".3"/>
<geom type="capsule" fromto="0 0 0 .24 0 0" size=".025"/>
<body pos=".24 0 0">
<joint type="hinge" axis="0 0 1" damping=".12"/>
<geom type="capsule" fromto="0 0 0 .22 0 0" size=".02"/>
</body>
</body>
<body pos=".42 .08 0">
<joint type="slide" axis="0 1 0" damping="1"/>
<geom type="box" size=".024 .024 .024" mass=".12"/>
</body>
</worldbody>
</mujoco>
"""


def main():
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    import mujoco as mj
    import numpy as np

    model = mj.MjModel.from_xml_string(XML)
    data = mj.MjData(model)
    mode = mj.mjtState.mjSTATE_INTEGRATION
    vector = np.empty(mj.mj_stateSize(model, mode))
    contract = dict(
        model=hashlib.sha256(XML.encode()).hexdigest(), version=mj.__version__, size=len(vector)
    )
    cache = {}
    for request in requests(sys.stdin.buffer):
        op = request["op"]
        if op == "reset":
            mj.mj_resetData(model, data)
            data.qpos[1] = request.get("offset", 0.0)
        elif op == "restore":
            key = request["key"]
            saved = request.get("state") or cache[key]
            validate(saved, key)
            if saved["contract"] != contract:
                raise ValueError("Incompatible physics build or model")
            cache[key] = saved
            if len(cache) > 16:
                del cache[next(iter(cache))]
            mj.mj_resetData(model, data)
            mj.mj_setState(model, data, np.array(saved["physical"]["state"]), mode)
        elif op == "step":
            commands = np.asarray(request["controls"])
            if (
                commands.ndim != 2
                or commands.shape[1] != 2
                or len(commands) > 2048
                or not np.isfinite(commands).all()
            ):
                raise ValueError("Bad control batch")
            for command in commands:
                data.qfrc_applied[:2] = command
                mj.mj_step(model, data)
        else:
            raise ValueError("Unknown operation")
        mj.mj_getState(model, data, vector, mode)
        result = dict(
            physical={"state": vector.tolist()},
            qpos=data.qpos.tolist(),
            elapsed=data.time,
            contract=contract,
            host=socket.gethostname(),
            pid=os.getpid(),
        )
        if op == "restore":
            result.update(key=key, verified=np.array_equal(vector, saved["physical"]["state"]))
        out.write(frame(result))
        out.flush()


if __name__ == "__main__":
    main()
