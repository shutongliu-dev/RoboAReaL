"""Optional native OpenPI policy service. Never deserialize arbitrary model objects over RPC."""
import argparse
import base64
import dataclasses
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--rgb-dir",type=Path)
    args = parser.parse_args()
    wire = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.path[:0] = [str(args.source / "src"), str(args.source / "packages/openpi-client/src")]
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    import numpy as np
    from openpi.policies import policy_config
    from openpi.policies.maniskill_policy import make_policy_observation
    from openpi.training import config, checkpoints

    cfg = config.get_config("pi05_maniskill_franka10")
    assets = args.checkpoint / "assets"
    asset_id = "maniskill_franka10"
    cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, assets=config.AssetsConfig(
        assets_dir=str(assets), asset_id=asset_id)))
    norm = checkpoints.load_norm_stats(assets, asset_id)
    if norm is None or cfg.model.action_horizon != 10:
        raise ValueError("Invalid normalization or action horizon")
    policy = policy_config.create_trained_policy(cfg, args.checkpoint, norm_stats=norm, sample_kwargs={"num_steps": 10})
    slots = {}
    for line in sys.stdin:
        request = json.loads(line)
        if request["op"] == "ping":
            result = {"ready": True}
        else:
            obs = request["observation"]
            if args.rgb_dir:
                slot = int(obs["rgb_slot"])
                if slot not in slots:
                    slots[slot] = np.memmap(args.rgb_dir / str(slot),dtype=np.uint8,mode="r",shape=(512,512,3))
                rgb = slots[slot]
            else:
                rgb = np.frombuffer(base64.b64decode(obs["base"]), dtype=np.uint8).reshape(512,512,3)
            native = make_policy_observation({"sensor_data":{"base_camera":{"rgb":rgb}},
                                             "agent":{"qpos":np.array(obs["qpos"], dtype=np.float32)}}, obs["task"])
            # Branch-local sampling is independent of scheduling and worker order.
            policy._rng = jax.random.key(request["seed"])
            actions = np.asarray(policy.infer(native)["actions"])
            if actions.shape != (10, 7) or not np.isfinite(actions).all():
                raise ValueError("Invalid native action chunk")
            result = {"op":"chunk", "actions":actions.tolist()}
        wire.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
