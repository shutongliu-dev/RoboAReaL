"""Optional native OpenPI policy service. Never deserialize arbitrary model objects over RPC."""

import argparse
import base64
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def decode_frame(obs, directory, slots):
    """Read a worker-owned frame while its scene lease remains held."""
    import numpy as np

    if "rgb_slot" not in obs:
        return np.frombuffer(base64.b64decode(obs["base"], validate=True), np.uint8).reshape(512, 512, 3)
    slot = obs["rgb_slot"]
    if directory is None or type(slot) is not int or slot < 0:
        raise ValueError("Invalid shared camera slot")
    if slot not in slots:
        slots[slot] = np.memmap(directory / str(slot), dtype=np.uint8, mode="r", shape=(512, 512, 3))
    rgb = slots[slot]
    if "rgb_hash" in obs and hashlib.sha256(rgb).hexdigest() != obs["rgb_hash"]:
        raise ValueError("Stale RGB frame")
    return rgb


def batched_actions(policy, samples, shape):
    """OpenPI JAX batching. Keep each member's original single-example noise."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from openpi.models.model import Observation

    rows, noise = [], []
    for seed, obs in samples:
        rows.append(policy._input_transform(jax.tree.map(lambda x: x, obs)))
        # Same split and shape as Policy.infer -> Pi0.sample_actions at B=1.
        key = jax.random.split(jax.random.key(seed))[1]
        noise.append(jax.random.normal(key, (1, *shape)))
    features = jax.tree.map(lambda *xs: jnp.asarray(np.stack(xs)), *rows)
    observations = Observation.from_dict(features)
    # The sampling key is unused for this checkpoint when explicit noise is supplied.
    actions = policy._sample_actions(
        jax.random.key(0), observations, noise=jnp.concatenate(noise), **policy._sample_kwargs
    )
    return [
        policy._output_transform({"state": state, "actions": action})["actions"]
        for state, action in zip(np.asarray(features["state"]), np.asarray(actions), strict=True)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--rgb-dir", type=Path)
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
    cfg = dataclasses.replace(
        cfg,
        data=dataclasses.replace(
            cfg.data, assets=config.AssetsConfig(assets_dir=str(assets), asset_id=asset_id)
        ),
    )
    norm = checkpoints.load_norm_stats(assets, asset_id)
    if norm is None or cfg.model.action_horizon != 10:
        raise ValueError("Invalid normalization or action horizon")
    policy = policy_config.create_trained_policy(
        cfg, args.checkpoint, norm_stats=norm, sample_kwargs={"num_steps": 10}
    )
    slots = {}

    def sample(item):
        obs = item["observation"]
        rgb = decode_frame(obs, args.rgb_dir, slots)
        native = make_policy_observation(
            {
                "sensor_data": {"base_camera": {"rgb": rgb}},
                "agent": {"qpos": np.array(obs["qpos"], dtype=np.float32)},
            },
            obs["task"],
        )
        return item["seed"], native

    def chunk(actions):
        actions = np.asarray(actions)
        if actions.shape != (10, 7) or not np.isfinite(actions).all():
            raise ValueError("Invalid native action chunk")
        return {"op": "chunk", "actions": actions.tolist()}

    for line in sys.stdin:
        request = json.loads(line)
        if request["op"] == "ping":
            result = {"ready": True, "backend": jax.default_backend()}
        elif request["op"] == "infer":
            seed, native = sample(request)
            policy._rng = jax.random.key(seed)
            result = chunk(policy.infer(native)["actions"])
        elif request["op"] == "batch":
            if not 1 <= len(request["items"]) <= 32:
                raise ValueError("Expected 1..32 requests")
            start = time.perf_counter_ns()
            samples = [sample(item) for item in request["items"]]
            prepared = time.perf_counter_ns()
            outputs = batched_actions(policy, samples, (cfg.model.action_horizon, cfg.model.action_dim))
            result = dict(
                chunks=[chunk(x) for x in outputs],
                input_ms=(prepared - start) / 1e6,
                infer_ms=(time.perf_counter_ns() - prepared) / 1e6,
            )
        else:
            raise ValueError("Unknown policy request")
        wire.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
