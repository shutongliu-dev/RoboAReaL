"""One persistent ManiSkill process, JSON transport, GPU PhysX and separate rendering."""

import base64
import hashlib
import io
import json
import os
import random
import socket
import sys

from roboareal.states import digest, validate
from roboareal.backends.wire import frame as pack_message, requests


def main():
    binary = "--binary" in sys.argv
    wire = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    import gymnasium as gym
    import mani_skill.envs
    import numpy as np
    from PIL import Image
    import torch

    slot = None
    if "--rgb-dir" in sys.argv:
        slot = int(sys.argv[sys.argv.index("--slot") + 1])
        path = os.path.join(sys.argv[sys.argv.index("--rgb-dir") + 1], str(slot))
        shared = np.memmap(path, dtype=np.uint8, mode="w+", shape=(512, 512, 3))
        slot_tensor = torch.from_numpy(shared)
    envs = {}
    cache = {}
    native = "--pose" in sys.argv
    view_keys = "--view-keys" in sys.argv
    headless = "--headless" in sys.argv
    verified_replay = "--verified-replay" in sys.argv
    fresh_scene = "--fresh-scene" in sys.argv or verified_replay
    if fresh_scene and "--cpu" not in sys.argv:
        raise ValueError("Scene reconstruction requires CPU physics")
    if headless and (native or "--cpu" not in sys.argv):
        raise ValueError("Headless workers require CPU physics and a state-only policy")
    mode = "pd_ee_delta_pose" if native else "pd_ee_delta_pos"
    sim = "cpu" if "--cpu" in sys.argv else "physx_cuda:0"
    current = None

    def select(task):
        if task not in ("PushCube-v1", "PullCube-v1"):
            raise ValueError("Unsupported task")
        if task not in envs:
            envs[task] = gym.make(
                task,
                # RGB mode captures sensors inside every step, including discarded chunk frames.
                obs_mode="state_dict" if native else "state",
                control_mode=mode,
                sim_backend=sim,
                sensor_configs={"width": 512, "height": 512},
                render_backend="none" if headless else "cuda:0",
                render_mode=None if headless else "rgb_array",
                enhanced_determinism=True,
                human_render_camera_configs={"width": 256, "height": 256},
            ).unwrapped
        return envs[task]

    def numpy_rng(rng):
        name, data, pos, has_gauss, cached = rng.get_state()
        return [name, data.tolist(), pos, has_gauss, cached]

    def encode_tensor(x):
        return base64.b64encode(x.cpu().numpy().tobytes()).decode()

    def decode_tensor(s):
        return torch.from_numpy(np.frombuffer(base64.b64decode(s), dtype=np.uint8).copy())

    def snapshot():
        if env.agent.get_controller_state():
            raise ValueError("Controller needs its own state codec")
        state = dict(
            seed=seed,
            vector=env.get_state().cpu().tolist(),
            elapsed=int(env.elapsed_steps.item()),
            terminal=terminal,
            reward=reward,
            rng={
                "python": random.getstate(),
                "numpy": numpy_rng(np.random),
                "env": numpy_rng(env._episode_rng),
                "main": numpy_rng(env._main_rng),
                "torch": encode_tensor(torch.get_rng_state()),
                "cuda": None if headless else encode_tensor(torch.cuda.get_rng_state()),
            },
        )
        if verified_replay:
            state["controls"] = controls
        return state

    def reset_scene():
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        env.reset(seed=seed, options={"reconfigure": fresh_scene})

    def advance(action):
        nonlocal success, terminal, reward
        _, r, done, truncated, info = env.step(action)
        if verified_replay:
            controls.append(action.tolist())
        success = bool(info["success"].item())
        terminal = bool(done.item() or truncated.item() or success or env.elapsed_steps.item() >= 50)
        last_reward = float(r.item())
        reward += last_reward
        return last_reward

    def replay(s):
        """Rebuild hidden solver state using executed controls, never agent calls."""
        if len(s["controls"]) != s["elapsed"] or not 0 <= s["elapsed"] < 50:
            raise ValueError("Invalid control history")
        reset_scene()
        for values in s["controls"]:
            action = np.array(values, dtype=np.float32)
            if action.shape != ((7,) if native else (4,)) or not np.isfinite(action).all():
                raise ValueError("Invalid replay control")
            advance(action)
            if terminal:
                raise ValueError("Replay reached an unexpected terminal state")
        if digest(snapshot()) != digest(s):
            raise ValueError("Replay diverged before the decision boundary")

    def restore(s):
        env.reset(seed=s["seed"], options={"reconfigure": fresh_scene})
        vector = torch.tensor(s["vector"], dtype=torch.float32, device=env.device)
        if vector.shape != env.get_state().shape or not torch.isfinite(vector).all():
            raise ValueError("Bad physical state")
        env.set_state(vector)
        env._elapsed_steps.fill_(s["elapsed"])
        rng = s["rng"]
        version, values, gaussian = rng["python"]
        random.setstate((version, tuple(values), gaussian))
        for generator, key in [(np.random, "numpy"), (env._episode_rng, "env"), (env._main_rng, "main")]:
            name, values, *rest = rng[key]
            generator.set_state((name, np.array(values, dtype=np.uint32), *rest))
        torch.set_rng_state(decode_tensor(rng["torch"]))
        if not headless:
            torch.cuda.set_rng_state(decode_tensor(rng["cuda"]))
        delta = float((env.get_state() - vector).abs().max().item())
        if not delta <= 2e-5 or int(env.elapsed_steps.item()) != s["elapsed"]:
            raise ValueError(f"State verification failed: {delta}")
        return delta

    def tcp():
        return env.agent.tcp.pose.p[0].cpu().numpy()

    def motion(target, speed, steps):
        # Recompute the error from the measured pose after each simulator step.
        for _ in range(steps):
            action = np.zeros(7 if native else 4, dtype=np.float32)
            action[:3] = np.clip((target - tcp()) / 0.055, -speed, speed)
            action[-1] = -1
            yield action

    def execute(actions):
        for count, action in enumerate(actions, 1):
            last_reward = advance(action)
            if terminal:
                break
        return dict(
            success=success,
            terminal=terminal,
            reward=reward,
            tcp=tcp().tolist(),
            count=count,
            elapsed=int(env.elapsed_steps.item()),
            last_reward=last_reward,
        )

    try:
        for cmd in requests(sys.stdin.buffer) if binary else map(json.loads, sys.stdin):
            op = cmd["op"]
            if op in ("restore", "reset"):
                if op == "restore":
                    frame = cmd.get("state") or cache[cmd["key"]]
                    validate(frame, cmd["key"])
                    cache.pop(cmd["key"], None)
                    cache[cmd["key"]] = frame
                    if len(cache) > 16:
                        del cache[next(iter(cache))]
                    task = frame["contract"]["task"]
                else:
                    task = cmd["task"]
                env = select(task)
                current = task
                contract = dict(
                    task=task,
                    backend="mani_skill",
                    version=getattr(mani_skill, "__version__", "unknown"),
                    controller=mode,
                    physics=sim,
                    hz=env.control_freq,
                    sim_hz=env.sim_freq,
                    robot=str(env.agent.uid),
                    codec=1,
                )
                if headless:
                    contract["observation"] = "tcp_only"
                if fresh_scene:
                    contract["reset"] = "reconfigure"
                if verified_replay:
                    contract["restore"] = "verified_replay"
                controls = []
                terminal = success = False
                reward = 0.0
                if op == "restore":
                    if contract != frame["contract"]:
                        raise ValueError("Incompatible state contract")
                    state = frame["physical"]
                    seed = state["seed"]
                    if verified_replay:
                        replay(state)
                        delta = 0.0
                    else:
                        reward = state["reward"]
                        delta = restore(state)
                    result = dict(
                        key=cmd["key"],
                        max_abs=delta,
                        verified=True,
                        strategy=contract.get("restore", "native"),
                        replayed_steps=len(controls),
                    )
                else:
                    seed = cmd["seed"]
                    reset_scene()
                    # Only the scripted reset fixture sees scene geometry.
                    sign = 1 if task == "PushCube-v1" else -1
                    anchor = env.obj.pose.p[0].cpu().numpy() + np.array([-sign * 0.065, 0.0, 0.01])
                    result = dict(fixture=anchor.tolist())
                result.update(
                    contract=contract,
                    host=socket.gethostname(),
                    pid=os.getpid(),
                    pci=None if headless else env._render_device.pci_string,
                    tcp=tcp().tolist(),
                )
            elif current is None:
                raise ValueError("Missing reset")
            elif op == "snapshot":
                result = dict(physical=snapshot(), contract=contract)
            elif op == "observe_state":
                result = dict(tcp=tcp().tolist())
            elif op == "render" and not headless:
                view = cmd.get("view", "both")
                if view not in ("agent", "native", "both") or (view == "native" and not native):
                    raise ValueError("Unsupported camera view")
                result = dict(tcp=tcp().tolist())
                if view != "native":
                    rgb = env.render()[0].cpu().numpy()
                    stream = io.BytesIO()
                    Image.fromarray(rgb).save(stream, format="JPEG", quality=90)
                    result["image"] = base64.b64encode(stream.getvalue()).decode()
                if native and view != "agent":
                    sensors = env._get_obs_sensor_data()
                    rgb = sensors["base_camera"]["rgb"][0]
                    if slot is None:
                        result.update(base=base64.b64encode(rgb.cpu().numpy().tobytes()).decode())
                    else:
                        if shared.shape != rgb.shape:
                            raise ValueError("Unexpected camera shape")
                        # Finish the device copy into the leased slot before publishing its hash.
                        slot_tensor.copy_(rgb)
                        result.update(rgb_slot=slot, rgb_hash=hashlib.sha256(shared).hexdigest())
                    result.update(qpos=env.agent.get_proprioception()["qpos"][0].tolist(), task=current)
            elif op == "chunk":
                actions = np.array(cmd["actions"], dtype=np.float32)
                if not native or terminal or actions.shape != (10, 7) or not np.isfinite(actions).all():
                    raise ValueError("Invalid native action or episode state")
                result = execute(actions)
            elif op == "execute":
                if terminal:
                    raise ValueError("No action allowed after termination")
                target = np.array(cmd["target"], dtype=np.float32)
                speed = cmd["speed"]
                if (
                    target.shape != (3,)
                    or not np.isfinite(target).all()
                    or not 0 < speed <= 1
                    or not 1 <= cmd["steps"] <= 40
                ):
                    raise ValueError("Invalid motion")
                result = execute(motion(target, speed, cmd["steps"]))
            else:
                raise ValueError("Unknown request")
            if (view_keys and op in ("reset", "restore", "execute", "chunk")) or (
                op == "restore" and not headless and delta != 0
            ):
                # These two cube tasks have fixed cameras. Include all bodies, not just the TCP.
                vector = env.get_state().cpu().numpy().tobytes()
                result["view_key"] = digest(
                    [contract, seed, result["tcp"], hashlib.sha256(vector).hexdigest()]
                )
            payload = (
                pack_message(result) if binary else (json.dumps(result, allow_nan=False) + "\n").encode()
            )
            wire.write(payload)
            wire.flush()
    finally:
        for item in envs.values():
            item.close()


if __name__ == "__main__":
    main()
