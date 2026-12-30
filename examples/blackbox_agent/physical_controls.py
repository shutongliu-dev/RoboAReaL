"""Check whether fixed-direction controls solve the same ManiSkill contact scenes."""

import argparse
from pathlib import Path

from recipes.rua.env_adapter import ManiSkillWorkerAdapter
from roboareal.backends.publication import store_json


def run(env, seed, task, stage, sign):
    x, y, z = env.reset(seed, {"task": task})["fixture"]
    obs = env.step(dict(target=[x, y, z + 0.125], steps=11, speed=0.85))
    if stage == "contact_ready":
        obs = env.step(dict(target=[x, y, z], steps=10, speed=0.85))
    obs = env.step(dict(target=obs["tcp"][:2] + [0.03], steps=11, speed=0.85))
    steps = 0
    while not obs["terminated"]:
        x, y, z = obs["tcp"]
        obs = env.step(dict(target=[x + 0.06 * sign, y, z], speed=0.52, steps=5))
        steps += 1
    return dict(
        seed=seed, task=task, stage=stage, sign=sign, success=obs["success"], end=obs["step"], moves=steps
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sim", required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 18, 19, 20, 201, 202, 203, 204])
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    worker = ManiSkillWorkerAdapter(
        python=args.sim,
        root=Path(__file__).resolve().parents[2],
        gpu=args.gpu,
        log_path=args.output / "robot.log",
        binary=True,
        defer_render=True,
    )
    try:
        entries = [
            run(worker, seed, task, stage, sign)
            for seed in args.seeds
            for task in ("PushCube-v1", "PullCube-v1")
            for stage in ("hover", "contact_ready")
            for sign in (1, -1)
        ]
    finally:
        worker.close()
    store_json(args.output / "controls.json", entries)


if __name__ == "__main__":
    main()
