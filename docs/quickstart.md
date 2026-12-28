# Quickstart

## A ten-minute walkthrough

Use a checkout and CPython 3.11, 3.12 or 3.13. The first command works entirely offline with standard-library Python. The second installs the client and optional YAML and worker dependencies in a new virtual environment and runs the same example from outside the checkout.

```bash
python -S -m roboareal demo
python scripts/install_alpha.py
```

The script refuses to overwrite an existing directory. Choose a fresh destination with `--venv` if necessary. To repeat the installed demo use `.venv-alpha/bin/roboareal demo` on Linux or macOS and `.venv-alpha\Scripts\roboareal.exe demo` on Windows.

A gripper approaches a block and grasps it once. [The demo](../roboareal/demo.py) writes the decision to a real [StateStore](../roboareal/states.py). Another reader restores that decision independently for each branch. The goal is to release the block at position 1.

| Continuation | Reward | Approximate group advantage |
| --- | ---: | ---: |
| Lift, move to target, release | 1 | +1.155 |
| Release at the starting position | 0 | −0.577 |
| Lift, release without moving | 0 | −0.577 |

Look for `"replay_matches": 3`. All three restored branches match their independent replays. Sharing the first two actions reduces the total from 12 actions to 8.

## Preview a training job

From the checkout, use placeholder paths to validate GPU placement and the job configuration in Bash. This command runs without a GPU or model weights and creates no run directory.

```bash
MODEL=. OUT=runs/preview TRAIN_GPU=0 POLICY_GPU=1 MANISKILL_PYTHON=python \
  python -m roboareal train --config configs/external-cube.json --dry-run
```

## Next steps

- [Connect an agent](integration.md) and score its actions through a local tool service.
- [Run a simulator](simulation.md) with ManiSkill or replay your own LIBERO decisions.
- [Train and evaluate](training.md) with local vLLM or native AReaL.
- [Read the benchmarks](benchmarks.md) for measured speedups and their limits.
- [Extend the runtime](development.md) with a simulator, tool or scheduling policy.

## Offline install and CPU container

On a connected machine matching the target Python version, ABI, OS and architecture, download the [locked wheels](../requirements/alpha.txt). Copy the wheelhouse and checkout to the offline host. Use a directory outside the checkout for the wheelhouse.

```bash
python -m pip download --only-binary=:all: --require-hashes -r requirements/alpha.txt -d ../alpha-wheels
python scripts/install_alpha.py --venv ../alpha-client --wheelhouse ../alpha-wheels
```

The Docker build downloads its pinned base and build dependencies. Run the resulting image as its default unprivileged user. Only the temporary directory needs to be writable.

```bash
docker build -f docker/Dockerfile -t roboareal:0.1.0a1 .
docker run --rm --read-only --tmpfs /tmp --network none roboareal:0.1.0a1
docker run --rm --network none roboareal:0.1.0a1 --help
```
