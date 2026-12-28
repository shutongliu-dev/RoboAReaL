# RoboAReaL v0.1.0 Alpha

The first private preview targets researchers integrating robot agents. The Git tag is `v0.1.0-alpha.1` and the Python package version is `0.1.0a1`. The [changelog](../CHANGELOG.md) tracks limitations. No package registry, hosted inference endpoint or container registry is required at runtime.

## A ten-minute walkthrough

Use a checkout and CPython 3.11, 3.12 or 3.13. The first command works entirely offline with standard-library Python. The second installs the client and optional YAML and worker dependencies in a new virtual environment and runs the same example from outside the checkout.

```bash
python -S -m roboareal.cli demo
python scripts/install_alpha.py
```

The script refuses to overwrite an existing directory. Choose a fresh destination with `--venv` if necessary. To repeat the installed demo use `.venv-alpha/bin/roboareal demo` on Linux or macOS and `.venv-alpha\Scripts\roboareal.exe demo` on Windows.

A gripper approaches a block and grasps it once. [The demo](../roboareal/demo.py) writes the decision to a real [StateStore](../roboareal/states.py). Another reader restores that decision independently for each branch. The goal is to release the block at position 1.

| Continuation | Reward | Approximate group advantage |
| --- | ---: | ---: |
| Lift, move to target, release | 1 | +1.155 |
| Release at the starting position | 0 | −0.577 |
| Lift, release without moving | 0 | −0.577 |

The two shared actions plus six branch actions give `branched_actions = 8`. The three independent replays use `fresh_actions = 12`. The demo executes both paths and checks the complete final state of each branch. It raises an error on a mismatch. The count excludes the extra verification replays. No policy training or wall-clock speedup is measured.

## Offline install and CPU container

On a connected machine matching the target Python version, ABI, OS and architecture, download the [locked wheels](../requirements-alpha.txt). Copy the wheelhouse and checkout to the offline host. Use a directory outside the checkout for the wheelhouse.

```bash
python -m pip download --only-binary=:all: --require-hashes -r requirements-alpha.txt -d ../alpha-wheels
python scripts/install_alpha.py --venv ../alpha-client --wheelhouse ../alpha-wheels
```

The Docker build downloads its pinned base and build dependencies. Run the resulting image as its default unprivileged user. Only the temporary directory needs to be writable.

```bash
docker build -t roboareal:0.1.0a1 .
docker run --rm --read-only --tmpfs /tmp --network none roboareal:0.1.0a1
docker run --rm --network none roboareal:0.1.0a1 --help
```

## Choose an environment

| Goal | What to use |
| --- | --- |
| Checkpoint, replay and group advantages | CPU client, wheel or Docker image |
| Plan a job with an existing process | [Client guide](quickstart.md), client environment with optional YAML |
| Check published results offline | From a checkout, run `python -IS docs/evidence/2026-12-27/verify.py` |
| Run a simulator or native training | Separate Linux environments and a complete checkout. Follow [native setup](native-areal-cluster.md) and [agent setup](../examples/blackbox_agent/README.md). |

The client lock covers build tools, PyYAML and msgpack. The CPU image installs only the core wheel. The GPU stack has separate [training](../recipes/libero/constraints-train-cu129.txt) and [evaluation](../recipes/libero/constraints-eval-cu129.txt) constraints derived from a [single-H100 run](evidence/2026-12-26/native-eight-groups.json). They constrain direct dependencies when used with `pip install -c`. Compatible CUDA wheels, the AReaL source, model, LIBERO demonstration files and agent clients are external. The [simulator](../recipes/libero/requirements-sim.txt) uses a separate Python 3.12 environment. The small CPU example cannot certify that stack.

## Verify a candidate

Use a clean checkout and a separate development environment with `build` installed. Keep active training checkouts at their original revision. The native runner checks source digests before resuming. Build a source distribution and wheel, then check versions, contents and SHA-256 sums.

```bash
python -m build
python -IS scripts/check_dist.py dist
```

Keep the two packages and checksums together. The source distribution contains the framework only. Use the Git checkout for docs and recipes. Before making any source history public, review older commits, tags, deployment references and third-party permissions separately. See [provenance](provenance.md), [security](../SECURITY.md) and [contributing](../CONTRIBUTING.md).
