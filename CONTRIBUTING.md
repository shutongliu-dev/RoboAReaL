# Contributing to RoboAReaL

Start in a fresh checkout with CPython 3.11–3.13. For the CPU client and demo run `python scripts/install_alpha.py`. For code changes, run these checks from the repository root on Linux.

```bash
python -S -m unittest discover -s tests
python -IS docs/evidence/replay/verify.py
python -IS docs/evidence/native/verify.py
python -IS docs/evidence/native/verify_restart.py
python -m pip install ruff build
ruff check --select F,E9 roboareal recipes examples tests scripts
python -m build
python scripts/check_dist.py dist
```

Optional tests skip when dependencies are absent. The CPU collectives job runs a separate PyTorch suite. For changes to training or simulation, specify the client, simulator, policy version, seeds and device assignment. Report which tests ran, including skips. Leave shared GPUs and other people's jobs alone.

## Sending a change

- Explain the observed problem, reproduction and expected behavior. Include a regression test and update both READMEs when the quickstart changes.
- Benchmark the same workload on both sides. Distinguish replay throughput, sampled episodes, retained updates and held-out successes. Include failed attempts in end-to-end costs.
- Keep models, recordings, customer data and credentials out of commits. Use a small synthetic fixture or anonymized measurements. Follow [security reporting](SECURITY.md) for sensitive issues.
- Contribute only material you have permission to share under the project's [license](LICENSE). List external dependencies and their provenance.

See the [developer guide](docs/guides/developer-guide.md) for the runtime interfaces.
