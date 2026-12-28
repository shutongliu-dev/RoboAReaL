# Changelog

## Unreleased

- Run the CLI directly from a checkout with `python -m roboareal` and check its version with `--version`.
- Try an external agent over local HTTP with the [standard-library example](examples/blackbox_agent/README.md).
- [LIBERO replay](docs/simulation.md#libero-replay) now requires a training run or exported choices via `--source`. Plan previews still work without data.

## v0.1.0-alpha.1

First research preview. The Python distribution version is `0.1.0a1`.

- Run `roboareal demo` on CPU to restore a shared grasp, replay three continuations and inspect group advantages.
- Connect an external agent through an OpenAI-compatible endpoint and grade completed simulator episodes.
- Use native AReaL scheduling, FSDP and SGLang for LIBERO training from a source checkout.
- Verify pinned policies, retained optimizer steps, interrupted publications and held-out cases from saved records.

### Scope and known limits

The wheel and CPU container ship the framework. Recipes, benchmark evidence and GPU setup instructions live in the checkout. Real training needs Linux, compatible accelerators, model weights, simulators and agent clients.

The H100 results cover individual experiments. LIBERO replay throughput does not establish end-to-end training speed. Late training can spend hours filtering groups with identical rewards. The paired study is incomplete. Multi-host and 128-GPU configurations have not been validated at that scale. Interfaces may change before a stable release.
