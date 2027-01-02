# Training and evaluation

Choose [local training](#local-training) to train an external agent with the vLLM recorder. Use [native AReaL](#native-areal) for distributed LIBERO runs with FSDP and SGLang. Both examples use Linux and the [external agent setup](../examples/blackbox_agent/README.md).

## Local training

### Runtime environments

| Process | Dependencies and inputs |
| --- | --- |
| Controller and actor | AReaL v2.1.1 with FSDP dependencies, PyTorch, Transformers, PEFT and safetensors. Install RoboAReaL from the checkout with `python -m pip install -e .`. |
| Policy server | The controller's Python environment, vLLM 0.20.2 and uvloop. The recorder hooks the non-streaming chat API of this version. |
| ManiSkill workers | A separate interpreter with ManiSkill 3.0.1, compatible SAPIEN, Gymnasium, Pillow, NumPy, PyTorch and the Panda task assets. RGB runs require Vulkan. |
| Model | A local Hugging Face Qwen3.5-9B directory with config, tokenizer, processor and safetensors. Both model processes need read access. The run directory must be writable and support hard links. |

The development installation used torch 2.11.0+cu129, transformers 5.8.1 and peft 0.19.1. Install platform-compatible builds. Use `python -m roboareal.trainer --help` to inspect CLI arguments before loading training dependencies.

### ManiSkill

Start with LoRA. The recorder expects Qwen3.5 image inputs and OpenAI chat responses. A different VLM needs compatible token and image collation.

The checked-in [four-update recipe](../configs/external-cube.json) uses real ManiSkill, Uni-Robot-Agent and Qwen Code. Set `MODEL` to a local Qwen3.5-9B checkpoint, `MANISKILL_PYTHON` to the simulator interpreter, `URA_ROOT` and `URA_PYTHON` to the Uni-Robot-Agent checkout and interpreter, and `QWEN_CLI` and `NODE_BIN` to the Qwen Code JavaScript entry and Node executable. Use a private directory with hard link support. Check GPU availability and port 29842.

```bash
export PYTHONPATH="$PWD:$URA_ROOT:$PYTHONPATH"
export OUT="$PWD/runs/cube" TRAIN_GPU=0 POLICY_GPU=1
roboareal train --config configs/external-cube.json --dry-run
roboareal train --config configs/external-cube.json --max-restarts 2
roboareal status "$OUT" --summary
roboareal report "$OUT" --output "$OUT-profile"
roboareal verify "$OUT" --all
```

A successful process exit may mean the group budget was exhausted. Check the number of updates before selecting evaluation steps. A single group with equal rewards contributes no update for this recipe. A full-weight checkpoint requires enough space for model and optimizer files.

## Resume a run

For an interrupted local job, reuse the original configuration, output directory and environment. Check the latest committed update before resuming.

```bash
roboareal status "$OUT" --summary
roboareal train --config configs/external-cube.json --resume --max-restarts 2
```

## Evaluation

Use held-out scene seeds. Check that step 4 exists before running this example.

```bash
roboareal evaluate "$OUT" --output "$OUT-eval" --steps 0 4 \
  --policy-gpu "$POLICY_GPU" --render-gpus "$POLICY_GPU" --seeds 201 202 203 204
roboareal compare "$OUT-eval"
```

For paired sampling, add `--sampling-seed 731` to both evaluations, use distinct output directories and run `roboareal compare runs/repeat --against runs/first`. Scene seeds select physical cases. Sampling seeds control model draws. Repeat the panel to estimate variability.

If evaluation stops, check `roboareal panel-status "$OUT-eval"`. When `can_finalize` is true, add `--finalize` to recover completed cases from verified records. For pending cases, repeat the original evaluation command with `--resume`, the same weights and the directory containing `evaluation-plan.json`.

## Profiling

Open `timeline.html` in the report directory to inspect overlapping rollout, training and publication work. Use `coverage.json` for aggregates and `timeline.json` for individual events.

## Checkpoints

Stop the controller and external readers before pruning a local run. Preview with `roboareal prune "$OUT" --keep-last 3 --pin 0`. Review the plan before adding `--apply` and verify the result with `roboareal verify "$OUT" --all`.

## Native AReaL

Use separate Python 3.11 environments for the trainer, evaluator and [LIBERO workers](simulation.md#libero-replay). Install AReaL 2.1.1 with FSDP, OpenAI proxy dependencies and SGLang 0.5.10.post1 for training. Use vLLM 0.20.2 for evaluation. On CUDA 12.9 pass the [trainer](../recipes/libero/constraints-train-cu129.txt) or [evaluator](../recipes/libero/constraints-eval-cu129.txt) constraints to pip with `-c`. They constrain versions and do not install packages by themselves.

Run `python -m pip install -e .` in the checkout. Keep the checkout on `PYTHONPATH` for recipes and examples. Build the native simulator extension first. Replace all paths below with your own.

Install the SDK version required by Uni-Robot-Agent in its interpreter. If you stage the environment on another host, keep the SDK's `.dist-info` directory. Copying only the Python sources can make `openai_codex.__version__` report `0+unknown` and fail every URA episode.

### Single host

AReaL LocalScheduler uses the following placements. The single GPU alternates training and inference. Multi-GPU runs can overlap them with up to one update of policy lag.

| GPUs | FSDP | SGLang and rendering | Concurrent groups |
| --- | ---: | ---: | ---: |
| [1](../configs/cluster/libero-1gpu.yaml) | 1 | shared | 2 |
| [2](../configs/cluster/libero-2gpu.yaml) | 1 | 1 | 2 |
| [4](../configs/cluster/libero-4gpu.yaml) | 1 | 3 | 6 |
| [6](../configs/cluster/libero-6gpu.yaml) | 2 | 4 | 8 |
| [7](../configs/cluster/libero-7gpu.yaml) | 2 | 5 | 10 |

```bash
unset AREAL_SPMD_MODE
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export MODEL=/shared/models/Qwen3.5-4B LIBERO_DATA=/shared/libero/datasets
export LIBERO_PYTHON=/shared/libero/runtime/libero-python
export URA_ROOT=/shared/ura URA_PYTHON=/shared/ura-env/bin/python
export QWEN_CLI=/shared/qwen/cli.js NODE_BIN=/shared/node/bin/node

study=(python -m recipes.libero.native_study runs/pair-812 --gpus 0 1 --eval-python /envs/vllm/bin/python)
"${study[@]}"          # Preview without reserving GPUs
"${study[@]}" --run    # Start or resume the same study
python -m recipes.libero.native_study runs/pair-812 --status
python -m recipes.libero.native_study runs/pair-812 --report
```

Resume from the same checkout with the original configuration. The study checks source hashes. Keep a separate checkout for upgrades until the experiment finishes.

The study starts with a three-update smoke test. It then evaluates Reference and Integrated on 68 cases at updates 0, 12, 24 and 32. Compare the same placement and seeds. Use `--integrated-first` on a fresh run to check order effects.

### Inspect a native run

For a seven-GPU study, use `--gpus 0 1 2 3 4 5 6` with the same command above. Each optimizer batch still takes eight groups of three episodes. Add `--profile-gpus` to the preview, run and resume commands to sample the selected devices every 500 ms during training. Preflight and evaluation do not start a sampler.

```bash
roboareal cluster-report runs/pair-812/areal/robot/robo_libero/reference-1 --rollout-timing
```

- `training.loop_share` partitions published update time into batch wait, training and publication. Check `sampling_by_policy` for how many groups had varied rewards at each revision.
- `group_tail.last_member_s` measures how long the last agent ran alone after its peers finished. Only complete groups with one worker clock and all process timestamps qualify. The fraction uses summed group spans. Concurrent groups can hide this time.
- `training.rollout_completions` counts groups that AReaL accepted or rejected while the controller was training or publishing. It works across hosts without comparing worker clocks. A completion can belong to a group that started earlier. These counts measure progress, not GPU overlap time.
- `rollout_timing` merges concurrent environment requests before measuring their overlap with learner waits and training. These spans include queueing. `gpu` reports sampled utilization and counts of zero readings. Missing measurements give an empty mapping.

### Check SGLang prefix reuse

Keep the training profile unchanged. On one available GPU, compare two distinct published Qwen3.5 LoRA directories against the same base model. Use the training environment and set `MODEL` and `AREAL_ROOT` as above.

```bash
CUDA_VISIBLE_DEVICES=0 python -m recipes.libero.native_cache \
  configs/cluster/libero-7gpu.yaml /path/to/first-adapter /path/to/second-adapter
```

The probe runs fresh SGLang processes sequentially with deterministic inference, first without radix caching and then with Mamba `extra_buffer`. It alternates adapters, changes a synthetic image and compares greedy and seeded samples. `exact_reuse` requires a warm hit, cold starts on new adapter/image pairs, identical generated tokens and identical token log probabilities. This diagnostic never enables caching in a training job.

### Multiple hosts

To check the learner, run this on each host. Set `NNODES`, `GPUS_PER_NODE` and the zero-based `NODE_RANK` for your allocation. The test needs an even total number of ranks. Use a fresh shared directory, a local Qwen3.5 processor at `MODEL`, and the same reachable `MASTER_ADDR` and free `MASTER_PORT` on all hosts.

```bash
export PYTHONPATH="$PWD:$PWD/tests:$PYTHONPATH" TORCH_COMPILE_DISABLE=1
export AREAL_ROOT=/shared/robo-experiments MODEL=/models/Qwen3.5-4B
export ROBOAREAL_TEST_MESH="$AREAL_ROOT/mesh-01"
mkdir -p "$ROBOAREAL_TEST_MESH"
torchrun --nnodes="$NNODES" --nproc-per-node="$GPUS_PER_NODE" --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  -m unittest -v test_native_update.NativeUpdateTests.test_native_actor
```

The test uses a tiny FSDP policy and unequal episode lengths. It compares two RobotActor updates with a dense calculation, rejects a bad log probability on one rank across the whole group, and checks that full and compact checkpoints reproduce the next AdamW step. It needs no simulator, Ray cluster or inference server.

Mount the checkout, model and data at identical paths. Share `AREAL_ROOT` so SGLang can read each published LoRA adapter. Set the agent and simulator variables on all workers. Check `ray status` before launching one controller. The [Ray example](../configs/cluster/libero.yaml) uses one host per role and defaults to two GPUs per host. Set `cluster.n_gpus_per_node` to size both roles together. Each worker requests one GPU, eight logical CPUs and 32 GiB of memory. Preview placement before starting training.

```bash
export AREAL_ROOT=/shared/robo-experiments
mkdir -p "$AREAL_ROOT/names"
roboareal cluster --config configs/cluster/libero.yaml --dry-run trial_name=smoke +total_train_steps=3
# After checking the plan and preflight results on each host:
roboareal cluster --config configs/cluster/libero.yaml trial_name=smoke +total_train_steps=3
roboareal cluster-report "$AREAL_ROOT/robot/robo_libero/smoke" --require-updates 3
```

See [measured coverage](benchmarks.md#native-areal) before sizing a cluster.

The LIBERO recipe samples both Uni-Robot-Agent and Qwen Code by default. To isolate one client, copy [libero-robot.json](../configs/cluster/libero-robot.json), set the top-level field `"agents": ["qwen-code"]` or `"agents": ["ura"]`, and pass `train_dataset.path=/absolute/path/to/copy.json` with a fresh trial name. Use the same client selection in both arms of a comparison.
