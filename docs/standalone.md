# Standalone robot-agent training

Start with a Linux source checkout and Python 3.11. The core package installs without any model or simulator. The default recipe uses one Qwen3.5 actor rank and a separate vLLM GPU. The ManiSkill recipe uses both devices for rendering. For multiple training GPUs on one host, see the [experimental FSDP driver](pipeline-scaling.md#reproduction).

## Runtime environments

| Process | Dependencies and inputs |
| --- | --- |
| Controller and actor | AReaL v2.1.1 with FSDP dependencies, PyTorch, Transformers, PEFT and safetensors. Install RoboAReaL from the checkout with `python -m pip install -e .`. |
| Policy server | The controller's Python environment, vLLM 0.20.2 and uvloop. The recorder hooks the non-streaming chat API of this version. |
| ManiSkill workers | A separate interpreter with ManiSkill 3.0.1, compatible SAPIEN, Gymnasium, Pillow, NumPy, PyTorch and the Panda task assets. RGB runs require Vulkan. |
| Model | A local Hugging Face Qwen3.5-9B directory with config, tokenizer, processor and safetensors. Both model processes need read access. The run directory must be writable and support hard links. |

The development installation used torch 2.11.0+cu129, transformers 5.8.1 and peft 0.19.1. Install platform-compatible builds. Use `python -m roboareal.trainer --help` to inspect CLI arguments before loading training dependencies.

## Reproduce a run

Run [the CPU benchmark in the README](../README.md#run-a-simulation) first. It checks the worker protocol and the outcome of restoring state. A state-only certificate cannot authorize visual rollouts.

From the repository root, choose different device IDs for training and policy serving. Use a new output directory. This example uses the default two-turn action budget.

```bash
export TRAIN_GPU=0 POLICY_GPU=1
export MODEL=/models/Qwen3.5-9B MANISKILL_PYTHON=/envs/maniskill/bin/python
export VARIANT=fixed OUT=runs/fixed-01
bash recipes/rua/train.sh --steps 12
python -m recipes.rua.report "$OUT"
```

The five configurations are `fixed`, `priority`, `incremental`, `adaptive` and `coverage`. Change `OUT` for each comparison. Use the same starting weights and seeds. First-time initialization reads projection shapes from safetensors, creates rank-8 LoRA factors with zero B matrices and records a digest at policy revision 0. No optimizer state is reused on a fresh start. `--initial` expects a native directory with `native-update.json` and `adapter/`. Use `--resume` with the same arguments for journal recovery.

## Connect another harness

The CLI accepts an importable backend factory. For example, the following is the equivalent low-level launch for the supplied two-task factory.

```bash
AREAL_SPMD_MODE=1 CUDA_VISIBLE_DEVICES="$TRAIN_GPU" \
  python -m torch.distributed.run --standalone --nproc-per-node 1 \
    --module roboareal.trainer --model "$MODEL" --output runs/custom-01 \
    --environment recipes.rua.learning:DecisionGroups \
    --backend-options configs/rua-fixed.json --policy-gpu "$POLICY_GPU" \
    --render-gpus "$POLICY_GPU" "$TRAIN_GPU" --maniskill-python "$MANISKILL_PYTHON"
```

1. Implement a factory accepting the parsed arguments, optional JSON settings and a trace directory. It returns the asynchronous callable described by [RolloutGroupBackend](../roboareal/interfaces.py).
2. Use the supplied immutable binding for every generation in a group. Send a unique request ID, model alias, token IDs and log-probability options as shown in [VisionPolicy](../recipes/rua/learning.py). The loopback server records the exact rendered token IDs, image tensors, image spans, sampled tokens, behavior log probabilities and policy revision. Streaming and video inputs are unsupported.
3. Return one record per episode with a unique identity, case, ordered list of trace paths in `turns`, finite reward and `policy_version` matching the first 16 characters of the weight digest. For incremental pairs, supply the state and propensity fields validated by [corrected_advantages](../roboareal/allocation.py).
4. Keep any environment-specific state, controller and reward logic in the adapter. Optional hooks include `bind_capacity`, `evaluate_versions` and `close`. The framework handles group admission, filtering, checkpointing and publication.

## Validation boundary

The state-only benchmark ran on two CPU workers, with seeds 17 and 18 and four continuations per state. All four modes completed 18 of 32 branches successfully in both run orders. No paired terminal outcome changed. The host's NVIDIA driver was unresponsive, so the validation environment excluded CUDA and used Mesa software graphics libraries for SAPIEN initialization. The benchmark itself renders no images.

Separately, an offline replay of seven recorded visual model calls produced identical token IDs, multimodal tensors, masks, log probabilities and advantages through the new trace writer. It used recorded requests and responses. Live vLLM generation, optimizer updates and hot publication subsequently ran on H100s. See the [independent GPU study](rua-gpu.md).
