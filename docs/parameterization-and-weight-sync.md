# Model-agnostic parameterization and policy weight synchronization

RoboAReaL now trains either a full model or a LoRA adapter through the same AReaL
FSDP actor. The policy registry, rollout admission and trace checks no longer
assume that the weights are an adapter. LoRA remains the default when no
`--train-config` is supplied, and the original Qwen3.5 preset is unchanged.

**Validated:** Qwen3.5-9B full-parameter RL on 4 H100 training GPUs plus one
vLLM policy GPU, three asynchronous updates, in-memory NCCL/XCCL weight
publication, a final HF export and a fresh-process checkpoint reload. The
existing LoRA path passed the same suite and a one-step online smoke run.
**Not validated:** multi-node execution, full-parameter training through the
single-GPU async `PPOTrainer` entry (use the multi-GPU driver below), and
full-parameter optimizer-state resume.

## 1. Training parameterization

[parameterization.py](../roboareal/parameterization.py) is the contract consumed
by the actor, digests and publication code:

```json
{"method": "full"}
```

```json
{"method": "lora", "rank": 16, "alpha": 32,
 "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
 "layers": {"start": 27, "end": 31}, "dropout": 0.0}
```

- `layers` may be omitted/"all", a list, or a start/end range. A range is
  resolved against the actually loaded model before PEFT wraps it.
- `target_modules` accepts suffixes such as `q_proj` or exact module names.
  With a layer filter the resolved concrete names are passed to PEFT; without
  one PEFT performs its normal suffix matching, preserving the old adapter.
- `actor_config` consumes the spec for both `use_lora` branches. The only
  Qwen-specific code left is the optional backward-compatible preset in
  `legacy_qwen35_lora_spec`; pass an explicit spec for any other model family.
- Examples: [train-full.json](../configs/train-full.json),
  [train-lora-legacy-qwen35.json](../configs/train-lora-legacy-qwen35.json),
  [train-lora-wide-example.json](../configs/train-lora-wide-example.json).

## 2. Component boundaries

| Component | Owns | Does not own | Main code |
| --- | --- | --- | --- |
| **Training Engine** | AReaL FSDP actor, optimizer, gradient step, FSDP-sharded parameter digest; LoRA layer placement | vLLM process, rollout scheduling, route state | [native.py](../roboareal/trainer/native.py), [async_train.py](../roboareal/trainer/async_train.py), [scaling.py](../roboareal/trainer/scaling.py) |
| **Inference Engine** | vLLM serving, paged KV cache, logs/logprobs and raw trace recording; AReaL worker extension exposes `areal_*` update endpoints | policy version decision, rollout admission | [recorder.py](../roboareal/inference/recorder.py), [launch.py](../roboareal/inference/launch.py), AReaL `areal_vllm_server` |
| **Weight Sync** | How a new weight representation reaches inference: LoRA runtime load or full-weight XCCL broadcast | rollout lag policy, durable checkpoint retention | [synchronization.py](../roboareal/synchronization.py), [publication.py](../roboareal/backends/publication.py) |
| **Policy Version** | immutable binding (alias, revision, kind, weight identity), active pointer, router admission, trace/version checks; journal | how weights are serialized or served | [publication.py](../roboareal/backends/publication.py), [journal.py](../roboareal/backends/journal.py), [router.py](../roboareal/inference/router.py), [groups.py](../roboareal/rollout/groups.py) |
| **Rollout Runtime** | scene/worker scheduling, group admission pinned to one binding, prefix reuse, completion and stale-group checks | model internals or weight transfer | [live.py](../roboareal/trainer/live.py), [groups.py](../roboareal/rollout/groups.py), execution/runtime modules |
| **Harness** | robot task loop, MCP/tool calls and simulator interaction; sends requests with the admitted alias | choosing revisions or invoking weight update APIs | [recipes/rua/learning.py](../recipes/rua/learning.py), ManiSkill recipes |

The key rule is that a request or rollout group carries a policy binding from
admission to completion. Weight Sync may only change the serving engine while
the rollout runtime guarantees that no old request is still in flight (full
weights), or while old and new weights can coexist (LoRA adapters).

## 3. Bindings and policy revisions

A policy binding is an immutable JSON object under `registry/<alias>.json`:

```json
{"alias": "roboareal-v1", "revision": 1, "kind": "full",
 "weight_sha256": "5d5e...", "model_path": "/models/Qwen3.5-9B"}
```

LoRA bindings retain the old `adapter` path and add `kind: "lora"`; records
written before this change have no `kind` and are inferred as LoRA. A revision
is committed by writing a new binding and atomically replacing
`registry/active.json`. The router accepts only aliases bound to that revision's
digest. Every trace stores `policy_revision`, `policy_version`
(`weight_sha256[:16]`), `model_alias` and prompt token IDs. Every group records
its admitted digest, completion check against the active revision, and
consumption check when training picks it up.

Full-parameter identity is intentionally different from a portable file hash:

- LoRA: unchanged `adapter_digest` over adapter tensors.
- Full: `full_parameters_digest` is a fast SHA-256 over every trainable
  parameter's local FSDP shard, combined in rank order. It is bound to the FSDP
  placement and is used for the policy revision id. It avoids all-gathering all
  9B parameters per step.
- Exported HF checkpoint: `full_model_digest` hashes sorted parameter names,
  shapes, dtypes and bytes; it is stored as `exported_model_sha256` in the
  result and is independent of FSDP placement.

The exported checkpoint is a durability artifact, not the policy version. A
full-parameter revision has no per-step model copy on disk: retention of many
18 GB models would be both a memory and a storage problem. The registry keeps
the digest and the serving process keeps the single resident copy.

## 4. Full-parameter weight publication

`roboareal.trainer.scaling` drives the multi-rank FSDP actor. On startup:

1. Every trainable rank loads the initial model and verifies its digest.
2. Rank 0 starts one vLLM recorder using AReaL's vLLM worker extension; all
   future revision aliases (for example `roboareal-v0` through
   `roboareal-v3`) are registered with `--served-model-name`. No LoRA flags are
   passed.
3. All ranks call `connect_engine` with `WeightUpdateMeta.from_fsdp_xccl`
   (through [synchronization.py](../roboareal/synchronization.py)). The NCCL
   group connects the trainer ranks with the vLLM worker.

For each update:

1. The trainer computes the step while one next group is already sampling under
   the old active revision.
2. Rank 0 **quiesces**: it waits for that already-admitted group to finish.
   The group is retained and consumed next, at lag one. This is required
   because full weights have one resident copy: an in-flight request must never
   observe a half-updated model.
3. All ranks call `actor.update_weights(meta)`. AReaL pauses generation,
   gathers DTensor shards, streams the full weights over NCCL/XCCL to the vLLM
   worker (chunked memory buffer), and resumes generation.
4. After the broadcast, rank 0 commits the new binding and `active.json`,
   admits the new alias in the router, and returns the measured timing. No
   weight file is written by this path.

LoRA publication remains unchanged: export the adapter, verify its path and
digest with vLLM, call `/v1/load_lora_adapter`, then commit the binding. Old
adapters can stay resident, so LoRA can keep a group in flight across a
publication (configured lag) and use vLLM's runtime LoRA mechanism.

vLLM's OpenAI response echoes the first `served_model_name` for the base model,
so full-parameter requests are resolved from the request's alias instead and
do not require `response.model == alias`. LoRA paths still enforce the adapter
alias. This is implemented in [recorder.py](../roboareal/inference/recorder.py)
and the RUA/ManiSkill recipe checks.

## 5. Checkpoint vs. online synchronization

| Concern | LoRA | Full parameter |
| --- | --- | --- |
| High-frequency online update | adapter disk load via vLLM runtime API | in-memory XCCL broadcast, in place |
| Per-step durable artifact | adapter directory (small) | none (only final HF export) |
| Final export | adapter | HF `model/` (~18 GB for 9B) |
| Optimizer-state restore | existing journal path | not implemented for this driver |
| Mid-run recovery | resume from journal | restart from an exported HF checkpoint; source config + digest check |

Checkpoint reload was tested with
[check_full_restore.py](../recipes/rua/check_full_restore.py): reload the
`full-live3/model` 3-step HF export under 4-rank FSDP in a fresh process and
compare the measured identity. Result: `655e4b8a...` matched exactly. The
one-step `full-smoke5/model` export likewise reloaded to its recorded identity
`5d5e2434...`.

## 7. Reproduction

Single-GPU LoRA path is unchanged: use [recipes/rua/train.sh](../recipes/rua/train.sh)
and optionally pass `--train-config configs/train-lora-legacy-qwen35.json` or a
custom LoRA spec. Do not pass a full spec to that single-GPU PPOTrainer entry;
it rejects full-parameter orchestration and points to the scaling driver.

Full-parameter 4-GPU path:

```bash
export MODEL=/models/Qwen3.5-9B
export MANISKILL_PYTHON=/path/to/maniskill/bin/python
TRAIN_GPUS=0,2,3,5 POLICY_GPU=7 RENDER_GPUS="0 2 3 5" \
  OUT=runs/full-9b STEPS=3 bash recipes/rua/train_full.sh
```

The script first runs [prepare_full.py](../recipes/rua/prepare_full.py) under
torchrun with the same world size to measure the initial sharded identity and
write the source config, then runs the online driver. It requires training and
policy GPUs to be disjoint. It pre-registers aliases up to `--steps`.

After export, verify that a fresh FSDP process reproduces the final policy
identity from the HF export (same world size as training):

```bash
EXPECTED=$(python -c "import json; print(json.load(open('runs/full-9b/result.json'))['updates'][-1]['publication']['active']['weight_sha256'])")
CUDA_VISIBLE_DEVICES=0,2,3,5 torchrun --standalone --nproc-per-node 4 \
  -m recipes.rua.check_full_restore --model runs/full-9b/model --expected "$EXPECTED"
```

The separate `exported_model_sha256` in `result.json` is the portable HF file
`full_model_digest`; it is not comparable to the FSDP-sharded policy identity.

## 8. Limits / next steps

- Only one serving replica is supported for full-weight in-place publication;
  multiple replicated vLLM instances would need per-replica update groups and a
  replica-aware router.
- Multi-node interfaces are retained from AReaL (`ModelAllocation` / XCCL
  group) but **not tested** on this single-host cluster.
- Full-parameter periodic checkpoints and optimizer-state resume are not
  implemented; the tested recovery path is reloading the final HF export.
- The per-step sharded digest is fast enough for this validation but currently
  accounts for most of the non-compute time (see budget above).
- The full-parameter path is validated through the multi-rank FSDP driver;
  the single-GPU `PPOTrainer` async entry remains LoRA-only.
