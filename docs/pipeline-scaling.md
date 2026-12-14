# Scene lookahead, replica recovery and FSDP scaling

The experiments below use Qwen3.5-9B, LoRA, AReaL and ManiSkill on one shared H100 server. They measure different parts of the runtime. [Run receipts](evidence/pipeline-20261214/results.json) include per-group scene IDs, delay, device samples, replica requests, training masks and per-rank timings. [Prior systems study](runtime-systems.md) describes the earlier two-seed workload.

## Preparing the right scene

A fixed sampler can predict the next group ID's scene from its seed without changing sampler history. The [lookahead queue](../roboareal/preparation.py) prepares the next distinct task and seed pairs, regardless of which stage of that scene will be requested. The agent still samples each action with the policy bound at admission. Only samplers that expose a deterministic, side-effect-free `preview(seed)` may opt in. The runtime bounds the preparation window and promotes an unpredicted demand immediately.

Both runs offered 32 seeds across PushCube and PullCube, with two decision states per scene. Both collected the same 19 group IDs and scene labels, including the same 16 accepted groups. The first two accepted groups finished in opposite order. Each run trained on 244 response tokens, with no context tokens contributing to the loss. The initial three concurrent admissions occupied a cold worker pool. The table separates those admissions from subsequent demand.

| Metric | List order, probes off | Forecast order, probes on |
| --- | ---: | ---: |
| Distinct scenes prepared | 20 | 20 |
| Scenes ready before admission after the initial wave | 1/16 | 16/16 |
| Sum of remaining scene delay across those 16 groups | 1.354 s | 0 s |
| Preparation, rollout and update simultaneously active | 0 s | 1.201 s |
| Training window for 16 commits | 154.3 s | 86.5 s |
| Policy calls by server including evaluation | 170 / 22 | 104 / 88 |
| Held-out successes at steps 0, 8 and 16 | 4/8 throughout | 4/8 throughout |

Remaining delay is the positive part of scene completion time minus group admission time, summed across groups. It can include waiting for the harness to dispatch work. These intervals can overlap. The training window excludes model initialization, evaluation and the separate router test. The control records queue-inclusive preparation time. The optimized run records service time after worker acquisition. The first optimized run planned the order up front. Later code consumes forecasts lazily.

**Attribution limit.** The 1.354 s of scene delay cannot explain a 67.9 s reduction. The experiments shared GPUs with unrelated work. The normal training run recorded no successful probe, so its routing balance cannot be attributed to probe recovery. Triple overlap is brief because these scenes take little time to prepare. The actionable result is that all 16 subsequent groups could start with their requested scene ready.

## Recovering from stale latency estimates

The [paired recheck](../recipes/rua/recheck.py) ran after training, using two warm services and the same final checkpoint. Each trial started with artificial routing history of 7.139 s versus 0.530 s from an earlier imbalance, with both endpoints marked idle for 20 s. No latency was added to the model requests. The router can send one ordinary generation to an idle eligible replica when another replica has pending work. A successful recheck refreshes its latency estimates.

| Probe | Requests to previously slow / other endpoint | Wall time for 16 episodes |
| --- | ---: | ---: |
| Off | 0 / 32 | 2.423 s |
| On | 21 / 11 | 2.162 s |
| On | 20 / 12 | 2.070 s |
| Off | 0 / 32 | 2.276 s |

The 64 episodes had matching actions and task outcomes across trials. Each enabled trial recorded one successful recheck. Throughput increased by about 11% under this deliberately stale prior. The experiment isolates a specific failure mode. It does not estimate average production gains.

## Scaling the training side

The experimental [distributed entry point](../roboareal/trainer/scaling.py) uses AReaL's FSDP PPO actor. It computes group advantages and episode weights before splitting the supervised turns. When a group has too few turns for equal microbatch counts, [partition](../roboareal/trainer/partition.py) splits a response across disjoint loss masks with identical causal context. This can repeat forward computation. Each answer token contributes once. Every rank verifies the initial adapter. Every update checks the aggregate token count and all ranks' reconstructed weight digests.

We replayed the same eight accepted groups from the earlier `dual2` journal, 126 supervised tokens total. The measured interval starts before trace loading and ends after the synchronized optimizer step and learning rate update. It excludes process startup, checkpoint export and sampling. Each step uses the slowest rank's duration.

| Pass | Training GPUs | First update | Updates 2–8 | All eight | Peak PyTorch allocation per rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| A, first | 2 | 80.50 s | 39.42 s | 119.93 s | 26.3 GiB |
| A, second | 1 | 15.18 s | 85.59 s | 100.77 s | 35.1 GiB |
| B, first | 1 | 6.56 s | 19.37 s | 25.93 s | 35.1 GiB |
| B, second | 2 | 6.56 s | 13.45 s | 20.01 s | 26.3 GiB |
| B, third | 4 | 45.77 s | 7.76 s | 53.53 s | 21.9 GiB |

Pass B gives 1.44× and 2.50× speedup after the first step, corresponding to 72% and 62% efficiency. Two ranks took the least time for all eight updates in that pass. GPU selection, warm caches and contention differ across passes. Longer controlled trials are needed for capacity planning.

Both single-rank replays reproduced the original adapter digest after every step. Across rank counts, the final LoRA changes relative to the starting adapter had cosine similarity 0.9946 for two ranks and 0.9957 for four. Relative L2 differences were 10.3% and 9.3%. Numerical differences remain and the runs do not establish equal policy quality.

## Online verification

Two fresh ManiSkill runs each completed six synchronized updates with live vLLM sampling. Rank zero collected a group while the FSDP actor updated on the preceding group. Before each update the actor checked the behavior version and digest. After each update rank zero loaded the exported adapter on every serving replica before advancing the active version. A fresh group after the sixth publication verified that the simulator actually used the final policy.

| Training GPUs | Serving GPUs | Calls by server | Group lag at each update | Answer tokens trained | Final v6 calls |
| ---: | ---: | --- | --- | ---: | ---: |
| 2 | 2 | 42 / 24 | 0, 1, 1, 1, 1, 1 | 94 | 5 |
| 4 | 1 | 61 | 0, 1, 1, 1, 1, 0 | 92 | 8 |

All 127 calls passed the trace checks. The two runs recorded zero serving failures and zero context tokens in the loss. At each update all ranks within the run reconstructed the same weights. The final calls are included in the server counts. These runs collected different trajectories and used different serving capacity. Use the matched replay above for timing comparisons.

The experimental single-host driver calls the native AReaL FSDP actor directly and keeps one future group in flight. It exports LoRA weights only. Multi-rank PPOTrainer orchestration, optimizer-state resume and multi-host GPU training remain open. These checks establish publication and consumption of new weights. A gain in time or cost to a target accuracy remains unverified.

## Reproduction

Use the [standalone environments](standalone.md) with msgpack on the controller and simulator workers. Run from the source tree with the model and worker paths exported. The example numbers refer to physical GPU IDs on an eight-GPU host. Launch the jobs sequentially with fresh output paths. Select free devices before running.

```bash
export TRAIN_GPU=1 POLICY_GPU=5
common=(--steps 16 --max-groups 72 --max-lag 2 --render-gpus 1 5 7 4 --profile-gpu --memory-fraction .34 --replica-gpus 7 --parallel-replicas)
OUT=runs/pipecontrol VARIANT=pipeline-control bash recipes/rua/train.sh "${common[@]}"
OUT=runs/pipeordered VARIANT=pipeline-study bash recipes/rua/train.sh "${common[@]}"
python -m roboareal.timeline runs/pipeordered
```

Use `VARIANT=pipeline` to omit the post-training recheck. The following commands use the earlier [dual2](runtime-systems.md#reproduce) run for replay. Its original adapter, trace paths and journal must remain available. Online mode needs only the source job configuration and initial adapter, and collects fresh trajectories.

```bash
export AREAL_SPMD_MODE=1
run_actor() {
  local gpus="$1" ranks="$2" source="$3" name="$4"
  shift 4
  CUDA_VISIBLE_DEVICES="$gpus" python -m torch.distributed.run --standalone \
    --nproc-per-node "$ranks" --module roboareal.trainer.scaling \
    --source-run "runs/$source" --output "runs/$name" "$@"
}
run_actor 2,6 2 dual2 shard2
run_actor 2 1 dual2 shard1
run_actor 4,6 2 pipeordered livedp2 --steps 6 --serve-gpus 5 7 --render-gpus 4 5 6 7
run_actor 4 1 dual2 repeat1
run_actor 4,1 2 dual2 repeat2
run_actor 4,1,5,7 4 dual2 repeat4
run_actor 4,1,5,7 4 pipeordered livedp4 --steps 6 --serve-gpus 6 --render-gpus 4 1 5 7
python -m recipes.rua.pipeline_report --source-run runs/dual2 \
  --pipeline runs/pipecontrol runs/pipeordered --live runs/livedp2 runs/livedp4 \
  --pair runs/shard1 runs/shard2 --pair runs/repeat1 runs/repeat2 \
  --pair runs/repeat1 runs/repeat4 > runs/results.json
```
