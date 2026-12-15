# Weight publication and elastic restarts

## End-to-end timing

The experiment trains **all** parameters of Qwen3.5-0.8B through the same `roboareal train` entry point as the LoRA jobs. It uses AReaL 2.1.1 FSDP on two H100s, one separate vLLM GPU and a shared-memory filesystem for the snapshots. This is an in-place XCCL broadcast to a single serving instance. It does not test multiple serving replicas or multiple hosts.

The [four-step configuration](../../../configs/contact-full-dp.json) holds the workload, model, sampler settings, GPU placement, group count and evaluation seeds fixed. Each run collected 16 episodes with 103 visual turns, 17,656 prompt tokens and zero context targets in the loss. All consumed group IDs 0, 1, 2 and 3 at policy lags 0, 1, 1 and 1. The actions are sampled. Request lengths, eligible target counts, log probabilities and final weight digests may vary. Trained token counts matched within each pair.

| Execution order | Sequential | Concurrent | Target tokens per run | Elapsed time reduction |
|---|---:|---:|---:|---:|
| [Concurrent D](evidence/fullD.json), [sequential E](evidence/fullE.json) | 90.72 s | 77.22 s | 232 | 14.9% |
| [Sequential F](evidence/fullF.json), [concurrent G](evidence/fullG.json) | 94.48 s | 77.00 s | 275 | 18.5% |
| [Concurrent H](evidence/fullH.json), [sequential I](evidence/fullI.json) | 96.45 s | 82.82 s | 275 | 14.1% |

Time starts at first rollout admission and ends at the last routing commit. The median fell from 94.48 to 77.22 seconds. Total eligible response tokens divided by total seconds rose from 2.78 to 3.30 tokens/s (+18.8%). Median publication time from **end of draining** through commit, pooling 12 updates per variant, fell from 12.08 to 8.03 s. This includes device shard digests, checkpoint writes, portable digests, communication, fencing and metadata. The two changes enabled together are parallel hashing of independent immutable checkpoint files and overlapping this verification with XCCL transfer. This comparison does not separate their contributions.

Each four-step job wrote about 29.42 GB including optimizer state. The filesystem was temporary RAM-backed storage. Disk or object-store results could be very different. Shared device utilization includes other jobs. These six short runs on one node are insufficient to predict scaling with model size. All final evaluations were **0/16**. No accuracy threshold was reached. [B](evidence/fullB.json) and [C](evidence/fullC.json) were earlier bring-up trials with different instrumentation and cold-start behavior. They are excluded from the table.

## Failure injection

We targeted only ranks launched for these trials. Timestamps are host Unix nanoseconds. Each gap is measured from issuing the signal to the next successful publication, including setup and restoration.

| Run | Failure | Recovery |
|---|---|---|
| [LoRA, two ranks](evidence/elasticA.json) | Rank 0 after v3, 1797322812004444180 | The launcher resumed and committed v4 at 1797322899195086932 (+87.19 s). All 9 groups committed once. |
| [Full weights, one rank](evidence/fullA.json) | Rank 0 after v1 | Manual resume recovered two ready groups, archived an interrupted 7.35 GB export and finished 4 steps. The initial service teardown waited on an active NCCL peer and required manual cleanup. Later runs shut down the inference service before the actor. |
| [Full weights, two ranks](evidence/fullJ.json) | Rank 1 after v2, 1797325495301410129 | The first automatic restart failed to form the Gloo group. We scoped rendezvous keys by launch and retry, and manually resumed v2. |
| Same run after the fix | Rank 1 after v3, 1797325672516219854 | Automatic restart, v4 at 1797325795015775453 (+122.50 s). The job continued to v7 with optimizer and RNG restored. |

The two-rank full-weight run used verified ManiSkill replay and paged states. It consumed groups 0, 1, 2, 4, 5, 6 and 7 once each. Unfinished group 3 depended on a retired version and was discarded on resume. The output records a single rejection and 530 supervised tokens. The held-out score was 0/16. Some vLLM shutdowns emitted a Python resource-tracker warning about a semaphore, even when all processes exited. Long-run leak freedom remains unproven.

## Read-only verification

[Checkpoint audit](evidence/audit.json) covers all 152 committed revisions from ten full runs, the nine-step LoRA restart and the 100-step contact job. The verifier checked registry, model weights, optimizer and scheduler files, rank RNG digests and unique committed group IDs. We released the transient model and optimizer files of the nine small bring-up and timing runs after verification. The aggregate receipts are retained. No checkpoint weights are distributed in this repository.

## Reproduce

Choose three available GPUs, set `MODEL` to the 0.8B model directory and `MANISKILL_PYTHON` to the isolated simulator interpreter. Reserve sufficient storage for full model and optimizer files. This benchmark writes on every update. Do not reuse output directories except with `--resume`.

```bash
export TRAIN_GPU=5 TRAIN_GPU_2=6 POLICY_GPU=0
export OUT="$PWD/runs/full-sequential"
roboareal train --config configs/contact-full-dp.json
roboareal status "$OUT" --summary
roboareal verify "$OUT" --all

python - <<'PY'
from pathlib import Path
import json
config = json.loads(Path("configs/contact-full-dp.json").read_text())
config["options"]["overlap_checkpoint"] = True
Path("runs/full-concurrent.json").write_text(json.dumps(config))
PY
export OUT="$PWD/runs/full-concurrent"
roboareal train --config runs/full-concurrent.json
roboareal verify "$OUT" --all
```

For the seven-step run, set `training.steps=7`, `training.max_groups=48`, `options.eval_every=7`, `options.verified_replay=true` and `options.dedup="pages"` in the concurrent configuration. Use `--max-restarts 2` for bounded retries. A previously stopped job also needs `--resume`. The lifecycle tests were controlled fault injections. Avoid sending signals to processes on shared systems without verifying ownership, run, rank, attempt and PID.

The restart mechanism uses [torchrun's restart counter](https://docs.pytorch.org/docs/stable/elastic/run.html) and [PyTorch distributed stores](https://docs.pytorch.org/docs/stable/distributed.html). Group membership is fixed for a resumed checkpoint. Elastic changes to the number of training ranks require a separate resharding protocol.
