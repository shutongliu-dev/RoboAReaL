### RoboAReaL experiment log · 15 December 2026

- [LIBERO dual-view continuation, reset fidelity and lookahead](libero.md)
- [Physical state transfer and one vs two OpenPI replicas](service-scaling.md)
- [Paired vLLM evaluation and first-call drift](../../evaluation.md)
- [Per-rank training time and LoRA gradient audit](../../profiling.md)
- [Checkpoint retention and verification](../../checkpoints.md)

- [100 continuous updates on two external agents, held-out results and the SGLang proxy](external.md)
- [Serving simultaneous policy versions](mixed-version.md)

- [Full-parameter training, paired publication costs and elastic failures](full-training.md)
- [Physical state, continuation checks and two-level forks](physical.md)
- [How to checkpoint an agent and its tools](../../physical-state.md)

All runs here used a **single shared eight-H100 host**. Different jobs used subsets of these GPUs. Device-wide samples include other tenants. Rates start with the first group admitted and end at the last recorded decision or publication. They include restarts inside that interval and exclude initial deployment and final evaluation. Artifacts contain aggregate results and policy hashes. Raw agent prompts, credentials, images and host paths stay with the private runs.

The actor used the [AReaL v2.1.1](https://github.com/areal-project/AReaL/tree/v2.1.1) FSDP PPO actor and trainer with LoRA, Qwen3.5-9B, Python 3.11.11, PyTorch 2.11.0+cu129, Transformers 5.8.1, PEFT 0.19.1 and vLLM 0.20.2+cu129. These installed versions exceed some [upstream dependency bounds](https://github.com/areal-project/AReaL/blob/v2.1.1/pyproject.toml). The observations below apply to this deployment.

#### Controlled contact workload

ManiSkill PushCube-v1 and PullCube-v1 each start in a hover or contact-ready pose. A fixture positions the gripper using simulator state. The decision policy sees the task identity and RGB and can issue `lower()`, `push()` or `pull()` for up to seven decisions. This uses the Uni-Robot-Agent toolkit and code bridge with a recipe-owned loop. An agent with its own reasoning loop is a separate workload below.

| Checkpoint | 0 | 20 | 40 | 60 | 80 | 100 |
|---|---:|---:|---:|---:|---:|---:|
| [Validation](evidence/contact-100.json), seeds 101–104 | 0/16 | 0/16 | 12/16 | 16/16 | 16/16 | 16/16 |
| [Additional evaluation](bench/eval-100/evaluation.json), seeds 201–208 | 0/32 | 0/32 | 24/32 | 32/32 | 32/32 | 32/32 |

Training seeds 17–24. Both sets reuse the two tasks, dynamics, prompt and fixture. At step 40 the second set had 16/16 contact and 8/16 hover. The first measured 75% point on validation corresponds to 473.4 s and 0.263 GPU-hours (two devices × wall time). Evaluation ran after training. This is a time to a saved checkpoint, excluding evaluation. One run cannot establish a time-to-accuracy improvement or generalization to new tasks.

100 updates took 1,180.56 s. Of 186 groups (744 episodes), 85 had identical rewards and one had no pairwise signal. The 100 consumed groups contained 400 episodes. The zero-advantage optimization skipped 126. The actor trained on 5,243 response tokens with zero prompt tokens in the loss. Observed policy lag was 0/1/2 updates for 11/21/68 groups.

The [original run](evidence/contact-base.json) at `3dd0009` exhausted its 128 group budget at 11/18 updates. It had 116 equal-reward groups and an unfinished admission. [Separate evaluation](bench/base-eval/evaluation.json) returned 0, 9 and 8 hits out of 32 at steps 0, 6 and 11. Learning rate, duration, deployment and caching changed between runs. Do not attribute accuracy or throughput differences to any individual optimization.

In the [restart experiment](evidence/restart-demo.json), the training process was killed after one publication. On restart one completed result and two unfinished admissions were pending. The new controller moved inference to a different GPU, reused the committed optimizer, scheduler and RNG data, and committed groups 0–5 once each. This checks recovery of a live queue. Asynchronous generation and timing can change after a restart.

#### External agent workload

[Uni-Robot-Agent](https://github.com/Open-RUA/uni-robot-agent) CodexAgent and [Qwen Code](https://github.com/QwenLM/qwen-code) ran their own loops in separate processes. They used scoped local model endpoints and HTTP/MCP tools. The [adapter](../../../examples/blackbox_agent/manipulation.py) owns the task, setup, program parser, termination receipts and simulator reward. Each group shares its harness and physical task. A six-turn cap can end an episode even after a successful motion.

| Run | Updates | Complete episodes | Trained responses | Prompt tokens | Loss tokens | Observation time |
|---|---:|---:|---:|---:|---:|---:|
| [First run](evidence/external-first.json) | 4 | 14 | 44 | 354,847 | 2,971 | 1,476.85 s |
| [Four slots](evidence/external-proj.json) | 8 | 24 | 93 | 808,872 | 5,304 | 521.46 s |

The first run hit GPU memory pressure on update two and resumed on another GPU. Three groups were dropped when the Qwen Code turn limit was misclassified as an infrastructure failure. The four-slot run counts exit 53 only with a matching limit message. Ten episodes reached this limit. Four of twelve groups had equal rewards. Eight of twelve push episodes succeeded, zero of twelve pull episodes succeeded. These are on-training rollouts with changing policies. The actor used ten URA and six Qwen Code episodes. The adapter sent 217 images across consumed calls, 188 processor cache hits and 70 non-prefix transitions. Median external process time was 41.80 s, while median simulator step service time per episode was 0.17 s. Concurrency, failure handling, hardware and projection also changed. This pair is unsuitable for estimating speedup.

#### Fixed-input vocabulary projection

[All six trials and pairwise comparisons](bench/grad-compare/comparison.json) replay group 4 from the first external run with identical starting weights, 72,255 context tokens and 660 supervised tokens. Each run starts a new actor process. Pairs alternate order. Step times include batch loading, proximal scoring, backward, pre-optimizer gradient capture and the optimizer step. They exclude model load and policy publication. Peak is PyTorch allocated memory on the training GPU.

| HF output projection | Trials | Median step | Median peak |
|---|---:|---:|---:|
| All positions | 3 | 23.965 s | 32,054 MiB |
| Supervised rows | 3 | 21.364 s | 24,895 MiB |

Supervised projection saved 22.3% peak memory and 10.9% median step time in this warm comparison. An earlier cold selected-row trial took 41.9 s. Across dense repeats, the median relative L2 difference was 0.418% for gradients and 4.74% for LoRA deltas. Across dense vs selected it was 0.645% and 6.71%. The median cross-mode gradient cosine was 0.999978. A double-precision unit test checks prompt gradients through the full model prefix. Different GPU reductions can change the optimization trajectory. Keep `options.response_logits` opt-in. Unsupported attention layouts, tensor/sequence parallelism and critics fail closed.

#### Reproduction

Use the repository checkout with the simulator and both agent dependencies available. Set `MODEL`, `MANISKILL_PYTHON`, `URA_ROOT`, `URA_PYTHON`, `NODE_BIN`, `QWEN_CLI`, `TRAIN_GPU` and `POLICY_GPU`. Use a fresh output path for each job. The original four-step run predates the corrected turn limit handling. Select an on-policy group with the initial policy and nonzero advantages for each fixed-input replay.

```bash
export OUT="$PWD/runs/contact-100"
roboareal train --config configs/contact-100.json
roboareal status "$OUT" --summary
python -m recipes.rua.evaluate "$OUT" --output "$PWD/runs/contact-held" \
  --policy-gpu "$POLICY_GPU" --render-gpus "$POLICY_GPU" "$POLICY_GPU" \
  --steps 0 20 40 60 80 100 --seeds 201 202 203 204 205 206 207 208

export OUT="$PWD/runs/external"
roboareal train --config configs/external-cube.json
python -m recipes.rua.projection_bench "$OUT" "$PWD/runs/projection" \
  --gpu "$TRAIN_GPU" --pairs 3 --group "$INITIAL_GROUP"
```

For the four-slot experiment change training to 8 steps, 24 groups, maximum lag 2, episode timeout 420 s and port 29847. Set `options.workers_per_gpu=4`, `options.max_sequences=6` and `options.response_logits=true`. The longer [external configuration](../../../configs/external-100.json) also changes learning rate to 3.5e-5, training budget to 100 steps and maximum admissions to 280. It preserves the group size of two.

### Two training ranks

[Fixed-group strong scaling](bench/strong-long2/comparison.json) uses the same external URA group 4 and the response-only projection above. One rank processed 72,915 input tokens. On two ranks the partitions contained 36,497 and 36,418 tokens, including 247 and 413 supervised targets. Each pair starts with the same weights. The job alternates which configuration goes first and measures the slowest rank. Times exclude service startup, sampling and publication.

| FSDP ranks | Step 1 | Step 2 | Step 3 | Median step | Median peak per GPU |
|---:|---:|---:|---:|---:|---:|
| 1 | 26.18 s | 21.66 s | 20.98 s | 21.66 s | 24,895 MiB |
| 2 | 34.43 s | 16.23 s | 13.96 s | 16.23 s | 17,198 MiB |

The median speedup was 1.33× at 66.7% parallel efficiency. Median aggregate actor GPU-seconds **increased** from 21.66 to 32.47. The first pair favored one GPU. Shared-machine contention, initial compilation and three repeats make generalization risky. Median cross-configuration gradient cosine was 0.999981 and relative L2 difference was 0.610%. This tests a fixed input, with no inference or physics in the measured region.

[Online restart](evidence/dp10.json) used two actor GPUs, one policy GPU and the [ten-step configuration](../../../configs/contact-dp.json). After committing v4 we terminated the second actor in this test and manually relaunched the same command with `--resume`. The restart found groups 4, 5 and 6 ready. The next commit landed 100.004 s after the fault, including the manual delay. The final journal committed groups 0 through 9 exactly once, with 578 response targets and zero context targets. Evaluation initially failed when parsing the device list. After fixing that error, a second resume evaluated the ten completed steps with no further optimizer update. The final process therefore reports null for optimizer and RNG restore. Held-out success was 0/16 at v0, v5 and v10. This is a fault recovery check. It gives no evidence of improved task success.

```bash
# Provide an initial, non-degenerate group from an external run in EXTERNAL.
python -m recipes.rua.projection_bench "$EXTERNAL" "$PWD/runs/strong" \
  --gpu "$TRAIN_GPU" --extra-gpus "$TRAIN_GPU_2" --group "$INITIAL_GROUP" --pairs 3
export OUT="$PWD/runs/two-actors"
roboareal train --config configs/contact-dp.json
# In case of interruption
roboareal train --config configs/contact-dp.json --resume
```
