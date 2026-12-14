# Standalone RUA training on H100

RoboAReaL runs a Qwen3.5-9B model against ManiSkill using AReaL 2.1.1, vLLM 0.20.2 and LoRA. The training directory contains only the framework, the public robot recipes and their configs. The experiment reused local Python environments, weights and simulator assets. See [standalone installation](standalone.md).

## Reproduction

Install [Uni-Robot-Agent](https://github.com/Open-RUA/uni-robot-agent/tree/a60cf700a2ff2f97bc330900eaebec2a122baf9d) at the tested source revision in the controller environment, or put its import root on PYTHONPATH. The default worker protocol needs no extra dependencies. For binary transport install msgpack in the controller and simulation environments.

```bash
export MODEL=/models/Qwen3.5-9B MANISKILL_PYTHON=/envs/maniskill/bin/python
export TRAIN_GPU=0 POLICY_GPU=1
export VARIANT=contact OUT=runs/contact
bash recipes/rua/train.sh --steps 18 --turn-limit 7 --max-groups 128 --max-lag 2 \
  --lr .001 --render-gpus 0 1 2 3 --profile-gpu
python -m recipes.rua.audit "$OUT" > "$OUT/audit.json"
python -m recipes.rua.report "$OUT" > "$OUT/report.json"
python -m roboareal.timeline "$OUT"
python -m recipes.rua.evaluate "$OUT" --output runs/contact-test --steps 0 18 \
  --seeds 201 202 203 204 205 206 207 208 --policy-gpu 1 --render-gpus 0 1 2 3
```

The timeline command writes an offline HTML viewer and a Perfetto JSON trace. The GPU curves include any other activity on those devices. Set a fresh output directory per run. The evaluation command reads published adapters and writes separate traces. It supports partial journals, checks digests and can run a fixed-policy concurrency sweep with `--scale`.

### Task and metric

- A script positions a Panda next to a cube on PushCube-v1 and PullCube-v1. It uses simulator object position only during setup. The two starting heights are about 15 cm and 3 cm. The agent must slide the cube into the goal. Physics runs on CPU, RGB rendering runs on GPUs, and an episode stops at environment success, termination, 50 simulation control steps including setup or the agent turn limit.
- Seeds 17 through 24 provide 32 training starts. Seeds 101 through 104 provide 16 validation starts for contact. Seeds 201 through 208 provide 32 further starts. Each seed contributes both tasks and heights. These are correlated starts on two task families. A generated group reuses a physical decision state. The loss uses the sampled response tokens from its new suffix, with no prompt, tool observation or ancestor loss.
- The contact policy observes a fresh RGB frame, task name and rounded TCP height, and generates one Python tool call per turn. It can lower the hand or slide forward or backward by 6 cm. Program mode allows two calls per turn and includes recent receipts. The bounded Cartesian planner uses analytic setpoints and feedback control. Complex obstacle avoidance and arbitrary Python are outside this benchmark.
- `program`, `tree`, `precision` and `contact` score success plus 0.05 times the rounded final dense reward minus 0.02 per invalid response. `milestones` scores success plus 0.05 for each threshold reached by peak tool-end reward at 0.25, 0.4, 0.6 and 0.8. A pair with different scores yields a training signal. A binary mixed pair requires one actual success. The distinction is important when most rewards differ only slightly.
- Time starts at first group admission and ends at the last update or completed rollout, excluding process startup and post-training evaluation. GPU-hours use elapsed time multiplied by assigned device count. Concurrent jobs shared devices, so this is a reservation estimate. The preselected 75% success threshold must be reached to report time or cost to that threshold.

## Training results

| Variant | Updates | Validation curve | Main finding |
| --- | ---: | --- | --- |
| program | 24 | 4/8 at all five checks | Only one lower call in 120 training episodes |
| tree | 24 | 4/8 at all five checks | Three fork generations sampled |
| precision | 24 | 8, 8, 16, 8 of 32 | The mid-run gain disappeared |
| contact | 18 | 0, 4, 4, 8 of 16 | Learned sliding when already at table height |
| contact-tree | 9 of 18 | 0, 4, 4 of 16 | Reached the group budget after policy collapse |
| SDK session with OpenPI | 4 | 2/8 before and after | 90 MCP calls in 16 training episodes, including 18 OpenPI calls |

The contact checkpoint also improved from 0/32 to 16/32 on the separate test seeds. It solved 16/16 contact-ready starts and 0/16 hovering starts. The input includes the task name, which reveals the intended direction. A policy can exploit that cue without reading the goal in the image. This is one training seed, a controlled multi-turn test and a useful regression case. It does not establish general long-horizon visual reasoning or stable learning across training seeds.

The program and tree runs used 7 turns, a learning rate of 0.0005, max lag 2 and four rendering workers. The precision run used 10 turns, 4 cm strokes, explicit geometry and 32 validation starts. Packing multiple calls into a training microbatch changed sampled-token log probabilities by 0.502 on average on the first test batch. The parity check reverted to one call per microbatch. Keep that default.

| 24-update comparison | Fixed | Online tree and adaptive sampling |
| --- | ---: | ---: |
| Elapsed seconds | 256.1 | 199.4 |
| Episodes per hour | 1,687 | 2,239 |
| Groups per hour with unequal paired rewards | 337 | 451 |
| Success/failure pairs | 8/60 | 1/62 |
| Optimizer updates per hour | 337 | 433 |

This joint ablation changes the sampling objective, group size and training-token count. It measures throughput under those choices. It cannot isolate a fork-only speedup. On contact-tree, revision 9 issued 1,517 push calls across 68 different decision states. All 111 completed groups at that revision had constant within-group rewards. Replay of committed checkpoints confirmed 4/16 at both revisions 6 and 9. The budget stopped the run. A faster sampler can waste compute when every branch repeats the same action.

## Runtime and execution

Set `session: true` in a copy of the program config to use upstream SingleTaskSession, its registered Qwen agent, CodePolicyBridge, HTTP MCP Robot client, serial executor and toolkit. RoboAReaL supplies the version-pinned model endpoint directly and owns trace recording. The agent uses a compact prompt built from registered capabilities. It parses a constrained subset of Python with an AST allowlist, never executing arbitrary model-generated code. The default in-process program mode keeps the toolkit, bridge and executor and skips per-episode HTTP setup.

For hybrid control add a `pi05` object containing `gpu`, `python`, `source` and `checkpoint`. The tested OpenPI package supplies the ManiSkill Franka10 config and normalization assets. Each invocation requests a ten-step chunk in pd_ee_delta_pose. Use `--backend-options /path/to/session.json --replica-gpus 2` to add a second policy server on the next loopback port. The two servers handled 63 and 70 train-plus-eval calls with zero recorded routing errors. All replicas must acknowledge the new immutable alias before it becomes active. Continuous batching is provided by each vLLM instance. The trainer itself runs on one GPU.

The state tree reserves per-task probability for training starts and uses an explicit auxiliary distribution over active descendants. It prefers decision prefixes whose continuations diverge in return. The allocator mixes coverage, estimated outcome variation, cost and changes in recent success. It can sample a second independent pair. Target/proposal and inverse inclusion factors correct pair advantages before PPO clipping and data rejection. They do not imply an unbiased estimate of the original full-episode objective. No gradient is applied to shared actions. Optional zero-advantage pruning retains the original episode denominator for the policy-only objective.

Worker placement accepts `nodes` as an array of host, root, python and gpu descriptors. Snapshots include controller contract, simulator RNGs, elapsed steps, history and tool state. Restores check physical state and compatibility. The hot cache has a 16 MiB serialized payload budget, each simulator retains up to 16 checkpoints, and tree capacity limits active descendants. Persisted checkpoints and audit history still grow on disk. Multi-host validity, comprehensive contact replay determinism, distributed actor training and RUAInfer integration remain open.

## Fixed-policy scaling

A separate sweep reused the collapsed ninth revision, eight held-out starts, one inference instance and four simulator workers. The order was 1, 2, 4, 4, 2, 1 concurrent rollouts. Average throughput was 1,906, 3,367 and 5,512 episodes per hour. Concurrency efficiency was 88.3% at two and 72.3% at four. All six trials achieved 2/8. One action sequence changed relative to the first trial, including in the repeated single-stream trial. This measures rollout concurrency on a shared machine. It does not measure scaling the trainer GPU count.

## Follow-up with milestone rewards

Run `VARIANT=milestones` and `VARIANT=milestones-tree` with `--steps 12 --max-groups 96 --turn-limit 7 --lr .0003 --max-lag 2 --profile-gpu` and four render devices. Both use the same prompt, starts, optimizer settings, held-out split and progress bins. The second config enables adaptive state selection, incremental pairs and a 25% auxiliary suffix objective where descendants are available. Its allocator gives binary outcome variation an 80% weight in forecasting. Both skip zero-advantage episodes in the actor while keeping the episode denominator.

| Measurement | Fixed | Adaptive with tree |
| --- | ---: | ---: |
| Held-out successes at updates 0, 4, 8, 12 out of 16 | 0, 0, 8, 8 | 0, 3, 8, 4 |
| Sampled groups / episodes | 49 / 196 | 20 / 62 |
| Mixed-success pairs | 11/98 | 8/31 |
| Informative groups per hour | 227 | 381 |
| First observed 50% success | 84.9 s | 89.2 s |
| Assigned GPU-hours to that check | 0.094 | 0.099 |
| Time to 12 updates | 190.2 s | 113.5 s |

The comparisons use the first **observed** 50% point as an exploratory metric. Neither run reached the prescribed 75%. Finishing twelve updates sooner did not yield a better final policy. At step 4 the adaptive variant solved two hovering starts. By step 8 it solved all contact-ready starts and lost both hovering starts. At step 12 it had also lost the pull task. Investigate per-task sampling, action diversity and checkpoint selection before expanding the training budget. A second, disjoint evaluation on seeds 301 through 308 gave 15/32 at step 8 for both recipes. At step 12 the fixed recipe retained 15/32 and the adaptive recipe fell to 8/32. All successes on that evaluation were contact-ready. No confidence interval across independent training seeds is available.

## Shared-memory transport

Run `python -m recipes.rua.hybrid --help` for required paths. Compare `--repeats 7` against `--repeats 7 --binary --shared-rgb` using identical device assignments. Each trial runs two preselected two-turn branches on two GPU renderers and one OpenPI process, alternating the order of serial and parallel modes after warm-up. The simulation channel supports bounded, length-prefixed MessagePack. In the local shared-memory mode each worker writes its own raw RGB buffer in a private directory under /dev/shm. A synchronous actor call reads a mapped NumPy view while the worker lease prevents a concurrent write. CPU readback and writes still copy pixels.

| Seven repetitions | JSON | Binary + shared RGB |
| --- | ---: | ---: |
| Bytes from simulation workers | 67,720,064 | 2,820,726 |
| Bytes sent to actor process | 32,313,150 | 855,960 |
| Median serial time | 573 ms | 497 ms |
| Median parallel time | 318 ms | 323 ms |

These counts cover the instrumented pipe directions including warm-up and migration. The maximum observed state-vector error on the cross-GPU continuation was 1.49e-8, with matching next action, elapsed steps and outcome. Smaller messages helped the serial median in this run. The parallel median did not improve. This is an opt-in transport.

### Running the SDK session

```bash
export VARIANT=session OUT=runs/session
bash recipes/rua/train.sh --steps 4 --turn-limit 7 --max-groups 48 --lr .0005 \
  --render-gpus 0 1 2 3 --replica-gpus 2 --max-lag 2 --profile-gpu
```

The supplied session config works without a VLA. For the tested hybrid route, copy it and add the following object at the top level. Substitute paths for a compatible OpenPI checkout and invoke the launcher with `--backend-options` pointing to the copy.

```json
{
  "pi05": {
    "python": "/envs/openpi/bin/python",
    "gpu": 1,
    "source": "/src/openpi-maniskill",
    "checkpoint": "/weights/pi05_maniskill_franka10/25000"
  }
}
```

See [recorded metrics](rua-gpu-results.json) for the checkpoint hashes, timing, tool counts, observed GPU utilization and per-version statistics. Run-level rates for a budget-exhausted experiment include completed rollouts after the final successful update. They exclude the unfinished group and teardown.
