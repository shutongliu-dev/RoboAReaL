# Two external agents, one continuous trainer

[Training counters](evidence/external-100.json) · [Checkpoint audit](evidence/verify100.json) · [Per-case decisions](evidence/external-100-cases.json) · [Recipe](../../../configs/external-100.json)

AReaL committed **100 updates** of Qwen3.5-9B on real ManiSkill episodes. The two external agents retained their own conversation, tool selection, stopping and context policies. We used Uni-Robot-Agent CodexAgent over the REST gateway and Qwen Code over HTTP MCP. Four resident simulators shared one inference GPU with vLLM, and a separate GPU ran the actor. Each admitted group used one agent, one scene and one immutable behavior policy. Two group slots ran concurrently.

## What changed during training

The recipe cycles through PushCube and PullCube, two scripted initial arm heights and seeds 17–20. The adapter uses the object pose to set up the scene. Each agent sees the rendered view and gripper position after setup and can write short motion programs. The [adapter](../../../examples/blackbox_agent/manipulation.py) combines simulator success, 0.05 times the rounded final dense reward, and a 0.02 penalty per invalid program. For evaluation we count actual simulator success, including all capped attempts.

Across 190 completed groups, 84 had equal rewards and six were too stale. The 100 admitted updates used 20 groups at lag zero, 49 at lag one and 31 at lag two. There were 190 episodes per agent, 2,147 retained model calls (382 post-terminal and two undelivered calls excluded) and 9,736 post-setup physical steps. We count only groups with a complete rollout manifest. Five extra attempt directories from the restart are excluded.

Training used 73,999 response targets from 1,127 calls. No prompt positions contributed to loss. Of the 2,602 image references on these calls, 2,366 reused processor outputs. The actor still computed the forward pass. More than three quarters of successive model inputs diverged from a strict prefix. The recorder preserves each call's actual tokens, images and response boundaries.

The run resumed after v29 with optimizer and RNG restoration. Per-rank token receipts became available for the remaining 71 updates. The observation interval of 6,398.65 s includes the interruption and excludes initial startup and separate evaluation. This works out to 56.26 updates/hour, 0.0594 completed episodes/s and 11.56 supervised tokens/s. [Measurement scope](README.md) applies.

## Same 32 held-out cases per checkpoint

There are 4 disjoint seeds (201–204) × 2 tasks × 2 initial stages × 2 agents. We did one rollout per case at each checkpoint, with the original agent sampling behavior. Gains and losses are relative to v0 on that exact case. The last column counts Qwen Code exits due to its maximum session turns. Such an exit can happen after a successful action.

| Update | URA / 16 | Qwen Code / 16 | Total / 32 | Gained | Lost | Turn limit |
|---:|---:|---:|---:|---:|---:|---:|
| [0](bench/panel02/evaluation.json) | 6 | 6 | 12 | 0 | 0 | 14 |
| [25](bench/panel02/evaluation.json) | 2 | 6 | 8 | 3 | 7 | 13 |
| [50](bench/panel50/evaluation.json) | 7 | 7 | 14 | 4 | 2 | 13 |
| [75](bench/panel75/evaluation.json) | 3 | 8 | 11 | 3 | 4 | 15 |
| [100](bench/panel100/evaluation.json) | 6 | 5 | 11 | 2 | 3 | 12 |

**No sustained improvement.** Every held-out success came from pushing. Training had 124/192 PushCube successes and only 1/188 PullCube successes. On PullCube the agents issued only pushes in 122 attempts, tried both directions in 60, only pulls in three and neither in three. A [fixed direction control](bench/physicalpull/controls.json) lowered the hand once and repeated a 6 cm sweep until termination. The correct direction solved 8/8 held-out pulls and 6/8 training pulls. This checks task feasibility. It cannot identify whether the prompt, observations, action selection or supervision caused the gap.

## Reproduce the comparison

Follow the [deployment notes](../../standalone.md) and supply both external agent installations. Use a fresh run directory for each experiment and a free policy port. Held-out evaluation reads immutable archived weights. It never consumes training groups.

```bash
roboareal train --config configs/external-100.json
roboareal verify --all "$OUT"
roboareal evaluate "$OUT" --output "$OUT-panel" --steps 0 25 50 75 100 \
  --policy-gpu "$POLICY_GPU" --render-gpus "$POLICY_GPU" --port 29868 --seeds 201 202 203 204
python -m examples.blackbox_agent.panel_analysis "$OUT" "$OUT-cases.json" "$OUT-panel"
python -m examples.blackbox_agent.physical_controls "$OUT-controls" --sim "$MANISKILL_PYTHON" --gpu "$POLICY_GPU"
```

## AReaL OpenAI Proxy and SGLang

The [proxy recipe](../../../configs/proxy-cube.json) uses the installed AReaL 2.1.1 `OpenAIProxyWorkflow` and SGLang inference engine. The recorder associates each session with its original policy version and recovers per-call multimodal actor inputs. It preserves the submitted tool protocols. The server used SGLang 0.5.10.post1, PyTorch 2.9.1 and Transformers 5.3.0 in an isolated environment. Set `SGLANG_PYTHON` to this interpreter and retain the trainer's original dependencies. We set the Triton attention backend, PyTorch sampling and disabled the radix cache. The proxy can warn about dropped `parallel_tool_calls`, `reasoning_effort` and `stream_options`. This trial does not validate those options.

The LoRA manager expected dimensions on the outer HF configuration. The launcher forwards only missing dimensions from `text_config` with SGLang's `--json-model-override-args`. Neither upstream source nor weights are modified. The tested adapter used rank 8 on `down_proj` in layers 27 and 31. Other target modules need separate verification.

| Run | Completed groups | Updates | Responses trained | Prompt targets | On-policy logprob MAE p50 |
|---|---:|---:|---:|---:|---:|
| [Lag up to 1](evidence/sg2.json) | 4 | 2 | 1,358 tokens | 0 | 0.03078 |
| [Lag 0](evidence/sg3.json) | 9 | 5 | 3,080 tokens | 0 | 0.03373 |

[First audit](evidence/verify-sg2.json) · [Second audit](evidence/verify-sg3.json) · [Eight-case panel](bench/sgpanel/evaluation.json)

For the second run set `training.steps=5`, `max_groups=24`, `max_lag=0`, `lr=0.00012` and `options.concurrent_groups=1`. Five updates passed through successive published policies, with 45 visual calls out of 55 trained calls and 131 image references. On seed 201, reloading v0 and v5 through the same backend yielded 3/8 each. This validates the serving, training and reload path. The two runs have different concurrency and learning rates, so comparing their throughput would be misleading.

## Additional training runs

The [four-sample recipe](../../../configs/external-g4.json) completed [64 updates over 528 external episodes](evidence/external-g4.json). [All 64 checkpoint versions verified](evidence/verify-external-g4.json). The 32-case held-out panel scored [7 at initialization and 11 at step 16](bench/g4eval16/evaluation.json), then [13 at step 32](bench/g4eval32/evaluation.json). There is no step-64 held-out score in these artifacts. The counts do not show whether training retained the intermediate gain.

A separate [single-rank 0.8B full-parameter run](evidence/ext-full.json) processed 24 external agent episodes and committed [three verified updates](evidence/verify-ext-full.json). It recorded zero physical steps. It exercises the weight and token pipeline only. The [two-rank 4B LIBERO run](libero.md#two-rank-full-parameter-regression) supplies a stronger physical check.
