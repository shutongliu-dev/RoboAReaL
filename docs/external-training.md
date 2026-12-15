# Training on external agent calls

> For new projects start with the [continuous trainer](quickstart.md). This page records the earlier two-update integration experiment. [Current training results](evidence/2026-12-15/external.md) include optimizer and RNG recovery.

For continuous training, start with the [external agent recipe](evidence/2026-12-15/external.md).
It keeps the actor, optimizer and policy service resident and provides fixed-panel evaluation.
The experiment below documents the earlier two-call integration for comparison.

On 2026-12-15 we ran Qwen Code 0.29.4 and Uni-Robot-Agent 0.2.0 CodexAgent against Qwen3.5-9B on one shared H100 server. Both agents controlled a simulated Panda through the same resource gateway. We trained one LoRA update per harness and verified the final adapter in two fresh simulator sessions. [Recorded results](evidence/external-20261215/rounds.json) include token counts, image counts, per-rank timings, gradient norms, weight digests and final tool calls.

## What the robot did

ManiSkill supplied the PushCube-v1 scene at seed 17 with CPU physics and GPU rendering. The subtask was to move the tool center point within 3 cm of a fixture near the cube. The gateway supplied both Cartesian coordinates and JPEGs. A run could solve the subtask from the coordinates alone. We measured neither completion of the full pushing task nor the contribution of vision.

Both agents kept their own execution loops. The example supplied robot prompts, tool descriptions and a one-motion budget. URA called a Toolkit backed by the REST gateway. Its local tool named `finish` mapped to `finish_task`. Qwen Code used HTTP MCP. The simulator measured the final error independently of the agent's success claim. Repeated finish calls could not accumulate reward. An additional move after the budget returned feedback without advancing physics.

## Two verified updates

| Source | Adapter | Training GPUs | Errors within the training pair | Calls with images / total | Answer tokens | Update time |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| URA | v0 → v1 | 1 | 82.64 mm, 0.14 mm | 5/7 | 963 | 75.36 s |
| Qwen Code | v1 → v2 | 2 | 61.28 mm, 3.47 mm | 5/7 | 695 | 94.97 s |

Each pair contained one miss and one hit under the same task prompt and limits. URA chose the motion length. The first four Qwen Code attempts in the unrestricted-length one-move trial all reached the fixture. A separate trial asked Qwen Code for six simulation steps. We used the first two completed episodes in that trial. The other two later succeeded. The runs differ in both prompt length and training hardware, so the timings cannot measure scaling. Earlier integration attempts included an invalid 50-step command that killed the worker, a turn-limit exit and a timeout. The collector rejects failed processes and tool transport errors.

The recorder took token IDs and behavior log probabilities from vLLM. For streaming calls it read the generated token chunks before chat parsing. An ephemeral client key identified each session by SHA-256. The join checked the session time range, alias, revision and policy fingerprint. Calls starting after the reward were excluded. The actor trained on 1,658 response tokens across 14 calls. All 127,097 prompt positions were excluded from the loss. The maximum per-rank mean absolute log probability discrepancy was 0.015. The two ranks in the second update reconstructed identical weights.

We reused AReaL's FSDP PPO actor with group-relative advantages. Each update launched a separate training process. Only the LoRA weights carried forward. Optimizer and scheduler state restarted. The updates and publications ran sequentially. The experiment does not demonstrate continuous asynchronous training or improvement in success rate.

| Fresh v2 check | Model calls through reward | Executed moves | Final error | Physical reward |
| --- | ---: | ---: | ---: | ---: |
| URA | 5 | 1 | 4.88 mm | 1 |
| Qwen Code | 3 | 1 | 3.47 mm | 1 |

Both checks reused seed 17. The prompt requested six steps. URA used five, then requested a second move which the budget rejected. Qwen Code used six. The reward measured position only. No generalization or instruction-following score follows from these checks.

## Reproduce the path

Start with the [standalone environment](standalone.md) and an existing native LoRA run with its initial adapter and `run.json`. Use absolute paths. Set `MANISKILL_PYTHON`, `URA_ROOT`, `URA_PYTHON`, `QWEN_CLI` (JavaScript entry) and `NODE_BIN`. The launcher also accepts a `qwen` executable on PATH. Choose available GPU IDs. Use a private, trusted directory since raw traces contain model inputs. The example below uses a loopback vLLM service and a fresh run directory.

```bash
export PYTHONPATH="$PWD:$PYTHONPATH" AREAL_SPMD_MODE=1
export SOURCE=/path/to/native-run RUN=/path/to/new-run
export EX=examples/blackbox_agent URL=http://127.0.0.1:29731
python "$EX/serve_external.py" --source-run "$SOURCE" --root "$RUN" --policy-gpu 3
```

Keep that terminal open. In another terminal with the same exports, collect sessions and run one update. Each invocation needs a new output name. The tools allow up to 40 steps per motion. Use identical settings within a group.

```bash
episode() {
  python "$EX/run_qwen_code_mcp.py" --env maniskill --agent "$1" \
    --output "$RUN/$2" --seed 17 --render-gpu 4 --policy-url "$URL/v1" \
    --model-name "roboareal-v$3" --move-limit 1 --max-turns "$4" --task-text "$5"
}
update() {
  local source="$1" name="$2" gpus="$3" ranks="$4"
  shift 4
  python "$EX/collect_group.py" --source-run "$source" --traces "$RUN/traces" \
    --output "$RUN/$name.json" "$@" || return 1
  CUDA_VISIBLE_DEVICES="$gpus" python -m torch.distributed.run --standalone \
    --nproc-per-node "$ranks" --module roboareal.trainer.scaling --steps 1 \
    --source-run "$source" --collected-group "$RUN/$name.json" --output "$RUN/$name" || return 1
  python "$EX/publish_adapter.py" --root "$RUN" --output "$RUN/$name" --url "$URL"
}
task='Call observe_robot first. You have one move_robot command to reach the fixture returned by observe_robot. Choose motion parameters. Then call finish_task to report whether the distance is within 3 cm.'
short="${task/Choose motion parameters./Use exactly 6 simulation steps and choose the speed yourself.}"
episode ura u11 0 4 "$task"
episode ura u12 0 4 "$task"
update "$SOURCE" ura-first 2 1 "$RUN/u11" "$RUN/u12"
episode qwen-code q31 1 7 "$short"
episode qwen-code q33 1 7 "$short"
update "$RUN/ura-first" qwen-next 2,0 2 "$RUN/q31" "$RUN/q33"
episode ura uv2 2 7 "$short"
episode qwen-code qv2 2 7 "$short"
python "$EX/audit_rounds.py" --root "$RUN" --updates "$RUN/ura-first" "$RUN/qwen-next" \
  --sessions "$RUN/uv2" "$RUN/qv2"
```

Sampling is stochastic. If all returns match, the exporter stops before training. Collect more episodes under the same conditions and include them in the group before continuing. Inspect the physical outcomes separately from CLI termination. Stop the service with Ctrl+C when finished.

## Upstream proxy status

In a separate environment overlay we added `litellm==1.81.3` and `fastuuid==0.14.0`. With `LITELLM_LOCAL_MODEL_COST_MAP=True`, `python -m roboareal.areal_bridge` found all seven components of AReaL 2.1.1. An in-process FastAPI client received HTTP 200 from the upstream rollout server's `/health` route with `initialized=false`. The two training rounds used the repository's vLLM recorder. Live inference and training via the upstream OpenAI proxy still need verification.
