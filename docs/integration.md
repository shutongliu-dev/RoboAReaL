# Connect an agent

Run the [scripted agent](../examples/blackbox_agent/README.md) first. It opens a local HTTP session, observes a target and calls tools from a separate process. The host scores the final position. Use a new output directory for each attempt.

```bash
python -m examples.blackbox_agent.run_qwen_code_mcp --env goal2d --agent minimal --output runs/agent-demo
```

Expect `"reward": 1.0`. Add `--move-limit 1` to try a failed task.

## Use an existing command

An agent that owns its simulator can run as a subprocess. Supply its command as an argument list and a trusted project function to grade its outcome. For a minimal local plan check use an existing folder for `model`. Training requires real weights and the [training environment](training.md).

```python
import sys
from roboareal import RoboAReaL

job = RoboAReaL(
    config=dict(
        model=".", output="runs/my-first-job",
        actor_gpus=[0], inference_gpus=[1], render_gpus=[1],
        training=dict(steps=4, group_size=2, max_groups=24, max_model_len=24576),
        options=dict(workers_per_gpu=4, concurrent_groups=2),
    ),
    agent=[sys.executable, "-m", "my_project.agent"],
    tasks=[{"seed": 17}, {"seed": 18}],
    reward="my_project.scoring:grade",
)
print(job.plan())
```

`plan()` checks configuration, paths and device assignments without importing your project, allocating devices or creating files. Replace `my_project` with an installed package. From a normal Python module you can also pass importable top-level functions directly. The same job can use a YAML file with `MODEL` and `OUT` set in the environment.

```yaml
model: ${MODEL}
output: ${OUT}
actor_gpus: [0]
inference_gpus: [1]
render_gpus: [1]
training:
  steps: 4
  group_size: 2
  max_groups: 24
  max_model_len: 24576
options:
  workers_per_gpu: 4
  concurrent_groups: 2
agent:
  command: [python, -m, my_project.agent]
  tasks: [{seed: 17}, {seed: 18}]
  reward: my_project.scoring:grade
```

## Episode contract

Every group uses one task, chosen by cycling through this list. Agent processes get separate working directories by default. For an uninstalled script, use an absolute executable and script path. If you override `agent.cwd`, write run-specific files to `ROBOAREAL_AGENT_DIR`. Avoid embedding keys in command arguments or configuration. The controller records both for reproducibility. Run trusted agents and adapters only.

| Agent input | How to use it |
|---|---|
| `OPENAI_BASE_URL` and `OPENAI_API_KEY` | Let the OpenAI SDK read them from the process environment. Use the supplied endpoint for every trained call. |
| `ROBOAREAL_MODEL_NAME` | Pass this exact behavior alias in each chat request. |
| `ROBOAREAL_AGENT_CONTEXT` | Read this JSON file for the task, session ID and negotiated capabilities. |
| `ROBOAREAL_GATEWAY_URL` and `ROBOAREAL_GATEWAY_TOKEN` | Connect to the episode's tool service when using managed tools. |
| `ROBOAREAL_AGENT_DIR` | Private process artifacts, including stdout and stderr. |

The reward hook takes `(episode, process)` and returns a finite number. For a simulator run by the agent, use your project's trusted evaluator on the saved execution trace. A managed environment can supply its own score, for example `return float(episode.observation["success"])`. Never accept the model's assertion of success as an independent check. The run must produce captured model calls. A failed subprocess or timeout is distinct from a completed low-reward attempt.

| Optional project function | Signature and responsibility |
|---|---|
| `environment` | `(slot, gpu) -> adapter` creates one reusable simulator per slot. Each task then needs an integer seed. |
| `setup` | `(episode)` registers tools in the session gateway and can register cleanup with `episode.on_close`. Call `episode.finish()` when physics reaches its terminal state. |
| `evaluation_tasks` | `(seeds) -> iterable[dict]` supplies held-out tasks. The command adapter rejects identical training tasks. Check scene and distribution overlap in your project. |

For a separate simulator process, add [workers](simulation.md#workers) to the agent mapping. For custom reset plans or capability negotiation, replace `agent` with a `rollout` factory like the [ManiSkill adapter](../examples/blackbox_agent/manipulation.py).

## REST and MCP

The gateway handles tools and sessions. Send model calls to the supplied policy endpoint. Training needs captured token IDs and log probabilities. Native AReaL uses its OpenAI proxy for that capture.

- `GET /health`, `GET /v1/resources`, `GET /v1/tools`.
- `POST /v1/sessions` `{owner, session_id?}` → agent session.
- `POST /v1/sessions/{agent}/environment/open` `{profile, seed}` → environment
  session + first observation.
- `POST /v1/sessions/{agent}/environment/{reset|observe|step|snapshot|restore|close}`.
- `POST /v1/tools/{name}/call` `{arguments, session_id?}` or `POST /v1/tools/call`
  with `{name, arguments}`. `/mcp` supports JSON-RPC `initialize`,
  `notifications/initialized`, `tools/list` and `tools/call`. Image-bearing
  observations are returned as MCP image content.
- `POST /v1/sessions/{id}/reward` `{value, breakdown?, interaction_id?}` or
  `POST /v1/reward`.
- `POST /v1/sessions/{id}/state/snapshot` with optional `agent_context`,
  `tool_state`, `controller_state`, `rng`, `observations`, `complete`.
  `POST .../state/restore` `{key}`.
- `GET /v1/sessions/{id}/trajectory` returns resource events + rewards.
- `POST /v1/sessions/{id}/finalize` closes and returns reward summary.
- All routes accept optional `Authorization: Bearer <token>`.
