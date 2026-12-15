# Integration guide: bring an external RUA agent

This guide wires an **existing external agent** to RoboAReaL. You do not need
to import `roboareal`, inherit a base class or rewrite its prompt/tool loop.

## 1. Host side: build the resource gateway

```python
from roboareal.resource_plane import ResourceGateway
from roboareal.resource_http import serve_gateway
from recipes.rua.env_adapter import ManiSkillWorkerAdapter

gateway = ResourceGateway(run_dir / "gateway")
gateway.attach_scheduler({"env": 1})                         # optional backpressure + profiling

# Register a simulator adapter. A factory returns a fresh adapter per session.
gateway.environments.register("maniskill", lambda: ManiSkillWorkerAdapter(
    python=MANISKILL_PYTHON, root=REPO_ROOT, gpu=7, task="PushCube-v1"))

session = gateway.open_agent_session("my-agent", session_id="agent-1")
env_id, initial_observation = gateway.open_environment(
    "maniskill", "my-agent", seed=17, parent_agent=session.session_id)

# Register tools observed by the scheduler. Handler receives (arguments, context).
gateway.tools.register_local("observe_robot", observe_handler, resources={"env": 1},
                             description="Return image + TCP + fixture")
gateway.tools.register_local("move_robot", move_handler, resources={"env": 1},
                             description="Move end effector toward [x,y,z]",
                             input_schema={...})
gateway.tools.register_local("finish_task", finish_handler, resources={"env": 1},
                             description="Submit task success/failure")
```

Start a resource service. `default_session_id` lets MCP-only CLIs attach tool
calls to a session without knowing the session id themselves:

```python
token = "random-local-token"
with serve_gateway(gateway, port=29610, api_key=token,
                   default_session_id=session.session_id) as (server, url):
    # url = http://127.0.0.1:29610 ; MCP endpoint = url + "/mcp"
    ...
```

## 2. Run the black-box process

The launcher injects only addresses, session id, task payload and standard
model environment variables:

```python
from roboareal.blackbox import AgentLaunchSpec, run_external_agent

run = run_external_agent(
    AgentLaunchSpec("my-agent", ["/path/to/agent", "--config", "agent.yaml"], timeout_s=300),
    gateway_url=url, model_url="http://127.0.0.1:29600/v1", model_name="qwen35-9b",
    session_id=session.session_id, output_dir=run_dir / "agent-run",
    task={"prompt": "Pick up the blue cube"}, extra_env={"ROBOAREAL_GATEWAY_TOKEN": token},
)
```

Injected variables: `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL`,
`ANTHROPIC_BASE_URL`, `ANTHROPIC_API_KEY`, `ROBOAREAL_GATEWAY_URL`,
`ROBOAREAL_SESSION_ID`, `ROBOAREAL_REWARD_URL`, `ROBOAREAL_AGENT_CONTEXT`,
`ROBOAREAL_CAPABILITIES`. The process sees the standard HTTP/MCP gateway; it does
not need to know worker topology or internal file layout.

For a minimal stdlib consumer, see
[examples/blackbox_agent/minimal_agent.py](../examples/blackbox_agent/minimal_agent.py).
For the real Qwen Code CLI and Uni-Robot-Agent launchers, see
[examples/blackbox_agent/README.md](../examples/blackbox_agent/README.md).

## 3. Resource API quick reference

- `GET /health`, `GET /v1/resources`, `GET /v1/tools`.
- `POST /v1/sessions` `{owner, session_id?}` → agent session.
- `POST /v1/sessions/{agent}/environment/open` `{profile, seed}` → environment
  session + first observation.
- `POST /v1/sessions/{agent}/environment/{reset|observe|step|snapshot|restore|close}`.
- `POST /v1/tools/{name}/call` `{arguments, session_id?}` or `POST /v1/tools/call`
  with `{name, arguments}`. `/mcp` supports JSON-RPC `initialize`,
  `notifications/initialized`, `tools/list` and `tools/call`; image-bearing
  observations are returned as MCP image content.
- `POST /v1/sessions/{id}/reward` `{value, breakdown?, interaction_id?}` or
  `POST /v1/reward`.
- `POST /v1/sessions/{id}/state/snapshot` with optional `agent_context`,
  `tool_state`, `controller_state`, `rng`, `observations`, `complete`;
  `POST .../state/restore` `{key}`.
- `GET /v1/sessions/{id}/trajectory` returns resource events + rewards.
- `POST /v1/sessions/{id}/finalize` closes and returns reward summary.
- All routes accept optional `Authorization: Bearer <token>`.

## 4. Policy/model endpoint choices

1. **Stock OpenAI-compatible vLLM** — works for tool-calling agents with
   `--enable-auto-tool-choice --tool-call-parser qwen3_coder` and enough
   `--max-model-len` for the harness system prompt. No token capture in this
   baseline; useful for Agent Integration Cost and latency.
2. **AReaL OpenAI Proxy** — preferred for RL training because it captures
   token IDs/logprobs, multi-turn reward attribution, processor cache and session
   lifecycle. `roboareal.areal_bridge` probes compatibility, constructs
   `OpenAIProxyWorkflow` (inline/subproc/online), and converts exported
   `InteractionWithTokenLogpReward` records into portable multimodal traces.
   The proxy server module imports `litellm` (missing);
   stock auto-start is single-controller-only. See the
   [upstream reuse audit](upstream-areal-reuse-audit.md) for the exact blocker and
   integration path. Until that dependency is supplied, keep the current
   recorder path for exact-token RUA training and the stock vLLM path for
   black-box agent evaluation.
3. **Anthropic-compatible endpoint** — use the upstream AReaL proxy's
   `/v1/messages` support or an external translator; RoboAReaL's gateway does
   not reimplement the protocol.

## 5. Capability manifest (optional, opt-in only)

Default (missing manifest) = opaque Level 0/1: episode-level parallelism, fresh
episode retries or restart from a decision checkpoint.

```json
{
  "level": 2,
  "contract": "my-agent-state-v1",
  "features": ["agent_context", "tool_state", "controller_state", "rng", "pending_ops"]
}
```

Set `ROBOAREAL_CAPABILITIES` to this JSON or a path to it. Level 2 is only
granted if the environment also advertises snapshot/restore/fork/migration and
the gateway's snapshot bundle contains every layer with no pending operations.
Otherwise negotiation returns Level 1 with explicit reasons, and callers use the
fresh-episode fallback. A simulator snapshot alone is **not** a Level 2 state.

## 6. Reward and failure attribution

See the [external training walkthrough](external-training.md) for session matching,
terminal reward boundaries and validation of the published policy on ManiSkill.

- Reward can come from a tool callback (`finish_task` handler calling
  `gateway.reward`), direct HTTP, or an explicit terminal observation.
- Put outcome, progress, skill and penalty breakdowns in `breakdown`; do not
  encode simulator failures as model reward 0. A failed environment open/step
  should fail the session/trajectory and be eligible for retry; a valid model
  response with task failure has reward 0.
- The gateway records every attempt and tool error. The external agent supplies
  its own task semantics; the scheduler only sees resource descriptors.

## 7. Lifecycle and cleanup

`open_agent_session` → `open_environment(..., parent_agent=...)` → tool calls →
reward(s) → `finalize_session`. On exceptions, `EnvironmentProxy.open` closes
the partially opened adapter and marks the session failed. `SessionManager`
persists state atomically and can mark stale open sessions `recovering`.
