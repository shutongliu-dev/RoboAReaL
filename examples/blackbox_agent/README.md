# Black-box agent examples

To train on calls from these agents, follow the [ManiSkill example](../../docs/guides/quickstart.md#run-a-real-training-job).

These examples treat the agent as an external process. RoboAReaL imports no
agent code and defines no agent base class; it only supplies a model address, a
resource gateway, a session id and a reward callback.

## Minimal agent (stdlib only)

[examples/blackbox_agent/minimal_agent.py](minimal_agent.py) is a 60-line
third-party-style consumer of the ResourceGateway REST API. It needs:

```bash
export ROBOAREAL_GATEWAY_URL=http://127.0.0.1:<port>
export ROBOAREAL_SESSION_ID=<session>
python examples/blackbox_agent/minimal_agent.py
```

The host creates a session, registers its environment/tool adapter, starts
`serve_gateway(gateway, default_session_id=...) `, and launches the process with
`roboareal.blackbox.run_external_agent`. The runner injects
`OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL`, `ROBOAREAL_GATEWAY_URL`,
`ROBOAREAL_SESSION_ID`, `ROBOAREAL_REWARD_URL` and `ROBOAREAL_AGENT_CONTEXT`.
The agent can use OpenAI Chat Completions/Responses (or AReaL's OpenAI proxy
base URL) with its original SDK and can call the gateway through REST or MCP.
The agent's prompt, planning, reasoning, context compression, tool semantics and
reward logic stay yours.

## Black-box external agent runners

- [run_qwen_code_mcp.py](run_qwen_code_mcp.py): launches the third-party
  **Qwen Code 0.29.4 CLI** with its own tool-call loop. The example supplies
  the robot system prompt, task, model URL and HTTP MCP server URL
  (`http://<gateway>/mcp`). Set `QWEN_CLI` to the CLI JavaScript entry and
  `NODE_BIN` to Node, or put `qwen` on PATH.
- [ura_codex_agent.py](ura_codex_agent.py): thin launcher for **Uni-Robot-Agent
  0.2.0**'s own `CodexAgent`, `ProviderGateway`, `Prompt`, `Toolkit` and
  `SerialToolExecutor`. It forwards the gateway's tool descriptors into a URA
  Toolkit. URA keeps its original agent loop. Set `URA_PYTHON` to its Python
  executable and `URA_ROOT` to its source checkout if needed.
- [goal_env.py](goal_env.py): deterministic 2-D goal-reaching environment used
  only to verify the external-agent transport without a GPU. It is not a robot
  simulator and is not part of `roboareal`.

## Run a real GPU ManiSkill resource-gateway check

The host-side adapter lives at
[`recipes/rua/env_adapter.py`](../../recipes/rua/env_adapter.py). It reuses the
existing ManiSkill worker's `reset/render/execute/snapshot/restore` operations.
To test restoration, take a snapshot, step the robot, then restore and compare the tool position with its value at the snapshot. See [state transfer](../../docs/simulation/physical-state.md).

## Transport contract

| Variable | Meaning |
| --- | --- |
| `ROBOAREAL_GATEWAY_URL` | Resource gateway root; REST under `/v1`, MCP-style JSON-RPC at `/mcp` |
| `ROBOAREAL_SESSION_ID` | Agent session to attach tool/reward calls to |
| `ROBOAREAL_GATEWAY_TOKEN` | Optional bearer token for the gateway |
| `ROBOAREAL_REWARD_URL` | POST numeric reward with optional `breakdown` / `interaction_id` |
| `OPENAI_BASE_URL` / `ANTHROPIC_BASE_URL` | Model endpoint (stock vLLM or AReaL OpenAI Proxy) |
| `ROBOAREAL_AGENT_CONTEXT` | JSON context file with task, endpoints and negotiated capabilities |
| `ROBOAREAL_CAPABILITIES` | Optional inline JSON/path declaring Level 1/2 features |

See [integration-guide.md](../../docs/guides/integration-guide.md) for the host-side
wiring and [developer-guide.md](../../docs/guides/developer-guide.md) for adapter rules.
