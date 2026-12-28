# Run an external agent

From the repository root, start a local HTTP gateway and a [scripted agent](minimal_agent.py) in a separate process. This example uses the Python standard library. It needs no model, API key or GPU.

```bash
python -m examples.blackbox_agent.run_qwen_code_mcp --env goal2d --agent minimal --output runs/agent-demo
```

The agent observes a target, moves towards it and calls `finish_task`. The host scores the final position. Expect `"success": true` and `"reward": 1.0` in `runs/agent-demo/result.json`. Use a fresh output directory each time. Add `--move-limit 1` to see a completed attempt with reward zero.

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

For a model-backed run, replace `minimal` with `qwen-code` or `ura` and pass `--policy-url` and `--model-name` for your OpenAI-compatible endpoint. To train the model, follow the [ManiSkill walkthrough](../../docs/guides/quickstart.md#run-a-real-training-job).

## Use ManiSkill

With the [simulator environment](../../docs/guides/standalone.md#runtime-environments) available, replace the 2-D target with the [ManiSkill worker](../../recipes/rua/env_adapter.py). Choose an assigned rendering GPU.

```bash
python -m examples.blackbox_agent.run_qwen_code_mcp --env maniskill --agent minimal \
  --maniskill-python "$MANISKILL_PYTHON" --render-gpu 0 --output runs/agent-sim
```

## Transport contract

| Variable | Meaning |
| --- | --- |
| `ROBOAREAL_GATEWAY_URL` | Gateway root with REST under `/v1`, MCP-style JSON-RPC at `/mcp` |
| `ROBOAREAL_SESSION_ID` | Agent session to attach tool/reward calls to |
| `ROBOAREAL_GATEWAY_TOKEN` | Optional bearer token for the gateway |
| `ROBOAREAL_REWARD_URL` | POST numeric reward with optional `breakdown` / `interaction_id` |
| `OPENAI_BASE_URL` / `ANTHROPIC_BASE_URL` | Model endpoint (stock vLLM or AReaL OpenAI Proxy) |
| `ROBOAREAL_AGENT_CONTEXT` | JSON context file with task, endpoints and negotiated capabilities |
| `ROBOAREAL_CAPABILITIES` | Optional inline JSON/path declaring Level 1/2 features |

See [integration-guide.md](../../docs/guides/integration-guide.md) for the host-side
wiring and [developer-guide.md](../../docs/guides/developer-guide.md) for adapter rules.
