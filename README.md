<p align="center"><a href="README.zh-CN.md">简体中文</a> · <strong>English</strong></p>

<h1 align="center">
  <img src="assets/swarmops-wordmark.png" width="480" alt="SwarmOps — A bee adds a honeycomb cell to the S">
</h1>

[![ci](https://github.com/ltan0136/swarmops/actions/workflows/ci.yml/badge.svg)](https://github.com/ltan0136/swarmops/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**An agent-native swarm on cloud-native infrastructure.** Agents decide *what to do*;
the platform keeps them *running*.

- **Agent-native layer:** a [LangGraph](https://github.com/langchain-ai/langgraph) swarm of three
  agents (planner, executor, reviewer) that hand control to each other along explicit edges.
- **Cloud-native layer:** an async FastAPI service, a Postgres checkpointer so every conversation
  survives restarts, containers with health checks, and CI that boots the whole stack.
- **Runs without an API key:** a deterministic offline model drives the full runtime by default.
  Switch to Ollama, DeepSeek, Qwen or OpenAI with two environment variables.

## Architecture

```mermaid
flowchart LR
    client([Client]) -->|HTTP / SSE| api[FastAPI async API]
    api --> swarm
    subgraph swarm[LangGraph swarm]
        planner[planner] -->|handoff| executor[executor]
        executor -->|handoff| reviewer[reviewer]
        reviewer -.->|rework| executor
        reviewer -.->|new request| planner
    end
    executor --> tools[[calculator, get_current_time]]
    swarm <-->|checkpoint per step| pg[(Postgres)]
    swarm -->|OpenAI-compatible API| llm[(LLM: fake / Ollama / DeepSeek / Qwen)]
```

## Quickstart (Docker, no API key)

```bash
cp .env.example .env
docker compose up -d --build --wait
```

Ask the swarm something:

```bash
curl -s -X POST http://localhost:8000/threads/demo/runs \
  -H 'Content-Type: application/json' \
  -d '{"message": "What is (12 + 3) * 4?"}'
```

```json
{
  "thread_id": "demo",
  "answer": "Final answer: 60\n(Checked the executor's calculator result.)",
  "active_agent": "reviewer",
  "steps": [
    {"type": "ai", "name": "planner", "content": "Plan: ...", "tool_calls": ["transfer_to_executor"]},
    {"type": "ai", "name": "executor", "content": "", "tool_calls": ["calculator"]},
    {"type": "tool", "name": "calculator", "content": "60", "tool_calls": []},
    "..."
  ]
}
```

Stream each agent step as Server-Sent Events:

```bash
curl -N -X POST http://localhost:8000/threads/demo/runs/stream \
  -H 'Content-Type: application/json' \
  -d '{"message": "And 2 ** 10?"}'
```

Restart the API and the conversation is still there:

```bash
docker compose restart api && docker compose up -d --wait
curl -s http://localhost:8000/threads/demo
```

Interactive API docs: <http://localhost:8000/docs>. Use `make down` to stop the stack and keep database threads for the next start. Use `make reset` only when you intend to delete the local Compose volumes, including database and downloaded Ollama data.

## Use a real model

Set these in `.env`, then `docker compose up -d --build --wait` again. Any endpoint that speaks
the OpenAI chat-completions API with tool calling works.

| Provider | `LLM_BASE_URL` | Example `LLM_MODEL` |
|---|---|---|
| Ollama on your machine | `http://host.docker.internal:11434/v1` | `qwen2.5:7b` |
| Ollama in compose (`--profile local-llm`) | `http://ollama:11434/v1` | `qwen2.5:7b` |
| DeepSeek | `https://api.deepseek.com/v1` | `deepseek-chat` |
| Qwen (DashScope, international) | `https://dashscope-intl.aliyuncs.com/compatible-mode/v1` | `qwen-plus` |

```dotenv
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
LLM_API_KEY=sk-...
```

Model names change over time; check your provider's docs. Pick a model that supports tool
calling, since handoffs between agents are tool calls.

## Local development (no Docker)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

swarmops "What is (12 + 3) * 4?"        # one run from the command line
uvicorn swarmops.api.app:app --reload   # or start the API on :8000
pytest -q                                # tests use the offline model and in-memory state
```

Without `DATABASE_URL` the app keeps state in memory. To run the Postgres integration test,
point `SWARMOPS_TEST_DATABASE_URL` at any Postgres (for example the one from `docker compose up postgres`).

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/healthz` | Liveness, version, LLM provider and checkpointer in use |
| `POST` | `/threads` | Create a new thread id |
| `POST` | `/threads/{thread_id}/runs` | Run the swarm on one message; returns the answer and every step |
| `POST` | `/threads/{thread_id}/runs/stream` | Same, streamed as SSE: `message`*, then `done` or `error` |
| `GET` | `/threads/{thread_id}` | Full message history and the active agent |
| `DELETE` | `/threads/{thread_id}` | Delete every checkpoint of the thread; the id can be reused |

A second run (or a delete) on a thread that is still busy returns `409 Conflict`. A run that exceeds
`RECURSION_LIMIT` steps returns `422`; an upstream LLM failure returns `502`.

## How a run works

1. The swarm routes the message to the thread's `active_agent` (the planner for a new thread).
2. The **planner** writes a short plan and hands off to the **executor**.
3. The **executor** calls tools, then hands off to the **reviewer**.
4. The **reviewer** answers the user, or sends the work back to the executor.
5. Every step is checkpointed to Postgres under the thread id. The reviewer is now active, so the
   next message goes to it first, and it hands new requests back to the planner.

## Evals: is it the prompt or the environment?

When quality drops after a prompt change, `python -m swarmops.evals replay` runs a 2x2 grid:
{old, new} prompts x {old, new} recorded traffic. Tool outputs are replayed from the recording,
so each comparison changes exactly one thing.

```bash
make eval-replay      # fixtures in evals/data, report in evals/reports/replay_2x2.md

# record your own traffic (live tools), then add an "expected" to each episode
python -m swarmops.evals record evals/inputs/sample.jsonl --out evals/data/my_week.jsonl
```

With the default offline model the prompt axis is flat by construction (it ignores prompts), so
the run doubles as an A/A check; point `LLM_PROVIDER` at a real model to measure prompt effects.
Design and failure modes: [ADR 0004](docs/adr/0004-replay-2x2-eval.md).

## Does a playbook survive team turnover? / 团队换人后，经验还能传下来吗？

```sh
python -m swarmops.evals.succession evals/data/old_traffic.jsonl evals/data/new_traffic.jsonl --challenger evals/prompts/v2_cautious.json
```

Supply two or more chronological batches with distinct episode IDs. Every episode runs in fresh swarms under both playbooks. A successor inherits only the previous choice. A challenger needs at least two paired gains by default and no losses or inconclusive comparisons. A regression or inconclusive evidence retires it for the next batch. No live tool fallback. Repeated normalized inputs are excluded. The output names gains, losses and inconclusive episodes separately and leaves out prompts, inputs, model answers and tool returns.

Use the default offline provider first. The scripted model ignores prompt changes, so expect a control run with no demonstrated transfer. A configured external model will receive the requests and replayed tool outputs. The Python API accepts a different model factory per generation. Fresh objects alone do not imply a different model. When inherited and cold methods match they share one observation. This evaluates a choice between two supplied methods, without learning weights or changing production routing.

按时间顺序输入多批回放记录。每一代只继承上一代选出的工作方法，当前批次的表现只能影响下一代。报告将收益、退步和无法判定的任务分开列出。默认离线模型不响应提示变化，适合作为零收益对照。若配置外部模型，请先确认回放数据可以发送给该服务。

## Project layout

```
swarmops/
├── src/swarmops/
│   ├── api/            # FastAPI app factory, routes, request/response schemas
│   ├── swarm/          # agent graph, prompts and tools
│   ├── llm/            # model factory + offline scripted model
│   ├── evals/          # record / replay 2x2 eval (`python -m swarmops.evals`)
│   ├── checkpoint.py   # Postgres or in-memory checkpointer
│   ├── config.py       # settings from env / .env
│   └── cli.py          # `swarmops "..."` one-shot runner
├── tests/              # unit, API, SSE and Postgres integration tests
├── evals/              # recorded traffic, prompt variants, reports (git-ignored)
├── docs/adr/           # architecture decision records
├── Dockerfile          # multi-stage, non-root, health check
├── docker-compose.yml  # API + Postgres (+ optional Ollama)
└── .github/workflows/  # lint, tests on 3.11-3.13, compose smoke test
```

## Security notes

- `.env` is git-ignored and only `.env.example` (no real keys) is committed. Keep API keys in
  your local `.env`; CI needs no secrets because it uses the offline model.
- Set `SWARMOPS_API_KEY` to require `Authorization: Bearer <key>` on every route except
  `/healthz` (the container health check stays open). It is empty by default, and docker compose
  binds the API and Postgres to `127.0.0.1`; do not expose the API on a network without a key
  and TLS in front of it.

  ```bash
  curl -s -X POST http://localhost:8000/threads/demo/runs \
    -H "Authorization: Bearer $SWARMOPS_API_KEY" -H 'Content-Type: application/json' \
    -d '{"message": "What is 2 ** 8?"}'
  ```
- The Postgres credentials in `.env.example`, compose and CI are local placeholders. Change them
  for any shared environment.
- The calculator parses expressions with `ast` instead of `eval`, so model-generated input cannot
  execute code. It also caps every integer result at 4096 bits (checked before a power is
  computed), so a short input such as `(((9**99)**99)**99)**99` is rejected instead of pinning
  the CPU and freezing the API.

## Design decisions

- [ADR 0001: a swarm with restricted handoff edges](docs/adr/0001-swarm-with-restricted-handoffs.md)
- [ADR 0002: Postgres as the checkpointer](docs/adr/0002-postgres-checkpointer.md)
- [ADR 0003: a scripted offline model for demos, tests and CI](docs/adr/0003-scripted-offline-model.md)
- [ADR 0004: a replay-based 2x2 eval](docs/adr/0004-replay-2x2-eval.md)

## Roadmap

- [x] **v0.1** Three-agent swarm, async API with SSE, Postgres checkpointer, Docker, CI
- [ ] **v0.2** Tools as separate MCP server containers; human-in-the-loop approval for risky tools
- [ ] **v0.3** Kubernetes (kind + Helm), Redis task queue, KEDA autoscaling, OpenTelemetry + Langfuse
- [ ] **v0.4** Eval suite in CI; experiment runner comparing swarm sizes, topologies and handoff rules,
      including leave-one-agent-out ablations

## License

[MIT](LICENSE)
