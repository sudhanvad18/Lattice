# Development and demonstration

## Install from the repository root

Use Python 3.11 or later. `packages/core/` does not contain a separate package manifest; install using the root `pyproject.toml`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,local]'
```

The `local` extra installs the Ollama client. `prometheus-client` is a project dependency, used by the metrics module. The optional MCP server also requires `python -m pip install 'mcp==1.30.0'`. That is the last 1.x release; `lattice_mcp.server` does not import on mcp 2.x.

For an existing environment moved from another checkout, reinstall the editable package or use a source-path override for local checks:

```bash
PYTHONPATH=packages/core:packages/api:packages/mcp python -m pytest
```

## Offline checks

The focused tests below use scripted providers and local fixtures. They do not require a running LLM, API keys, or model downloads:

```bash
python examples/mock_workflow.py
python -m pytest tests/agents/test_agents.py tests/agents/test_tool_loop.py \
  tests/writeback/test_writeback.py tests/api/test_api.py \
  tests/guardrails/test_guardrails.py
```

Use `python -m pytest` for the complete suite. The pytest configuration includes coverage reporting. Tests involving vector storage or parsing can require optional models or cached resources; record the environment alongside the results. `MockProvider` is injected through Python and is not a value accepted by `LATTICE_DEFAULT_PROVIDER`.

## Knowledge base first

Every live feature reads one knowledge base, the directory in `LATTICE_DATA_DIR` (default `data/`). Ingest before asking, running a task, or evaluating:

```bash
ollama serve
ollama pull llama3.2
lattice ingest examples/aerospace
lattice serve
```

`lattice serve` listens on `127.0.0.1:8000` and points that process at `--data-dir`. The dashboard can ingest too: Knowledge Base posts a path that the API process can read (`POST /kb/ingest`, HTTP 202). An empty base refuses tasks, chat, and evaluation with HTTP 409 and the code `kb_empty`.

Folder ingest skips dependency and tool-cache directories, including `node_modules`. Cache keys include the source path and the content, so two identical files stay distinct.

## Model-backed demo

Install and start Ollama, then download the model used by `demo.py`:

```bash
ollama serve
```

In a second terminal:

```bash
ollama pull llama3.2
source .venv/bin/activate
python demo.py "Write a concise summary of the demo knowledge base."
```

The demo seeds a small example knowledge graph and ChromaDB collection, runs the agent workflow, and prints artifacts, guardrail results, and a trace summary. These knowledge-base facts are demonstration fixtures. ChromaDB's embedding function can download its model on first use. This path requires local model resources and is separate from the fully scripted example.

## Run the API

Copy `.env.example` to `.env` if local configuration is needed. Settings use the `LATTICE_` prefix and load `.env` through Pydantic Settings.

```bash
uvicorn lattice_api.app:app --reload --host 127.0.0.1 --port 8000
```

`lattice serve` starts the same application, on `127.0.0.1:8000` by default, and sets `LATTICE_DATA_DIR` from the CLI `--data-dir` before the process starts.

Explore `http://localhost:8000/docs`. With Ollama running and its model available, submit a task:

```bash
curl -X POST http://localhost:8000/tasks \
  -H 'Content-Type: application/json' \
  -d '{"task":"Write a short technical overview of a REST service.","max_iterations":4}'
```

`POST /tasks` returns 409 when the knowledge base is empty and 503 when the configured model cannot be reached. The message names the fix (`ollama serve`, `ollama pull <model>`). Use the returned `task_id` with:

| Route | Purpose |
| --- | --- |
| `GET /tasks/{task_id}` | Status, current agent, and artifact/review counts. Stays `in_progress` while the run executes. `created_at` does not change between polls. |
| `GET /tasks/{task_id}/result` | Artifacts, reviews, errors, and the audit trail. A failed run can still include partial drafts. |
| `GET /tasks/{task_id}/audit` | Recorded audit events. |
| `POST /chat` | JSON body `{message, history?}`. One grounded answer from the knowledge base, with numbered citations. Retrieval-only, with a notice, when the model is down. |
| `POST /chat/stream` | The same request as server-sent events: `status`, `sources`, `delta`, then `done`. A drop before `done` is an interruption. |
| `GET /kb/status` | Chunks, entities, relations, communities, sources, and whether an ingest is running. |
| `POST /kb/ingest` | JSON `{path, reset?}`. Path is resolved on the API host. Returns 202 and a job id. |
| `POST /kb/reset` | Clears the active knowledge base. |
| `WS /ws/activity` | Event stream for every task, plus knowledge-base ingest and evaluation events. Replays recent events, then broadcasts new ones. |
| `WS /ws/{task_id}` | Event stream for one task. `task_complete` and `error` are the terminal events. Intermediate events (`agent_started`, `artifact_produced`, `review_complete`, and others) are progress, not completion. |
| `GET /kg/graph` | Graph nodes and edges. `limit` defaults to 500. |
| `GET /kg/stats` | Chunk, entity, and relation counts, plus the backend name. |
| `GET /kg/entities` | Entities, optionally filtered by `q`, `entity_type`, and `limit`. |
| `GET /kg/entities/{entity_id}` | One entity, its neighbors, and its relations. |
| `GET /kg/communities` | Communities, hub nodes, and surprising connections. |
| `POST /kg/ingest` | JSON body with `text` and optional `source`. Returns the chunk count and knowledge-base stats. Text shorter than 50 tokens stores no chunks. |
| `POST /eval/run` | Starts a benchmark against the active knowledge base. Optional `{limit}` from 1 to 10. Returns 202. |
| `GET /eval/status` | Whether a run is in progress, and completed/total. |
| `GET /eval/results` | Latest saved report, or an empty payload when none is stored. Includes groundedness and a snapshot of the knowledge base. |

`GET /eval/results` reads `<data-dir>/eval/latest.json`. `lattice eval` writes that file. The default tasks are generated from the ingested corpus. `--demo` or `--task` selects the older generic tasks. `--provider mock` runs offline.

Current API authentication is a placeholder. The local service is not a production deployment recipe.

## Configuration

Consult `.env.example` and `packages/core/lattice/config.py` for the full set:

| Variable | Purpose |
| --- | --- |
| `LATTICE_DEFAULT_PROVIDER` | `ollama`, `anthropic`, or `openai`. |
| `LATTICE_OLLAMA_BASE_URL`, `LATTICE_OLLAMA_MODEL` | Local model endpoint and model name. Default model is `llama3.2`. |
| `LATTICE_WRITER_MODEL`, `LATTICE_WRITER_PROVIDER` | Optional model used only by the writer. Provider is `ollama`, `openai`, `anthropic`, or `vllm`. Restart the API after changing either. |
| `LATTICE_VLLM_BASE_URL`, `LATTICE_VLLM_API_KEY` | OpenAI-compatible endpoint when the writer provider is `vllm`. |
| `LATTICE_OPENCLAW_GATEWAY_URL`, `LATTICE_OPENCLAW_GATEWAY_TOKEN` | Optional web search and fetch for research. Off when the URL is unset. |
| `LATTICE_ANTHROPIC_API_KEY`, `LATTICE_OPENAI_API_KEY` | Credentials when selecting a cloud provider. |
| `LATTICE_GRAPH_BACKEND` | `networkx` or `neo4j`. |
| `LATTICE_CHROMA_PERSIST_DIR` | Local ChromaDB storage location. |
| `LATTICE_GITHUB_TOKEN` | Optional GitHub write-back handler access. |
| `LATTICE_ENABLE_TRACING` | Optional tracing configuration. |
| `NEXT_PUBLIC_API_URL` | Dashboard API base URL; defaults to `http://localhost:8000`. |

## Dashboard

Use Node.js 20.9 or later with the current Next.js 16 dashboard:

```bash
cd packages/dashboard
npm ci
npm run dev
```

Open `http://localhost:3000`. If that port is already taken, start with `npx next dev -p 3001` and set `NEXT_PUBLIC_API_URL` only when the API is not on port 8000. `npm run build` builds the dashboard and `npm start` serves that build. Follow the dashboard's `AGENTS.md` before modifying Next.js code.

The sidebar is Knowledge Base, Ask, Activity, Graph, Evaluations, History. Ask has two modes on one thread:

- **Answer** calls `POST /chat/stream`. Citations are numbered chips. A model outage shows the retrieval-only notice. Leaving the page cancels the stream; a reload restores the partial text as interrupted.
- **Agent team** calls `POST /tasks`, then follows `WS /ws/{task_id}` and reconciles with task status. Research briefs and drafts appear while the run is still going. A closed socket is not treated as success.

The conversation, mode, and composer draft are stored in the browser. The dashboard shows an empty or error state when the API is down or the knowledge base is empty. It does not substitute sample results.

## Integration status

The dashboard calls the live API for every view. These boundaries remain:

- Write-back handlers and approval gates exist as library components; the API task manager does not execute them automatically.
- API and MCP images install the project from the root `pyproject.toml`. Both copy `packages/core`, `packages/api`, and `packages/mcp`, because that manifest builds `lattice`, `lattice_api`, and `lattice_mcp` into one wheel. The MCP image pins `mcp==1.30.0`, the last 1.x release the current server starts with. Porting `lattice_mcp.server` to mcp 2.x is open work. The server is a stdio process, and the image still publishes port 8100. Helm charts and the dashboard image are unchanged and are not a deployment recipe.

`examples/mock_workflow.py` is the scripted orchestrator check. The model-backed path is `lattice ingest`, `lattice serve`, and the dashboard. `GET /kg/communities` returns community membership, hub nodes, and surprising connections. Relation provenance is a field on `/kg/graph` edges. The dashboard graph view draws both. Clustering falls back to connected components when `graspologic` is not installed, so a large code ingest can land in one community.

## Record a useful demo

Show one task, its plan, a research artifact, the draft/review cycle, and the final artifact. A recording of `examples/mock_workflow.py` must be labeled **scripted offline demonstration**. For model-backed results, include the revision, provider/model, hardware, input knowledge base, and exact command. Report measured latency or quality only alongside saved evaluation output and the evaluation procedure.
