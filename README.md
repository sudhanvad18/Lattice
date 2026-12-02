# Lattice

**Research, write, review, and revise—with the workflow made explicit.**

Lattice is a Python multi-agent platform built around a LangGraph state machine. It decomposes tasks, passes research artifacts to a writer, and routes drafts through a reviewer. Knowledge-graph and vector-retrieval components provide context; a FastAPI service exposes task status, artifacts, and audit events.

[Run the offline example](#try-the-workflow) · [Development guide](docs/development.md) · [Architecture](#how-it-works)

[![Captioned replay of Lattice's actual offline orchestration run, using scripted model responses.](docs/assets/lattice-offline-preview.gif)](docs/assets/lattice-offline-demo.webm)

**[Watch the 34-second walkthrough](docs/assets/lattice-offline-demo.webm)** · [Static summary](docs/assets/offline-workflow.svg) · [Demo notes](docs/demo.md) · [HAMR walkthrough](docs/demo-hamr.md)

*A replay of the real orchestrator running with `MockProvider`. The model responses are scripted fixtures; the planning, artifact history, and review loop execute in Lattice.*

*Scripted offline demonstration · actual orchestrator output. [Full recorded fixture output](docs/assets/mock-workflow.txt).*

## Try the workflow

Use Python 3.11 or later:

```bash
git clone https://github.com/sudhanvad18/Lattice.git
cd Lattice
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,local]'
python examples/mock_workflow.py
```

This example runs the real orchestrator with **scripted model responses**. It exercises research, artifact creation, rejection, and revision without a running model, API key, or external write:

```text
LATTICE / OFFLINE WORKFLOW
Provider: MockProvider (scripted responses)
Network/model requests: none
Flow: plan -> research -> write -> reject -> revise -> approve
Status: completed
Artifacts: 3 (1 research, 2 document versions)
Reviews: rejected -> approved
Provider calls: 6
```

The fixture demonstrates control flow, not model quality. For a model-backed run, see [the local Ollama demo](docs/development.md#model-backed-demo).

## Command line

The same install provides the `lattice` command. These use local files and do not call a language model:

```bash
lattice ingest examples/aerospace
lattice serve
lattice eval --provider mock
```

`lattice ingest` stores `examples/aerospace` in the CLI data directory (`LATTICE_DATA_DIR`, default `data/`): document chunks, a NetworkX graph snapshot, and a ChromaDB collection. ChromaDB's default embedding function can download its model the first time chunks are added. `lattice serve` starts the API at `http://127.0.0.1:8000` and points that process at the same data directory.

`lattice eval` benchmarks the ingested knowledge base and writes `<data-dir>/eval/latest.json`. It refuses to run when that base is empty. With no `--provider`, it uses `LATTICE_DEFAULT_PROVIDER` (Ollama unless configured otherwise) and needs that model reachable. `--provider mock` substitutes scripted responses. The default tasks are generated from the stored corpus (`--limit`, default 5). `--demo` or `--task` selects the older generic tasks instead. The saved JSON records the run, including a groundedness score.

`lattice stats`, `lattice search`, and `lattice graph` (`--communities` or `--entity NAME`) read the stored base. `lattice run` needs a configured provider. `lattice reset --yes` deletes stored chunks, the graph, and the ingestion cache. The sample corpus notes are in [`examples/aerospace/README.md`](examples/aerospace/README.md).

## How it works

```mermaid
flowchart LR
    T[Task] --> P[Plan subtasks]
    P --> R[Research]
    K[Knowledge base] --> R
    R --> W[Write artifact]
    W --> V[Review]
    V -- revise the same draft --> W
    V -- approve or revision budget spent --> O[Result + review history]
```

Research, writing, chat, and evaluation all read the same ingested knowledge base. An empty base produces no task, no answer, and no benchmark. The writer revises its previous draft. After the revision budget, the latest draft is returned with the unresolved review notes attached. Agents share a provider interface, so the same workflow can use Ollama, Anthropic, OpenAI, or a mock provider in tests. `LATTICE_WRITER_MODEL` can point only the writer at a different model.

## What's implemented

| Component | Behavior |
| --- | --- |
| Agent runtime | Planning, research/writing dispatch, artifact review, revision loops, and a tool-use interface. |
| Knowledge layer | NetworkX/Neo4j graph backends, ChromaDB storage, document ingestion, retrieval, and reranking components. |
| Command line | `ingest`, `stats`, `search`, `graph`, `run`, `eval`, `serve`, and `reset` against a local data directory. |
| Task API | Submit and list tasks; retrieve status, results, and audit events. `WS /ws/{task_id}` streams one task. `WS /ws/activity` streams every task. A task needs a non-empty knowledge base and a reachable model; otherwise the API returns 409 or 503 with an actionable message. Status stays `in_progress` while the run executes, and a failed run can still include partial artifacts. |
| Chat API | `POST /chat` returns one grounded answer with numbered citations. `POST /chat/stream` sends the same answer as server-sent events (status, sources, text deltas, then the final answer). If the model is down, the response is labelled retrieval-only. If the knowledge base does not cover the question, the model is not called. |
| Knowledge base API | `GET /kb/status`, `POST /kb/ingest` (a path on the API host, returns 202), and `POST /kb/reset`. Ingest progress is published on `WS /ws/activity`. |
| Knowledge graph API | `GET /kg/graph`, `/kg/stats`, `/kg/entities`, `/kg/entities/{entity_id}`, and `/kg/communities`. `POST /kg/ingest` accepts text and returns how many chunks were stored, plus knowledge-base stats. Text under the chunker's minimum (50 tokens) stores no chunks. |
| Evaluation API | `POST /eval/run` starts a benchmark against the active knowledge base (202). `GET /eval/status` reports progress. `GET /eval/results` returns the latest saved report, or an empty payload when none is stored. |
| Dashboard | Knowledge Base, Ask, Activity, Graph, Evaluations, and History. Ask is one thread with two modes: Answer (the streamed chat) and Agent team (a reviewed document). The thread survives sidebar switches and browser reloads. The graph draws `/kg/graph` with `react-force-graph` in 3D or 2D: community colours, larger hubs, focus on selection, and an insights panel from `/kg/communities`. An unreachable API or an empty knowledge base is shown as that state. The dashboard does not substitute sample data. |
| Write-back library | File, GitHub, and knowledge-graph handlers with validation, approval gates, history, and rollback interfaces. |
| Observability and evaluation | Local trace records, optional exporters, Prometheus metric definitions, evaluation utilities, and mock-based regression tests. |

The dashboard is the local interface for the knowledge base, Ask, the graph, and evaluations. The API task path does not automatically invoke the write-back engine or enforce its approval gates; those remain library components. API authentication is still a placeholder. The MCP server, Helm charts, and container images are not a production deployment. [Development notes](docs/development.md) cover setup, ports, and the remaining boundaries.

## Repository map

```text
packages/core/lattice/  Agents, knowledge/retrieval, write-back, observability
packages/api/          FastAPI task, knowledge-graph, and evaluation routes
packages/mcp/          MCP server source
packages/dashboard/    Next.js / React / TypeScript interface
examples/              Offline orchestration example and the aerospace sample corpus
tests/                 Component and mock-provider workflow tests
deploy/                Helm and Terraform configuration
docker/                Container and observability configuration
```

## Develop

The package manifest is the root `pyproject.toml`. Run tests from the repository root:

```bash
python -m pytest
```

For the supported local service commands, configuration variables, focused offline checks, and demo recording path, see [docs/development.md](docs/development.md). Test output and recorded benchmark artifacts should accompany any published quality or performance claims.
