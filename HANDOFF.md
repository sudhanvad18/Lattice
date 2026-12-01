# Lattice handoff

Living status note shared by every agent working on this repo (Cursor, Codex, Claude Code,
Grok). Read this first, then `AGENTS.md` for the working rules. Whoever changes the state of the
project updates the relevant section here in the same PR.

Last updated: 2026-11-28 by Cursor (local orchestrator, back from the usage limit).

## What Lattice is

A multi-agent platform that turns a document and code corpus into a knowledge base and runs an
agent team over it. Core pieces, all under `packages/`:

- `core/lattice/ingestion`: parsers (markdown, PDF, code via tree-sitter, images via vision LLM),
  chunker, SHA-256 ingestion cache.
- `core/lattice/graph`: knowledge graph. Rule-based and AST extractors, a builder that merges
  repeat extractions, NetworkX backend (JSON snapshot persistence) and Neo4j backend, selected
  by `create_graph_backend()` from `LATTICE_GRAPH_BACKEND`. Community clustering, hub ("god")
  nodes, and surprising cross-community links.
- `core/lattice/retrieval`: ChromaDB vector store, hybrid retrieval, cross-encoder reranking.
- `core/lattice/agents`: LangGraph orchestrator with planner, researcher, writer, reviewer, and
  code agents. "PoC + briefing" tasks use a fixed research-then-write plan, revise the previous
  draft, and stop after `max_revisions` (default 2) with unresolved concerns attached. Optional
  `LATTICE_WRITER_MODEL` routes only the writer. Optional OpenClaw web tools stay off unless
  `LATTICE_OPENCLAW_GATEWAY_URL` is set.
- `core/lattice/guardrails`: three-tier checks on artifacts (grounding against the KG, etc.).
- `core/lattice/evaluation`: benchmark tasks generated from the active knowledge base;
  `lattice eval` saves `<data-dir>/eval/latest.json`. `--demo` / `--task` keep the old generic tasks.
- `core/lattice/cli.py`: `lattice ingest | stats | search | graph | run | eval | serve | reset`.
- `api/lattice_api`: FastAPI app. `/tasks`, `/kb/*`, `/kg/*`, `/chat`, `/chat/stream`, `/eval/*`,
  `/health`, and the activity and per-task websockets. One process-owned knowledge base.
- `dashboard`: Next.js 16 + Tailwind v4. Views: Knowledge Base, Ask (Answer or Agent team),
  Activity, Graph (3D/2D `react-force-graph`), Evaluations, History. Ask persists in
  `localStorage` and stays mounted across sidebar switches.
- `mcp`: MCP server exposing Lattice tools. Pins `mcp==1.30.0`; 2.x is still open.

Quick start: `python examples/mock_workflow.py` runs the real orchestrator with scripted model
responses (no model, no network). For the product: `ollama serve`, `lattice ingest <path>`,
`lattice serve`, then `npm run dev` in `packages/dashboard` (port 3000, or 3001 if 3000 is taken).
Owner-facing docs: `README.md`, `docs/development.md`, `docs/demo.md`. Tests: `scripts/test.sh -q`.
Last reported on `78ab664`: 479 passed, 1 skipped. The skip needs a live Neo4j via
`LATTICE_TEST_NEO4J_URI` / `USER` / `PASSWORD`. This docs refresh did not re-run the suite.

## State of the repo

- `main` at `78ab664` matches `origin/main`. Working tree was clean before this docs refresh.
- Landed since the KB wave (`b74260e`), newest last:
  - Ingestion cache keys include source path and content. Folder ingest skips dependency and
    tool-cache directories. Answer streams on `POST /chat/stream`; `POST /chat` stays the
    non-streaming twin (`26c1e90`).
  - Agent-team runtime: plans and reviews must be real JSON; a malformed verdict rejects;
    exhausted budgets fail the task; task id and `created_at` stay stable while polling
    (`25fcac3`, `62ab06b`, `664bdc0`, `9859a73`).
  - Ask stays mounted across sidebar switches, persists the thread in `localStorage`, and
    recovers an agent run from its task id instead of treating a closed socket as success
    (`4dd1ac1`, `4e65e08`, `eed2bae`).
  - Research anchors on the README for feature/architecture questions. The writer revises its
    previous draft. After `max_revisions` rejected reviews the latest draft is delivered with
    the unresolved concerns attached. "PoC + briefing" tasks skip free-form planning, force
    named paths into retrieval, rewrite citations to `[S1]`…`[S6]`, and run deterministic
    checks (real file + citation, fenced example, Python syntax) before the model review
    (`6a2732d` through `78ab664`).
- A live rerun of a dry-run CLI task with `qwen2.5-coder:3b` as the writer named real files
  and symbols and passed the deterministic citation check. The model review still rejected on
  code-quality concerns (invented API, placeholders). Named-file retrieval still misses some
  paths in a long prompt. That run is not a quality benchmark.
- Contracts (gitignored): `.ai/contracts-integration.md`, `.ai/contracts-chat-streaming.md`,
  `.ai/contracts-ask-runtime.md`. Do not re-dispatch the KB wave, task-runtime, or ask-state.
- CI, root-manifest Docker installs, `prometheus-client`, and the security bumps are on `main`.
  Do not dispatch them again from older notes.
- Smoke notes from 2026-11-24 live under `.ai/smoke-20261124/` and `.ai/ask-stream-smoke/`.
  The temporary KB used then was `/private/tmp/lattice-smoke-20261124`. Treat those numbers as
  historical.

## Who does what

| Agent | Where it runs | Use it for |
|---|---|---|
| Cursor (local) | Owner's machine | Orchestration: contracts, specs, dispatch, review, trial-merge, integration tests, UI. Codex held this role 2026-11-24 through 2026-11-26 while Cursor was usage-limited. |
| Codex CLI workers | Local git worktrees, sandboxed, no network | Well-specified implementation tasks from `.ai/task-<name>.md`. Default worker. |
| Claude Code workers | Local git worktrees, tool allowlist, no git/network | Same contract as Codex; better for larger refactors, docs, and tasks needing long reasoning. Dispatch with `task:claude`. |
| Cursor cloud agents | Remote, own branch, open a PR | Self-contained tasks that need no local services: CI, docs, lint cleanup, tests. |
| Grok | xAI, reads GitHub and the local checkout | Coordinator and scout: backlog upkeep, PR review, CI triage, drift checks, daily summary, and the technology radar in `docs/agents/radar.md`. |

Rules that keep agents from colliding:

1. One owner per branch. Local workers use `agent/<task>`, cloud agents started by Grok use
   `grok/<task>`. Check the "In flight" table below and open PRs before starting work.
2. Push `main` only with owner authorization; never force-push or rewrite it. Worker output
   lands by PR or by the local orchestrator's reviewed merge.
3. Shared files (`pyproject.toml`, `docker-compose.yml`, `packages/dashboard/package.json`,
   `AGENTS.md`, this file's "Who does what") change only in a PR that says so in its title.
4. Workers follow `AGENTS.md`: stay inside the files their spec owns, run `scripts/test.sh` and
   `scripts/test.sh --lint` before finishing, and write a handoff report.
5. Local dispatch is `scripts/orchestrate/dispatch.sh name1 name2:claude`, status with
   `status.sh`, cleanup with `cleanup.sh --delete-branches`. Workers cannot run git; the
   dispatcher commits their output.

## In flight

| Work | Owner | Branch / PR | Notes |
|---|---|---|---|
| (none) | | | |

## Open work, highest value first

Done and not to be re-dispatched: KB integration, ingestion-cache fix, Answer streaming,
agent-team runtime (malformed JSON fails closed, stable task identity), Ask persistence and
task recovery, implementation-brief grounding through `78ab664`, and this docs refresh.

1. **Writer model, before any reviewer change.** Set `LATTICE_WRITER_MODEL` (for example
   `qwen2.5-coder:7b`) and leave the researcher and reviewer on the default local model.
   The 3B writer's remaining rejections are model-quality ("invented API", placeholders),
   which a larger writer may clear without loosening the gate. Restart the API after the change.
2. **Reviewer prompt, only if the larger writer is still right and still rejected.** The
   deterministic brief checks do not scan symbols. They require a real retrieved filename plus
   its citation, a fenced example, and valid Python syntax. The "invented API" rejection comes
   from the model prompt in `reviewer.py`, and only when the task matches `implementation_brief`
   (both a PoC and a briefing). A later change should allow new declarations the task asked for
   and still reject calls, imports, and types that the retrieved excerpts do not contain, plus
   unresolved placeholders. Do not start with an AST symbol diff.
3. **Re-measure on one corpus before more pipeline changes.** Default ingest skips `.worktrees`,
   so a repo-root ingest no longer stores stale worker checkouts beside the current files.
   Reset the knowledge base and ingest the live tree before judging Answer or Agent team.
   Named-file retrieval can still miss a path that is not an entity name. Exact symbols walk
   the knowledge graph: a matching entity contributes its edges and its source chunks are
   loaded with `VectorStore.get_chunks`. Broad substrings that hit more than eight entities
   are skipped.
4. **Graph clustering and entity resolution.** `graspologic` is absent locally, so clustering
   falls back to connected components. Large code ingests can produce one dominant community.
   Exact type/case-folded-name merging leaves identifier variants such as AMS-4928/AMS 4928
   separate. Scope and measure each improvement before adding optional dependencies.
5. **Request-body limits for ingestion.** Follow up on `/kg/ingest` body limits from
   `docs/radar/2026-11-23.md`; recheck the installed FastAPI API before choosing an implementation.
6. **Scoped lint cleanup.** Existing Python debt remains. Dashboard ESLint passed at the last
   dashboard change. CI lint is advisory. Audit actual violations before assigning disjoint file sets.
7. **Live Neo4j validation.** Offline fake-driver tests exist; live integration remains skipped
   without configured Neo4j. Search currently matches names only.
8. **Reproducible quality benchmark.** Save corpus, revision, model, hardware, and procedure with
   the measured results, and include a vector-only baseline. A smoke run is not a quality benchmark.
9. **Other scoped follow-ups.** Wire the configured embedding model into the vector store before
   embedding A/B trials. API authentication is still a placeholder. Write-back handlers and
   approval gates are library components, not an automatic API workflow. MCP 2.x migration remains
   open. Confirm scope before new features.

`.ai/task-task-lifecycle.md` and `.ai/task-ask-lifecycle.md` were superseded by the runtime and
Ask-state work. Do not dispatch them.

The dispatcher commits worker output and does not pass `--no-verify`. Never restore that flag
without owner authorization. Trial-merge into a scratch worktree and run `scripts/test.sh -q`
before landing on `main`.

## Decisions worth knowing

- Graph entities are identified by (entity_type, name) at build time; relation identity is
  (source, target, relation_type). Extractor UUIDs are not stable across runs.
- One active KB per API process drives every feature. An empty KB refuses tasks/chat/evaluation
  with 409 `kb_empty`. Dashboard failures show real empty/error states; never substitute demo data.
- Local Ollama is the default. Missing or unreachable providers return an actionable message.
  Answer can fall back to explicitly labelled retrieval-only output. Agent team and evaluation
  require a reachable provider. `LATTICE_WRITER_MODEL` changes only the writer.
- "PoC + briefing" is detected by `implementation_brief()` (the task must mention both a PoC and
  a briefing). Those tasks get the deterministic file/citation/example checks and the invented-API
  review instruction. Other tasks use the general reviewer prompt.
- Ask Answer is `POST /chat/stream`. A closed websocket is not task completion; the dashboard
  reconciles with `GET /tasks/{id}`. Empty knowledge base is HTTP 409 `kb_empty`. The dashboard
  never substitutes demo data.
- The graph renderer is client-only (`next/dynamic`, `ssr: false`); shared constants live in
  `kg-style.ts` so server-rendered modules never import three.js.
