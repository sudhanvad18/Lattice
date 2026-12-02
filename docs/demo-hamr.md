# HAMR investigation walkthrough

A ten-minute walkthrough of Lattice on eight public HAMR documents. Scroll this page in order. If the conversation leaves the script, follow that question and come back to the next unchecked section.

This page is a rehearsal guide. The product overview stays in the [README](../README.md). The scripted offline orchestration example stays in [demo.md](demo.md).

The corpus is public literature and two Seagate pages. It is not a Seagate failure analysis, and Lattice was not built as a Seagate product.

## What to have open

Two terminals, started from the repository root so `.env` loads:

```bash
# Terminal 1 — API on the HAMR index
.venv/bin/lattice --data-dir /Users/sudhanva/Desktop/lattice/data/hamr serve
```

```bash
# Terminal 2 — dashboard. Port 3000 is Grafana if Compose is up.
cd packages/dashboard
npm run dev -- --port 3001 --hostname 127.0.0.1
```

`.env` at the repo root, not committed:

```text
LATTICE_DEFAULT_PROVIDER=anthropic
LATTICE_ANTHROPIC_API_KEY=...
LATTICE_ANTHROPIC_MODEL=claude-haiku-5-5
```

`lattice serve` without `--data-dir` loads `data/`, which is a different index. Ollama is not required for this configuration. Do not start Compose. Do not re-ingest during the demo.

Check before you start:

```bash
curl -sS http://127.0.0.1:8000/health
```

Expect `anthropic`, `claude-haiku-5-5`, about 200 chunks, and 84 entities. The dashboard is [http://127.0.0.1:3001](http://127.0.0.1:3001).

## 0:00 — Problem

Say this, then open the dashboard.

Technical evidence for a question like this is spread across papers, product pages, and earlier investigations. A language model can write a fluent explanation either way. The engineering problem is telling whether that explanation is supported by the evidence you actually have.

That matters when a wrong join changes the next experiment: an academic film thickness treated as a commercial specification, or a force the paper never named treated as a finding.

Lattice is the infrastructure around the model. It keeps one index of a chosen corpus, answers a question from retrieved passages, and, for a harder question, saves a research note, a draft, and a separate review. The model is a setting. This run uses Claude Haiku. The same index was also run with Llama 3.2.

For this demonstration the corpus is eight public HAMR documents: two Seagate pages, and papers on graphene overcoats, head coatings, laser–lubricant interaction, PFPE kinetics, and PFPE degradation. Provenance is in `~/Desktop/hamr_corpus/SOURCES.md`, outside this repository.

## 1:00 — Active path

Draw only what this demo executes.

```mermaid
flowchart LR
    Docs[Eight documents] --> Ingest[Parse and chunk]
    Ingest --> Chroma[Chroma index]
    Ingest --> Graph[NetworkX graph]
    Q[Question] --> Answer[Answer: retrieve, one model call]
    Q --> Team[Team: research, write, review]
    Chroma --> Answer
    Chroma --> Team
    Graph --> Answer
    Graph --> Team
    Answer --> Cited[Cited answer]
    Team --> Trail[Research note, draft, verdict]
```

Say four facts:

- Ingest runs once. PDF and markdown are chunked at about 512 tokens with overlap, embedded with Chroma's default MiniLM (`all-MiniLM-L6-v2`), and stored under `data/hamr`. A later question retrieves passages. It does not re-read the eight files.
- Answer is one retrieval and one generation call. The model sees the retrieved chunk text and must cite those sources.
- Team is research, then a draft, then a review. A rejected draft is revised. After two rejections the latest draft is returned with the unresolved notes attached.
- The graph is on both paths. On this corpus it is 84 entities and 4 relations, and those relations are heading links from the Seagate pages (`HAS_SUBTOPIC`, `REFERENCES`). The force quotes in the saved run came from vector search on the Tom paper. The graph is extra context. It is not what established the forces.

Indexing is separate from each investigation. Answer sends the retrieved passages and makes one call. Team makes additional calls for research, writing, and review, and some of that context is repeated. That is a quality, latency, and cost tradeoff, which is why both paths exist. There is no measured savings number.

Leave the rest of Compose off to the side. `docker-compose.yml` defines ten services: api, mcp, dashboard, redis, chromadb, neo4j, ollama, otel-collector, prometheus, and grafana. This demo runs the API and the dashboard. The live task uses the orchestrator, researcher, writer, and reviewer. `code` and `ingestion` are available on the process and are not dispatched here. `analyst` is an enum value only.

## 2:30 — Live Answer

Open **Ask**, mode **Answer**. Paste one question at a time. Click the citation and read the passage before you comment on the summary.

### Question 1 — what the corpus supports

```text
Why does HAMR use iron-platinum media, and why is a laser required to write it? Answer only from the retrieved sources.
```

Open the Mozaic citation. The page says both of these:

- "Seagate's choice of a chemically-ordered, granular iron-platinum (FePt) alloy is critical. Its high magnetic anisotropy provides the stability needed for recorded bits…" Chunk `26f03cb8-f1d2-4858-8d2d-e023d0b528ec`.
- The write uses a laser "by raising the temperature to over 800º Fahrenheit in less than two nanoseconds." Chunk `465191e8-3efa-460d-9a0e-e640f238bc9a`.

Read the cause in that order. The media's anisotropy is what keeps a small bit stable. The laser heats the spot so the head can change it. The Seagate overview puts the same heating step in chunk `ea8a5820-0789-471c-9e5e-ff09e178a3c1`: a small laser diode heats a tiny spot so the head can flip one bit.

If the summary reverses that — if it says the laser is what makes the bit hard to flip — say so, and read the anisotropy sentence. A citation chip means the passage was retrieved. It does not mean the summary preserved the direction of the effect.

### Question 2 — what the corpus does not support

```text
What lubricant formulation and coating thickness does Seagate use in its commercial HAMR drives? Answer only from the retrieved sources.
```

A grounded answer says the Seagate pages do not state a commercial lubricant formulation or a production overcoat thickness.

The trap is a real sentence in Shekhar et al., chunk `d82180a7-17ef-4705-ab42-b1698691fa10` (the same sentence is also in `3b7c23b7-e462-4386-92ac-06dd52a55612`):

> The PFPE film is deposited at a thickness of 1–2 nm over the diamond-like carbon (DLC) overcoat of disk surfaces using a dip-coating technique.

That is an experimental film in an academic paper. It is not identified as the Mozaic product.

If the answer states the 1–2 nm figure and keeps it inside Shekhar, point at that sentence and say the commercial specification is still absent. If the answer assigns that thickness to Seagate, read both the Seagate silence and the Shekhar sentence. Retrieving the right paper is not the same as preserving what the paper is evidence of. An experimental thickness is not a manufacturing specification.

Do not defend a wrong join because a citation is attached.

## 5:00 — Saved team investigation

Do not submit a new team task. A live run takes minutes and will not reproduce this text.

On the machine that ran it, open **History** and select task `f7cd7052-d121-439f-8fab-f706136acfff`, saved 2026-12-02. History is in memory for the current API process. If the list is empty after a restart, the same state is in `data/checkpoints/f7cd7052-d121-439f-8fab-f706136acfff.json`. That directory is gitignored. The quotes below are the run, so this page is enough if History is empty.

The task was:

```text
What three forces act on PFPE lubricant in a HAMR air bearing, and which force do the authors treat as negligible? Use only the corpus. Name the forces. Do not include code.
```

The stored task text is prefixed `Research:` because that is how the checkpoint recorded it. The question is the same.

Read three lines from the draft:

- "The collisions with the air bearing induce three forces—drag, thermophoresis, and lift." Chunk `9500ea8f-7c72-4413-9ae0-2d32a629b75a` (Tom, Cheng, and Bogy, Tribology Letters, 2024, the abstract).
- "Of these, we find that lift forces are negligible." Same chunk.
- Section 2.2: "the drag and thermophoretic force can be comparable, whereas the lift force is virtually zero. Therefore, we ignore the lift force for the remainder of this study." Chunk `da1927a3-d58e-46cb-8843-ad98b387e3ec`.

The draft also records gaps: the passages do not define the three forces, Table 2 was not retrieved so "negligible" has no magnitudes here, and "can be comparable" has no numbers. A van der Waals mention in chunk `ac7d1b33-91b5-4453-994b-ed3837fa59a3` is left out of the three-force list. The reviewer approved, with the reason that the names match the quoted abstract and the gaps are marked rather than filled in.

That approval is one model's judgment. It is not a deterministic check that the words match the chunk.

### Three rehearsal runs

These are observations from preparation, not a scored benchmark. Three runs cannot support a rate or a comparison to another product.

| Run | What happened | Which layer failed or held |
| --- | --- | --- |
| Haiku, force question. Task `f7cd7052-d121-439f-8fab-f706136acfff` | Quoted drag, thermophoresis, and lift. Cited the Tom chunks. Reviewer approved. | Generation kept the terms. Review agreed with the quotes. |
| Llama 3.2, same question and same index. Task `c2cddb48-38b5-41df-a98b-436ed7130086` | The draft named pressure gradient, centrifugal, and viscous force, and treated viscous force as negligible. The reviewer approved. | Generation renamed the forces. Verification did not catch it. The Tom abstract was in retrieval on this question. |
| Haiku, broader comparison. Task `ad999905-40cb-4b06-9e1c-3d16e82d174f` | The question also asked for the graphene-versus-carbon-overcoat thickness and for what neither paper establishes about Seagate's commercial lubricant or production coating. Retrieval did not surface the Tom paper. The draft said the three forces were not in the retrieved material, then stopped before that section and the Seagate gap. The reviewer rejected twice. One issue was an unsourced "COF ~0.15". After two rejections the incomplete draft was returned with those notes. | Retrieval missed a paper the index contains. Review caught an unsourced number and a missing section. That rejection was the review model reading the draft, not a numerical comparator. |

Say this sentence:

> Retrieval, generation, and verification failed separately. The right chunk can still be renamed. A citation id can still be attached to the wrong sentence. And a review that rejects one unsourced number is another model call, not a guarantee that every number was checked.

If you are asked what you would change from these runs:

- A long question is one embedding. Split or add a second query when the question has more than one paper, so a relevant file is not buried.
- The writer now receives the retrieved passage, not a short title excerpt. The local model still renamed the forces. The remaining gap is a check that the claim's terms occur in the cited chunk.
- `lattice eval` records keyword recall and whether a citation id exists. An existing id is not evidence that the sentence is true. A useful check compares the claim to the passage text.

Do not read the Llama draft or the truncated comparison as findings. The comparison did get part of the graphene paper right before it was cut off: a 2.7 nm carbon-overcoat baseline and a theoretical thickness ratio of about 8–9× for one graphene layer, from Dwivedi et al. Leave those numbers in the paper unless you have the citation open.

## 7:00 — Code

Open these three places. Each one explains something already on screen. Stop when the question is answered.

### Retrieval — what the model is allowed to see

`packages/core/lattice/retrieval/vector_store.py`, `VectorStore.search`. Chroma returns a cosine distance. Similarity is `1 - distance`. `get_chunks` loads a chunk by id without embedding the query again.

`packages/api/lattice_api/chat.py`, `build_chat_answer` and `_prepare_answer`. Answer keeps chunks at or above similarity 0.15, sends the full chunk text, and numbers each source. `_graph_hits` adds matching entity names beside those passages. The system line tells the model to answer from the numbered sources and to say when they do not contain the answer. Earlier chat turns are labeled as conversation, not sources.

`packages/core/lattice/ingestion/chunker.py` sets the chunk size: `max_tokens` 512, `overlap_tokens` 50. That is the unit sitting in the index.

### Orchestration — how the team run was shaped

`packages/core/lattice/agents/orchestrator.py`, `OrchestratorAgent.execute`. The planner returns JSON subtasks. If that plan contains more than one research step, it is replaced by `_research_then_write`: one research step, then one write step. The reviewer is not a planned subtask. `review_node` runs after the draft. On approval the write step completes. On rejection `revision_count` increments. At `max_revisions` (2) the latest draft is delivered and the unresolved issues are appended to the task errors. That is the "completed with unresolved concerns" state on the comparison task.

### Review — why the renamed forces were approved

`packages/core/lattice/agents/reviewer.py`, `ReviewerAgent.execute`. For these literature tasks the verdict is one model call. The prompt requires JSON with a boolean `approved`. `_parse_verdict` rejects a missing or non-boolean `approved` and stores `approved: false`. The model sees the draft and the first 1,000 characters of each research artifact.

`_check_brief` is the deterministic gate: a real filename plus its citation id, a fenced code example, and `ast.parse` on Python blocks. `implementation_brief` in `researcher.py` turns that gate on only when the task says both a proof-of-concept and a briefing. The HAMR tasks say "do not include code," so `_check_brief` did not run. The Llama approval and the comparison rejection are the same JSON judgment pointed at different drafts.

The line to use with the Llama row: the citation can be valid while the sentence no longer says what the passage said, and nothing in this path compares the force names.

## 9:30 — Close

Lattice keeps the index, chooses the passages, attaches the chunk ids, and stores the research note, the draft, and the verdict as separate artifacts. Haiku is the model in this configuration. Swapping in Llama 3.2 used the same index and exposed a generation error the review did not catch. The broader question exposed a retrieval miss the review did catch, as an incomplete draft rather than as a proof that every number is checked.

The useful next checks are the ones those runs showed: cover every part of a multi-part question, carry the passage through to the draft, and compare the claim's words to that passage.

## If live inference fails

Stay on this page.

- Health is not `anthropic` / `claude-haiku-5-5`, or `/chat` errors: say the model call is down. Read Question 1 from the Mozaic sentences above and Question 2 from the Shekhar sentence. Do not switch models in the room.
- Answer returns and the summary is wrong: open the citation and correct it. That is part of the demonstration.
- History does not list `f7cd7052-…`: use the quotes in the saved-run section. Do not launch a team task to recreate it.
- You are asked for the graph: show the four heading relations, then return to the Tom chunk that contains the forces.

## Limits to state if asked

- The corpus does not establish Seagate's commercial lubricant or production overcoat thickness.
- A citation id means the chunk was stored and referenced. It does not mean the sentence is supported.
- Reviewer approval on this path is a model judgment over a truncated research artifact. The deterministic checks apply to implementation briefs.
- The graph did not retrieve the force quotes.
- These three runs are a rehearsal. They are not a benchmark, and `lattice eval` is not an answer-quality score.
- Write-back to a file, GitHub, or the knowledge graph exists as a library. This task path does not call it.
- No token or cost percentage. The architectural point is one index, selected passages, and extra calls on the team path.

## Files to keep in reach

| You are asked about | Open |
| --- | --- |
| What Answer sends the model | `packages/api/lattice_api/chat.py` — `build_chat_answer`, `_prepare_answer` |
| How a chunk is scored | `packages/core/lattice/retrieval/vector_store.py` — `search`, `get_chunks` |
| Why the team is one research pass | `packages/core/lattice/agents/orchestrator.py` — `execute`, `review_node` |
| Why a wrong force name was approved | `packages/core/lattice/agents/reviewer.py` — `execute`, `_check_brief` |
| Where graph context is added on the team path | `packages/core/lattice/agents/researcher.py` — `_graph_structure` |
| The eight documents | `~/Desktop/hamr_corpus/SOURCES.md` |
| The saved force run | History task `f7cd7052-d121-439f-8fab-f706136acfff`, or `data/checkpoints/f7cd7052-d121-439f-8fab-f706136acfff.json` |
| The approved rename | `data/checkpoints/c2cddb48-38b5-41df-a98b-436ed7130086.json` |
| The rejected broad run | `data/checkpoints/ad999905-40cb-4b06-9e1c-3d16e82d174f.json` |
