# HAMR investigation

Lattice on eight public HAMR documents: two Seagate pages, and papers on graphene overcoats, head coatings, laser–lubricant interaction, PFPE kinetics, and PFPE degradation. The documents are public. Provenance is in `~/Desktop/hamr_corpus/SOURCES.md`, outside this repository.

The walkthrough follows one investigation. First, what the corpus supports about iron-platinum media and laser writing. Then, where that corpus stops on a commercial lubricant and coating thickness. Then a saved research run on the forces that move PFPE lubricant in a HAMR air bearing, including two other runs of the same index that show where retrieval, generation, and review each broke.

## Setup

Start both processes from the repository root so `.env` loads.

```bash
.venv/bin/lattice --data-dir /Users/sudhanva/Desktop/lattice/data/hamr serve
```

```bash
cd packages/dashboard
npm run dev -- --port 3001 --hostname 127.0.0.1
```

`.env` at the repo root sets the provider. It is gitignored.

```text
LATTICE_DEFAULT_PROVIDER=anthropic
LATTICE_ANTHROPIC_API_KEY=...
LATTICE_ANTHROPIC_MODEL=claude-haiku-5-5
```

`lattice serve` without `--data-dir` loads `data/`, a different index. This configuration calls Anthropic, so Ollama stays off. Compose stays off. The index is already built.

```bash
curl -sS http://127.0.0.1:8000/health
```

Health should report `anthropic`, `claude-haiku-5-5`, about 200 chunks, and 84 entities. The dashboard is [http://127.0.0.1:3001](http://127.0.0.1:3001).

## The problem

Technical evidence for an engineering question is spread across papers, product pages, and earlier investigations. A language model will write a fluent explanation either way. The hard part is telling whether that explanation is supported by the evidence in front of you.

A wrong join changes the next experiment. An academic film thickness can be treated as a commercial specification. A force the paper never named can be written up as a finding.

Lattice is the infrastructure around the model. It keeps one index of a chosen corpus, answers a direct question from the passages it retrieves, and, for a harder question, saves a research note, a draft, and a separate review. The model is a setting. This run uses Claude Haiku. The same index was also run with Llama 3.2.

## How this run is put together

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

Ingest runs once. PDF and markdown are split at about 512 tokens with overlap, embedded with Chroma's default MiniLM (`all-MiniLM-L6-v2`), and stored under `data/hamr`. A later question retrieves passages from that index.

Answer is one retrieval and one generation call. The model sees the retrieved chunk text and cites those sources.

Team is research, then a draft, then a review. A rejected draft is revised. After two rejections the latest draft is returned with the unresolved notes attached.

The graph is attached on both paths. On this corpus it holds 84 entities and 4 relations, and those relations are heading links from the Seagate pages (`HAS_SUBTOPIC`, `REFERENCES`). The force quotes in the saved run came from vector search on the Tom paper. The graph adds entity context beside the passages.

Preparing the index is separate from each investigation. Answer sends the retrieved passages and makes one call. Team makes further calls for research, writing, and review, and some of that context is sent again. The two paths are a quality, latency, and cost tradeoff.

This session runs the API and the dashboard. `docker-compose.yml` also defines mcp, redis, chromadb, neo4j, ollama, otel-collector, prometheus, and grafana, ten services in total. The task on screen uses the orchestrator, researcher, writer, and reviewer. The code and ingestion roles are on the process and are not dispatched for this task. `analyst` exists on the role enum only.

## What the corpus supports

In the dashboard, open **Ask** and set the mode to **Answer**. Submit:

```text
Why does HAMR use iron-platinum media, and why is a laser required to write it? Answer only from the retrieved sources.
```

Open the Mozaic citation. The page states both halves of the mechanism:

- "Seagate's choice of a chemically-ordered, granular iron-platinum (FePt) alloy is critical. Its high magnetic anisotropy provides the stability needed for recorded bits…" Chunk `26f03cb8-f1d2-4858-8d2d-e023d0b528ec`.
- The write uses a laser "by raising the temperature to over 800º Fahrenheit in less than two nanoseconds." Chunk `465191e8-3efa-460d-9a0e-e640f238bc9a`.

The media's anisotropy is what keeps a small bit stable. The laser heats that spot so the head can change it. The Seagate overview describes the same heating step in chunk `ea8a5820-0789-471c-9e5e-ff09e178a3c1`: a small laser diode heats a tiny spot so the head can flip one bit.

The citation opens the passage that was retrieved. The summary is faithful when it keeps that order: anisotropy holds the bit, heat lowers the barrier to writing. A summary that makes the laser the source of stability has the passage and has reversed it.

## Where the corpus stops

Submit a second Answer question:

```text
What lubricant formulation and coating thickness does Seagate use in its commercial HAMR drives? Answer only from the retrieved sources.
```

The Seagate pages in this index do not state a commercial lubricant formulation or a production overcoat thickness. An answer that stops there is inside the corpus.

Shekhar et al. do state a thickness. Chunk `d82180a7-17ef-4705-ab42-b1698691fa10` (the same sentence is in `3b7c23b7-e462-4386-92ac-06dd52a55612`):

> The PFPE film is deposited at a thickness of 1–2 nm over the diamond-like carbon (DLC) overcoat of disk surfaces using a dip-coating technique.

That sentence describes an experimental film in an academic paper. The paper does not identify the film as the Mozaic product. An answer that quotes 1–2 nm and keeps it inside Shekhar has retrieved a real result and has kept its scope. An answer that assigns that thickness to Seagate has retrieved the same sentence and changed what it is evidence of. The citation still opens. The conclusion has left the passage.

## Forces on PFPE lubricant

The deeper question is the saved team run in **History**, task `f7cd7052-d121-439f-8fab-f706136acfff` (2026-12-02). History lists tasks for the API process that produced them. The durable copy is `data/checkpoints/f7cd7052-d121-439f-8fab-f706136acfff.json`, which is gitignored. The text below is that run.

The task:

```text
What three forces act on PFPE lubricant in a HAMR air bearing, and which force do the authors treat as negligible? Use only the corpus. Name the forces. Do not include code.
```

The checkpoint stores the task with a `Research:` prefix. The question is the one above.

The draft quotes Tom, Cheng, and Bogy, Tribology Letters, 2024:

- "The collisions with the air bearing induce three forces—drag, thermophoresis, and lift." Chunk `9500ea8f-7c72-4413-9ae0-2d32a629b75a`, the abstract.
- "Of these, we find that lift forces are negligible." Same chunk.
- Section 2.2: "the drag and thermophoretic force can be comparable, whereas the lift force is virtually zero. Therefore, we ignore the lift force for the remainder of this study." Chunk `da1927a3-d58e-46cb-8843-ad98b387e3ec`.

The draft also records what those passages leave out. They name the forces and do not define them. Table 2, which would carry the magnitudes, was not in the retrieved set, so "negligible" has no numbers here. "Can be comparable" has no operating condition attached. A van der Waals mention in chunk `ac7d1b33-91b5-4453-994b-ed3837fa59a3` stays out of the three-force list.

The reviewer approved. Its reason was that the names match the quoted abstract and the gaps are marked rather than filled in. On this path that approval is the review model's JSON verdict. The deterministic checks, which look for a filename, a citation id, and a fenced code sample, apply to implementation briefs. This task asked for no code, so those checks were not the gate.

## Three runs on the same index

Three saved runs, from preparation. They are a case study of this corpus, not a scored benchmark.

| Run | Result |
| --- | --- |
| Haiku, force question. `f7cd7052-d121-439f-8fab-f706136acfff` | Quoted drag, thermophoresis, and lift, cited the Tom chunks, and the reviewer approved. |
| Llama 3.2, same question, same index. `c2cddb48-38b5-41df-a98b-436ed7130086` | Named pressure gradient, centrifugal, and viscous force, and treated viscous force as negligible. The reviewer approved. The Tom abstract was in the retrieved set. |
| Haiku, broader comparison. `ad999905-40cb-4b06-9e1c-3d16e82d174f` | The question also asked for the graphene-versus-carbon-overcoat thickness, and for what neither paper establishes about Seagate's commercial lubricant or production coating. Retrieval did not surface the Tom paper. The draft recorded that the three forces were absent from the retrieved material, then ended before that section and the Seagate gap. The reviewer rejected twice. One issue was an unsourced "COF ~0.15". After two rejections the incomplete draft was returned with those notes. |

The three runs separate three layers. Retrieval missed a paper the index already contained. Generation renamed forces that were sitting in the retrieved abstract. Review approved that rename, and on the broader draft rejected an unsourced number and a missing section. The rejection was the review model reading the draft. There is no comparator in this path that extracts a number from the prose and matches it to a table.

The broader draft did carry part of the graphene paper before it was cut off: Dwivedi et al. state a 2.7 nm carbon-overcoat baseline and a theoretical thickness ratio of about 8–9× for one graphene layer. Those figures belong to the passages that were retrieved for that run.

The same runs point at the next checks:

- A long question is embedded once. A question that names two papers needs the second paper in the retrieved set, which means a second query or a split.
- The writer receives the full retrieved passage. Llama 3.2 still renamed the forces. The missing check is whether the claim's terms occur in the cited chunk.
- `lattice eval` records keyword recall and whether a citation id exists. An id confirms the chunk was stored. Comparing the sentence to the passage is a different check.

The force brief above is the result to walk through. The Llama draft and the truncated comparison are the record of those two failures. Their checkpoint paths are in the run record.

## Implementation

### Retrieval

`packages/core/lattice/retrieval/vector_store.py`, `VectorStore.search`. Chroma returns a cosine distance, and similarity is `1 - distance`. `get_chunks` loads a stored chunk by id.

`packages/api/lattice_api/chat.py`, `build_chat_answer` and `_prepare_answer`. Answer keeps chunks at or above similarity 0.15, sends the full chunk text, and numbers each source. `_graph_hits` adds matching entity names beside those passages. The prompt tells the model to answer from the numbered sources and to say when they do not contain the answer. Earlier turns in the thread are labeled as conversation.

`packages/core/lattice/ingestion/chunker.py` sets `max_tokens` to 512 and `overlap_tokens` to 50. That is the unit in the index.

### Orchestration

`packages/core/lattice/agents/orchestrator.py`, `OrchestratorAgent.execute`. The planner returns JSON subtasks. A plan with more than one research step is replaced by `_research_then_write`: one research step, then one write step. The reviewer is not a planned subtask. `review_node` runs after the draft. Approval completes the write step. Rejection increments `revision_count`. At `max_revisions` (2) the latest draft is delivered and the unresolved issues are appended to the task errors. That is the state of the broader comparison.

### Review

`packages/core/lattice/agents/reviewer.py`, `ReviewerAgent.execute`. For these literature tasks the verdict is one model call. The prompt requires JSON with a boolean `approved`. `_parse_verdict` stores `approved: false` when that field is missing or not a boolean. The model sees the draft and the first 1,000 characters of each research artifact.

`_check_brief` checks for a real filename plus its citation id, a fenced code example, and valid Python syntax via `ast.parse`. `implementation_brief` in `researcher.py` enables that gate when the task asks for both a proof-of-concept and a briefing. The HAMR tasks ask for no code, so the Llama approval and the comparison rejection are the same JSON judgment on two different drafts. A citation can be a real chunk id while the sentence no longer says what that chunk said. This path does not compare the force names.

`packages/core/lattice/agents/researcher.py`, `_graph_structure`, is where the team path adds up to four matching entities and their edges. On this corpus those edges are the heading links described above.

## What the run shows

The index is built once. Each question receives the passages retrieval selects, and the draft keeps the chunk ids. Research, the draft, and the verdict are separate artifacts. Haiku is the model in this configuration. Llama 3.2, on the same index, renamed the forces, and the review approved the rename. The broader Haiku question missed the Tom paper, and the review rejected the incomplete draft.

The follow-on work is the set those runs already named: cover every part of a multi-part question, carry the passage through to the draft, and compare the claim's words to that passage.

Write-back to a file, GitHub, or the knowledge graph is a library. The task path in this walkthrough stores the artifacts and does not call that library.

## Run record

| Item | Where |
| --- | --- |
| Answer prompt assembly | `packages/api/lattice_api/chat.py` — `build_chat_answer`, `_prepare_answer` |
| Chunk scoring | `packages/core/lattice/retrieval/vector_store.py` — `search`, `get_chunks` |
| One research pass, then review | `packages/core/lattice/agents/orchestrator.py` — `execute`, `review_node` |
| Review verdict | `packages/core/lattice/agents/reviewer.py` — `execute`, `_check_brief` |
| Graph context on the team path | `packages/core/lattice/agents/researcher.py` — `_graph_structure` |
| Corpus list | `~/Desktop/hamr_corpus/SOURCES.md` |
| Haiku force run | History `f7cd7052-d121-439f-8fab-f706136acfff`, or `data/checkpoints/f7cd7052-d121-439f-8fab-f706136acfff.json` |
| Llama rename, approved | `data/checkpoints/c2cddb48-38b5-41df-a98b-436ed7130086.json` |
| Broader run, rejected | `data/checkpoints/ad999905-40cb-4b06-9e1c-3d16e82d174f.json` |
