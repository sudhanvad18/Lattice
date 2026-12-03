# HAMR investigation

A walkthrough of Lattice on eight public HAMR documents: two Seagate pages, and papers on graphene overcoats, head coatings, laser–lubricant interaction, PFPE kinetics, and PFPE degradation. Provenance is in `~/Desktop/hamr_corpus/SOURCES.md`, outside this repository.

Lattice here is a persistent, evidence-grounded technical knowledge and investigation platform. The model in this configuration is Claude Haiku. The same index was also run with Llama 3.2.

| | |
| --- | --- |
| 0:00–1:00 | The problem |
| 1:00–2:00 | Active path and design choices |
| 2:00–4:30 | Two Answer questions, with the citations open |
| 4:30–6:00 | Saved force investigation |
| 6:00–7:30 | Three runs, four failure points |
| 7:30–9:30 | Implementation |
| 9:30–10:00 | What this is for, and what it does not yet do |

## Setup

From the repository root, so `.env` loads:

```bash
.venv/bin/lattice --data-dir /Users/sudhanva/Desktop/lattice/data/hamr serve
```

```bash
cd packages/dashboard
npm run dev -- --port 3001 --hostname 127.0.0.1
```

`.env` selects the provider. The key stays in that file. This page and the dashboard do not display it.

```text
LATTICE_DEFAULT_PROVIDER=anthropic
LATTICE_ANTHROPIC_API_KEY=...
LATTICE_ANTHROPIC_MODEL=claude-haiku-5-5
```

`lattice serve` without `--data-dir` loads `data/`, a different index. This configuration calls Anthropic. The index is already built.

```bash
curl -sS http://127.0.0.1:8000/health
```

A fresh start against `data/hamr` reports `anthropic`, `claude-haiku-5-5`, `reachable`, 200 chunks, and 84 entities on the NetworkX backend. The dashboard is [http://127.0.0.1:3001](http://127.0.0.1:3001).

`GET /tasks` is empty after that start. History lists tasks created by the running API process. The force run, the Llama run, and the broader comparison survive as checkpoint files under `data/checkpoints/`, which is gitignored. The quotations in this page are the same record.

Have these open before the code section: `packages/api/lattice_api/chat.py`, `packages/core/lattice/retrieval/vector_store.py`, `packages/core/lattice/agents/orchestrator.py`, `packages/core/lattice/agents/reviewer.py`, `packages/core/lattice/ingestion/chunker.py`, `packages/core/lattice/agents/researcher.py`.

## The problem

One of the challenges with applying generative AI to engineering research is that relevant technical knowledge is often fragmented across research papers, internal reports, documentation, and previous investigations.

Although a language model can generate a convincing technical explanation, it can be difficult to establish whether its conclusions are actually supported by the organization's available evidence. A chat answer also leaves no intermediate record. The retrieved passage, the research note, the draft, and the review are not separate artifacts, so a wrong conclusion has no stage to inspect.

That matters particularly in reliability engineering. If an AI system introduces an unsupported failure mechanism, or incorrectly attributes an experimental finding to a commercial product, that can influence the direction of subsequent investigations. An academic film thickness treated as a manufacturing specification is the same kind of error. Both can decide which experiment runs next.

I built Lattice to explore how AI-assisted technical investigations can be more persistent, traceable, and controllable. It maintains a reusable knowledge base over a selected corpus, supports direct evidence-grounded questions, and provides a multi-stage research workflow for more complex investigations. The model stays a replaceable component of that workflow.

For this demonstration, Lattice is applied to eight public HAMR documents, including research on protective coatings, lubricant behavior, and head-media interface reliability.

## How this run is put together

```mermaid
flowchart LR
    Docs[Eight documents] --> Ingest[Parse and chunk]
    Ingest --> Chroma[Chroma index]
    Q[Question] --> Answer[Answer]
    Q --> Team[Team]
    Chroma --> Answer
    Chroma --> Team
    Answer --> Cited[Cited answer]
    Team --> Trail[Research note, draft, verdict]
```

Vector retrieval is how evidence is selected. Documents are chunked, embedded once, and stored under `data/hamr`. A question embeds against that index and the model sees the retrieved chunk text.

NetworkX sits beside that index as entity and relationship context. This corpus has 84 entities and 4 relations. The relations are heading links from the Seagate pages (`HAS_SUBTOPIC`, `REFERENCES`). On the force runs the graph contributed those heading links. It did not supply the force names. Those came from the Tom chunks.

Answer is one retrieval and one generation call. Team is a research note, a draft, and a review, with the draft revised when the review rejects it. After two rejections the latest draft is returned with the unresolved notes attached.

The knowledge base is independent of the generator. Chunks, embeddings, and artifacts stay put when the provider changes. This walkthrough uses Haiku. Llama 3.2 was pointed at the same index.

### Design choices

Some of these were chosen up front. A few are now visible in the runs. None of them is a measured optimum on this corpus.

**Retrieval rather than fine-tuning.** The corpus is a selected set of documents, and a conclusion has to point at a passage. Putting the papers into model weights would drop that link, and replacing a document would mean training again. Swapping Haiku for Llama did not require a new index. There has been no fine-tuned baseline on these eight documents.

**MiniLM.** `VectorStore` uses Chroma's built-in embedding function, which is `all-MiniLM-L6-v2`. It runs locally with the embedded database. The file notes that a production deployment can substitute another embedding model. No embedding was compared on this corpus.

**512-token chunks, 50-token overlap.** Defaults on `ChunkConfig`. Size is in tokens, splits prefer sentence boundaries, and overlap keeps a sentence of the previous chunk. The values have not been tuned against retrieval quality here.

**Similarity floor of 0.15.** Answer drops chunks below that score before building the prompt. It is a constant in `chat.py`. There has been no sweep to show it is the right cutoff for these papers.

**Two execution paths.** Answer is the lookup: one retrieval, one call, citations on the answer. Team keeps a research note, a draft, and a verdict, and can revise the draft. The force question is simple enough for Answer, because the terms sit in one abstract. It is in the team section because the correct wording is known, so generation and review can be examined against it. Team is aimed at a longer investigation that has to synthesize, revise, and leave a deliverable. These runs do not show that Team is more accurate than Answer.

**LangGraph.** The run loops. Plan, then prepare, then dispatch. A draft goes to review, and review returns to prepare. A rejection comes back to the writer. At the revision limit the loop stops and the notes stay on the task. That cycle is the graph.

**Research, writing, and review as separate steps.** The note, the draft, and the verdict are different artifacts. The three runs below fail in different places: a paper missing from retrieval, a rename during generation, and an approval of that rename. The split is what makes those stages visible. It is not, by itself, a quality improvement.

**Two revisions.** `review_node` stops after two rejections so a draft cannot cycle until the iteration cap. The broader comparison used both and was still incomplete. Two is a budget chosen to break that loop, not a number this corpus has justified.

**A 1,000-character review window.** The reviewer receives the draft in full and the first 1,000 characters of each research note. Passage excerpts stored on the note are added to that prompt only for an implementation brief. The Llama force run shows what that meant in practice, in the comparison section. The ceiling itself has not been measured against answer quality.

**A configurable provider.** Researcher, writer, reviewer, and Answer share one provider interface: Ollama, Anthropic, OpenAI, or a mock in tests. Pointing Llama 3.2 and Haiku at one index is the part that has actually been done. No cost figure is attached to that.

## What the index supports

Open **Ask**, mode **Answer**, and submit:

```text
Why does HAMR use iron-platinum media, and why is a laser required to write it? Answer only from the retrieved sources.
```

The citation should open a Mozaic passage. The page states both halves:

- "Seagate's choice of a chemically-ordered, granular iron-platinum (FePt) alloy is critical. Its high magnetic anisotropy provides the stability needed for recorded bits…" Chunk `26f03cb8-f1d2-4858-8d2d-e023d0b528ec`.
- The write uses a laser "by raising the temperature to over 800º Fahrenheit in less than two nanoseconds." Chunk `465191e8-3efa-460d-9a0e-e640f238bc9a`.

Retrieval has done its job when those chunks are the ones attached. The summary is faithful when anisotropy is what holds the bit and the laser is what heats the spot so the head can change it. The Seagate overview describes that heating step in chunk `ea8a5820-0789-471c-9e5e-ff09e178a3c1`. A summary that makes the laser the source of stability still has a real citation. The passage and the conclusion disagree. Lattice requires the model to use the retrieved sources. It does not check that the conclusion preserved their meaning.

## Where the index stops

Submit:

```text
What lubricant formulation and coating thickness does Seagate use in its commercial HAMR drives? Answer only from the retrieved sources.
```

The Seagate pages in this index do not state a commercial lubricant formulation or a production overcoat thickness.

Shekhar et al. do state a thickness. Chunk `d82180a7-17ef-4705-ab42-b1698691fa10` (the same sentence is in `3b7c23b7-e462-4386-92ac-06dd52a55612`):

> The PFPE film is deposited at a thickness of 1–2 nm over the diamond-like carbon (DLC) overcoat of disk surfaces using a dip-coating technique.

That sentence is an experimental film in an academic paper. The paper does not identify it as Mozaic. An answer can cite this chunk and still treat the thickness as Seagate's commercial specification. The citation is valid. The attribution is not. This is the failure mode the grounding instruction does not, by itself, prevent.

## Forces on PFPE lubricant

History task `f7cd7052-d121-439f-8fab-f706136acfff`, or `data/checkpoints/f7cd7052-d121-439f-8fab-f706136acfff.json` when History is empty. Saved 2026-12-02.

```text
What three forces act on PFPE lubricant in a HAMR air bearing, and which force do the authors treat as negligible? Use only the corpus. Name the forces. Do not include code.
```

The checkpoint stores the task with a `Research:` prefix. The question is the one above.

This question is small enough for direct retrieval. The answer is one abstract. That is why it is useful. The correct terms are known, so the research note, the draft, and the review can be compared with the passage. It is an evidence-fidelity check. It is not evidence that a multi-agent loop is required, or that it answers better than a single retrieval call.

The Haiku draft quotes Tom, Cheng, and Bogy, Tribology Letters, 2024:

- "The collisions with the air bearing induce three forces—drag, thermophoresis, and lift." Chunk `9500ea8f-7c72-4413-9ae0-2d32a629b75a`, the abstract.
- "Of these, we find that lift forces are negligible." Same chunk.
- Section 2.2: "the drag and thermophoretic force can be comparable, whereas the lift force is virtually zero. Therefore, we ignore the lift force for the remainder of this study." Chunk `da1927a3-d58e-46cb-8843-ad98b387e3ec`.

The draft also records the limits of those passages. They name the forces and do not define them. Table 2 was not retrieved, so "negligible" has no magnitudes here. "Can be comparable" has no operating point. A van der Waals mention in chunk `ac7d1b33-91b5-4453-994b-ed3837fa59a3` stays out of the three-force list.

The reviewer approved, because the names match the quoted abstract and the gaps are marked. On the Haiku research note, "thermophoresis" appears at character 172 of 3,464, inside the 1,000 characters the reviewer sees. The approval is that model's verdict on the note and the draft. `_check_brief`, which looks for a filename, a citation id, and a fenced code sample, applies to implementation briefs. This task asked for no code.

The value Team is built for is the next kind of task: several sources, a written deliverable, a revision when the draft is incomplete, and the note, draft, and verdict kept. The force run is the control case where the right wording is already known.

## Three runs

Preparation runs on this index. They are not a benchmark. They do not show that Haiku is better in general, or that Team improves answer quality over Answer.

| Layer | What happened | What would address it |
| --- | --- | --- |
| Retrieval | The broader question missed the Tom paper. Task `ad999905-40cb-4b06-9e1c-3d16e82d174f`. | Decompose a multi-part question and check that each part has a retrieved passage. |
| Generation | Llama 3.2 renamed the forces after the Tom abstract had been retrieved. Task `c2cddb48-38b5-41df-a98b-436ed7130086`. | Keep a structured extract of the passage terms, and choose the model against that extract. |
| Verification | The reviewer approved the renamed forces. | Compare the claim's terms with the cited passage, rather than judging the research note alone. |
| Completion | After two revisions the broader draft still ended before the force section and the Seagate gap. The task was then completed with those issues attached. | A completion check for required sections, and a revision step that can extend an unfinished draft. |

**Retrieval.** The broader task asked for the graphene-versus-carbon-overcoat comparison and for Tom's three forces, then for what neither paper establishes about Seagate's commercial lubricant or production coating. The saved plan is one research step. Its query is that whole question. The eight retrieved passages are seven chunks of Dwivedi et al. and one chunk of Shekhar et al. The Tom paper is not among them. The draft says the three forces are not in the retrieved material, which matches that set, and then ends before the force section and the Seagate statement. The reviewer rejected twice. One issue was an unsourced "COF ~0.15". The graphene portion that was retrieved does include a 2.7 nm carbon-overcoat baseline and a theoretical thickness ratio of about 8–9× for one graphene layer.

The checkpoint does not keep the planner's original JSON, so there is no stored multi-step plan to inspect for this run. The executed path is the consolidated one. `OrchestratorAgent.execute` replaces a plan that contains more than one research step with `_research_then_write`, one query for the whole task. The comment on that rule records why it was added: separate research passes were summarizing the same chunks and dropping the terms. The tradeoff is the run above. The force question on its own retrieves the Tom abstract. Folded into one embedding with the graphene question, that abstract was not in the top eight.

**Generation.** On the Llama force run, retrieval stored Tom excerpts that contain "thermophoresis". The research note does not. It is 615 characters and states pressure gradient, viscous force, and centrifugal force, with viscous force negligible. It contains no "drag", "thermophoresis", "lift", or the Tom chunk id. The draft leads with those renamed forces, attributes them to Seagate, and also says the authors find lift negligible. The passage terms and the generated terms both appear, and the generated list is the one the note treats as the finding.

**Verification.** The reviewer approved that draft. Its reason is that the document matches the source research. The source research it received is the 615-character note. The 1,000-character cut did not remove the abstract: the abstract was never written into the note. The Tom excerpts sit on the artifact metadata, and `execute` appends those excerpts only when the task is an implementation brief. This one was not. The reviewer failed with the renamed note in the window, not because the window clipped a correct quotation.

**Completion.** `review_node` increments `revision_count` on each rejection. At 2 it marks the write step complete and appends the unresolved issues to the task errors. That is the broader run's ending state: an unfinished draft, delivered with the review attached.

## Implementation

### Answer prompt

`packages/api/lattice_api/chat.py`, `_prepare_answer` and `build_chat_answer`. Chunks at or above similarity 0.15 are sent in full and numbered. `_graph_hits` adds matching entity names beside them. The prompt tells the model to answer from those sources and to say when they do not contain the answer. Earlier turns are labeled as conversation. The FePt citations and the Shekhar thickness citation are this assembly. Nothing here compares the finished sentence with the chunk.

### Search

`packages/core/lattice/retrieval/vector_store.py`, `search` and `get_chunks`. Chroma returns a cosine distance. Similarity is `1 - distance`. `get_chunks` loads a chunk by id. The force question's Tom excerpts and the broader question's Dwivedi-and-Shekhar set are two calls to `search` with different query text.

### Orchestration

`packages/core/lattice/agents/orchestrator.py`, `execute` and `review_node`. `execute` is the consolidation to one research step, which is the query that missed the Tom paper. `review_node` is the loop that approved the Haiku force draft, approved the Llama rename, and after two rejections delivered the unfinished comparison. The graph returns from review to prepare, so a rejection can produce another draft until the budget is spent.

### Review

`packages/core/lattice/agents/reviewer.py`, `execute`, `_parse_verdict`, and `_check_brief`. `execute` builds the prompt from the full draft and `research.content[:1000]`. `_parse_verdict` stores `approved: false` when the boolean is missing. `_check_brief` is the deterministic gate, and `implementation_brief` in `researcher.py` turns it on only when the task asks for both a proof-of-concept and a briefing. The HAMR tasks never entered it. The Llama approval is `_parse_verdict` on a note that had already dropped the abstract's terms.

### Chunks

`packages/core/lattice/ingestion/chunker.py`, `ChunkConfig`. `max_tokens` 512, `overlap_tokens` 50, `min_chunk_tokens` 50, encoding `cl100k_base`. The Tom abstract and the Section 2.2 paragraph are chunks from that configuration. The abstract chunk is `9500ea8f-7c72-4413-9ae0-2d32a629b75a`.

### Graph context

`packages/core/lattice/agents/researcher.py`, `_graph_structure`. Up to four entity-name matches, three edges each, plus the chunk those entities were extracted from. On both force runs the stored graph lines are the two Seagate heading links. On the broader run the graph list is empty. The force names were not looked up here.

## What the infrastructure is for

Claude is the reasoning and generation component of this configuration. Lattice determines what evidence is available to the model, how that evidence is retrieved, how it is connected to generated conclusions, and how more complex research tasks are organized and reviewed.

Those responsibilities are separate so a persistent technical knowledge base can be reused across investigations, and so a different model can be used without rebuilding that infrastructure. The same corpus ran on local Llama 3.2 and on Claude Haiku, which is what made it possible to see which errors came from retrieval, generation, or verification.

For a specialized engineering team, the value of this infrastructure is the ability to customize and inspect those mechanisms. Document processing, retrieval, validation, and later engineering tools are code in this repository. Other document tools also answer from uploaded files and show sources. The distinction here is an inspectable pipeline, not a claim that those products lack a knowledge base, retrieval, or citations.

## Where this leaves the work

The index makes a chosen body of technical material reusable across questions. Citations and the saved note make it possible to separate a documented finding from an interpretation the passage does not support. Retrieval, generation, and verification failed in different runs, and the unfinished draft is a fourth gap: the workflow can complete while a required section is still missing.

Structured measurements, deterministic calculations, and predictive-model outputs are the natural next evidence to attach. They would be computed outside the generator and checked against the tool result. That path is not in this repository.
