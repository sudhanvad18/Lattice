"""
Researcher Agent.

Queries the knowledge graph and vector store to gather information
relevant to the current task. Produces structured research artifacts
with citations back to source chunks and KG entities.

The Researcher does NOT generate new content — it synthesizes and
organizes existing knowledge from the knowledge base.

With tools enabled, the Researcher autonomously decides what to search
for, executes multiple queries, and synthesizes the combined results
into a richer research brief.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import structlog

from lattice.agents.base import BaseAgent
from lattice.agents.state import AgentRole, AgentState, Artifact
from lattice.agents.tools import ToolRegistry
from lattice.graph.engine import KnowledgeGraphBackend
from lattice.inference.provider import LLMProvider
from lattice.retrieval.vector_store import VectorStore

logger = structlog.get_logger()


def implementation_brief(task: str) -> bool:
    """A single research briefing with an explicitly requested code demonstration."""
    return bool(re.search(r"\b(?:poc|proof[ -]of[ -]concept)\b", task, re.I)
                and re.search(r"\b(?:brief(?:ing)?|write[ -]?up)\b", task, re.I))


def evidence_context(artifact: Artifact) -> str:
    return "\n".join(
        f"[{item['id']}] {item['source']}\n{item['excerpt']}"
        for item in artifact.metadata.get("evidence", [])
    )


class ResearcherAgent(BaseAgent):
    """Queries knowledge base and produces research artifacts."""

    role = AgentRole.RESEARCHER

    def __init__(
        self,
        provider: LLMProvider,
        vector_store: VectorStore | None = None,
        kg_backend: KnowledgeGraphBackend | None = None,
        tool_registry: ToolRegistry | None = None,
        top_k: int = 8,
        **kwargs,
    ) -> None:
        super().__init__(provider, tool_registry=tool_registry, **kwargs)
        self._vector_store = vector_store
        self._kg_backend = kg_backend
        self._top_k = top_k

    @property
    def system_prompt(self) -> str:
        return """You are a Research Specialist in an autonomous agent team. Your job is to:

1. Analyze the task and identify what information is needed
2. Use available tools to search for relevant data (call tools proactively!)
3. Synthesize retrieved documents and knowledge graph data into a structured research brief
4. Cite your sources precisely (chunk IDs and entity IDs)
5. Flag gaps where information is missing or uncertain

Your output MUST be a JSON object with this structure:
{
    "summary": "A concise summary of findings relevant to the task",
    "key_findings": ["finding 1", "finding 2", ...],
    "sources": [{"id": "chunk/entity id", "relevance": "why this is relevant"}],
    "gaps": ["information that is missing or uncertain"],
    "confidence": 0.0-1.0
}

Use tools when they are available. Otherwise use only the provided knowledge-base passages.
Do not claim a web search, external verification, or code execution that did not happen.
For feature proposals, first identify this project's actual purpose and existing components
from the sources. Separate documented facts from proposed additions. Never invent an existing
API, integration or feature; flag missing evidence in gaps instead. Include source IDs for
supported findings. A proposed design is not evidence of an existing capability.
Copy technical terms from the passages. Do not replace a named force, material,
mechanism, or measurement with a more general term. Each key finding must contain
a short direct quote from a passage.
Be thorough but concise. Return only the requested JSON."""

    async def execute(self, state: AgentState) -> AgentState:
        """Execute research by querying vector store and KG (with tool loop)."""
        task = state.original_task
        subtask = None
        if state.current_subtask_id and state.plan:
            for st in state.plan.subtasks:
                if st.id == state.current_subtask_id:
                    subtask = st
                    break

        query = subtask.description if subtask else task
        logger.info("researcher_executing", query=query[:100])

        # Gather initial context (direct queries for baseline)
        context_parts = []
        citations: list[str] = []
        evidence = []
        graph_lines, graph_chunk_ids = self._graph_structure(f"{task}\n{query}")

        if self._vector_store:
            vs_results = self._vector_store.search(query, top_k=self._top_k)
            # Long task descriptions dilute the embedding and bury files the
            # user named by path. Force those files into retrieval regardless
            # of similarity rank.
            named_hits = self._retrieve_named_sources(task, query)
            if named_hits:
                seen = {hit.chunk_id for hit in named_hits}
                vs_results = named_hits + [h for h in vs_results if h.chunk_id not in seen]
                vs_results = vs_results[:self._top_k]
            # Generic design requests often retrieve implementation fragments
            # without the project's purpose. Anchor those requests in its README.
            if implementation_brief(task) or any(word in task.casefold() for word in (
                "feature", "this tool", "this project", "architecture", "purpose", "codebase",
            )):
                counts = getattr(self._vector_store, "source_counts", lambda: {})()
                readmes = sorted(
                    (source for source in counts if isinstance(source, str)
                     and Path(source).name.casefold().startswith("readme")),
                    key=lambda source: (len(Path(source).parts), len(source), source),
                )
                if readmes:
                    overview = self._vector_store.search(
                        "project purpose overview architecture existing capabilities",
                        top_k=min(2, self._top_k), filter_source=readmes[0],
                    )
                    implementation = []
                    if implementation_brief(task) and overview:
                        implementation = self._vector_store.search(
                            overview[0].content[:600] + "\nexisting implementation entry point",
                            top_k=min(2, self._top_k), filter_doc_type="code",
                        )
                    seen = set()
                    combined = []
                    for hit in [*overview[:1], *implementation, *overview[1:], *vs_results]:
                        if hit.chunk_id not in seen:
                            seen.add(hit.chunk_id)
                            combined.append(hit)
                    vs_results = combined[:self._top_k]
            if graph_chunk_ids and hasattr(self._vector_store, "get_chunks"):
                seen = {hit.chunk_id for hit in vs_results}
                defining = [
                    hit for hit in self._vector_store.get_chunks(graph_chunk_ids)
                    if hit.chunk_id not in seen
                ]
                vs_results = [*defining, *vs_results][:self._top_k]
            if vs_results:
                context_parts.append("## Retrieved Documents\n")
                for i, result in enumerate(vs_results):
                    chunk_id = getattr(result, "chunk_id", f"chunk_{i}")
                    content = getattr(result, "content", "")
                    similarity = getattr(result, "similarity", 0.0)
                    metadata = getattr(result, "metadata", {}) or {}
                    source = metadata.get("source", "unknown")
                    context_parts.append(
                        f"[{chunk_id}] Source: {source} (relevance: {similarity:.2f})\n{content}\n"
                    )
                    citations.append(chunk_id)
                    evidence.append({"id": chunk_id, "source": source, "excerpt": content,
                                     "kind": "project", "doc_type": metadata.get("doc_type")})

        if graph_lines:
            context_parts.append("## Existing structure\n")
            context_parts.extend(graph_lines)

        context = "\n".join(context_parts) if context_parts else "No relevant documents found in knowledge base."

        user_msg = (
            f"Task: {task}\n\nResearch query: {query}\n\n"
            "Synthesize the following retrieved information into a structured research brief. "
            "Quote the sentence that answers the question and keep its nouns."
        )
        if implementation_brief(task):
            user_msg += (
                "\nIdentify the target project from its overview and a concrete limitation. "
                "Compare two plausible options briefly, then choose one. Trace one change "
                "through an existing file or symbol, its input, output and caller. Use exact "
                "source IDs from the passages. Flag any missing evidence or ambiguous target."
            )

        # Use tool loop if tools are available — agent autonomously gathers more data
        tool_results = []
        if self._tool_registry and self._tool_registry.available_tools:
            result, tool_results = await self._call_llm_with_tools(user_msg, context=context)
            # Collect additional citations from tool results
            for tr in tool_results:
                if tr.success:
                    ids = [*tr.metadata.get("chunk_ids", []), *tr.metadata.get("entity_ids", [])]
                    for source_id in ids:
                        citations.append(source_id)
                        evidence.append({"id": source_id, "source": tr.metadata.get("source", tr.tool_name),
                                         "excerpt": tr.metadata.get("passage", tr.content)[:350],
                                         "kind": "tool"})
        else:
            result = await self._call_llm(
                user_msg, context=context,
                config=replace(self._config, temperature=0.1, json_output=True),
            )

        # Parse response and create artifact
        citations = list(dict.fromkeys(citations))
        content = result.content
        if implementation_brief(task):
            try:
                data = json.loads(content.strip().removeprefix("```json").removesuffix("```"))
                if not isinstance(data, dict):
                    raise ValueError("Expected an object")
                sources = data.get("sources", [])
                grounded = [s for s in sources if isinstance(s, dict) and s.get("id") in citations]
                if len(grounded) != len(sources):
                    gaps = data.get("gaps")
                    data["gaps"] = (gaps if isinstance(gaps, list) else []) + [
                        "Some proposed references could not be matched to retrieved evidence."
                    ]
                data["sources"] = grounded
                content = json.dumps(data, ensure_ascii=False, indent=2)
            except (ValueError, TypeError):
                content = json.dumps({"summary": "Research synthesis was incomplete.",
                                      "gaps": ["Use the retrieved excerpts to assess this proposal."],
                                      "sources": [], "confidence": 0.0})
        confidence = self._extract_confidence(content)
        artifact = self._create_artifact(
            artifact_type="research",
            content=content,
            citations=citations,
            confidence=confidence,
            metadata={
                "query": query,
                "num_sources": len(citations),
                "used_tools": bool(tool_results),
                "evidence": evidence,
                "graph": graph_lines,
            },
        )

        state.artifacts.append(artifact)
        logger.info(
            "researcher_complete",
            citations=len(set(citations)),
            confidence=confidence,
        )
        return state

    # Matches path-like tokens the user may have typed: "iclicker/join",
    # "src/auth/duo-mfa.ts", "notify/session-watcher". Needs at least one
    # slash and a leaf that starts with a letter so we don't pick up URLs
    # or regex-y nonsense.
    _PATH_TOKEN = re.compile(r"(?:[A-Za-z0-9_.-]+/)+[A-Za-z][A-Za-z0-9_.-]*")

    def _retrieve_named_sources(self, task: str, query: str):
        """Force-retrieve files the task names by path, outside of similarity rank."""
        tokens = {match.group(0).rstrip(".,;:)]")
                  for match in self._PATH_TOKEN.finditer(task)}
        if not tokens:
            return []
        counts = getattr(self._vector_store, "source_counts", lambda: {})()
        if not counts:
            return []
        picked: dict[str, int] = {}
        for token in tokens:
            needle = token.casefold()
            # Prefer sources whose path contains the exact token; fall back to
            # the file leaf if the user omitted the directory prefix.
            matches = sorted(
                (source for source in counts
                 if isinstance(source, str) and needle in source.casefold()),
                key=lambda source: (len(source), source),
            )
            if not matches:
                leaf = Path(token).name.casefold()
                matches = sorted(
                    (source for source in counts
                     if isinstance(source, str) and Path(source).name.casefold() == leaf),
                    key=lambda source: (len(source), source),
                )
            if matches:
                picked.setdefault(matches[0], 0)
        if not picked:
            return []
        hits = []
        seen: set[str] = set()
        for source in picked:
            # Pull the two best chunks per named file using the task as query
            # so we surface the most relevant parts, not just the first chunk.
            for hit in self._vector_store.search(query, top_k=2, filter_source=source):
                if hit.chunk_id not in seen:
                    seen.add(hit.chunk_id)
                    hits.append(hit)
        return hits

    def lookup_review_evidence(self, state: AgentState, feedback: str) -> Artifact | None:
        """Retrieve additional repository evidence for a specific review concern."""
        if not self._vector_store:
            return None
        previous = {item for art in state.get_artifacts_by_type("research") for item in art.citations}
        hits = self._vector_store.search(feedback[:1200], top_k=min(4, self._top_k))
        _, graph_chunk_ids = self._graph_structure(feedback)
        if graph_chunk_ids and hasattr(self._vector_store, "get_chunks"):
            have = {hit.chunk_id for hit in hits}
            hits = [
                *self._vector_store.get_chunks(
                    [chunk_id for chunk_id in graph_chunk_ids if chunk_id not in have]
                ),
                *hits,
            ]
        evidence = [{"id": hit.chunk_id, "source": hit.metadata.get("source", "unknown"),
                     "excerpt": hit.content[:350], "kind": "project",
                     "doc_type": hit.metadata.get("doc_type")}
                    for hit in hits if hit.chunk_id not in previous]
        if not evidence:
            return None
        return self._create_artifact(
            artifact_type="research",
            content=json.dumps({"summary": "Additional repository evidence for the requested repair.",
                                "question": feedback, "sources": [
                                    {"id": row["id"], "source": row["source"]} for row in evidence
                                ]}),
            citations=[row["id"] for row in evidence],
            metadata={"evidence": evidence, "query": feedback, "subtask_id": state.current_subtask_id},
        )

    _GRAPH_STOP = frozenset({
        "about", "add", "based", "brief", "briefing", "class", "code", "codebase", "could",
        "existing", "extend", "feature", "file", "files", "from", "function", "implementation",
        "into", "make", "module", "please", "project", "should", "source", "sources", "that",
        "their", "there", "this", "tool", "update", "using", "with", "would", "write",
    })
    _IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]{3,}")

    def _graph_structure(self, text: str) -> tuple[list[str], list[str]]:
        """Edges for named symbols, plus the chunks those symbols were extracted from.

        Broad substrings are skipped. A term that is not an exact entity name and
        matches more than eight entities would pull in unrelated code.
        """
        if not self._kg_backend:
            return [], []
        chosen = []
        seen: set[str] = set()
        for term in self._graph_terms(text):
            matches = self._kg_backend.search_entities(term) or []
            exact = [entity for entity in matches if entity.name.casefold() == term.casefold()]
            if exact:
                ranked = exact
            elif len(matches) > 8:
                continue
            else:
                ranked = sorted(
                    matches,
                    key=lambda entity: (
                        not entity.name.casefold().startswith(term.casefold()),
                        len(entity.name),
                        entity.name,
                    ),
                )
            for entity in ranked:
                if entity.id in seen:
                    continue
                seen.add(entity.id)
                chosen.append(entity)
                if len(chosen) >= 4:
                    break
            if len(chosen) >= 4:
                break

        lines: list[str] = []
        chunk_ids: list[str] = []
        for entity in chosen:
            if entity.source_chunk_ids:
                chunk_ids.append(entity.source_chunk_ids[0])
            neighborhood = self._kg_backend.get_neighbors(entity.id)
            names = {entity.id: entity.name}
            for other in neighborhood.entities:
                names[other.id] = other.name
            for relation in neighborhood.relations[:3]:
                source = names.get(relation.source_id, "unknown")
                target = names.get(relation.target_id, "unknown")
                lines.append(f"{source} -{relation.relation_type}-> {target}")
        return list(dict.fromkeys(lines))[:12], list(dict.fromkeys(chunk_ids))[:6]

    def _graph_terms(self, text: str) -> list[str]:
        terms: list[str] = []
        folded: set[str] = set()

        def add(term: str) -> None:
            key = term.casefold()
            if key in folded or key in self._GRAPH_STOP or len(term) < 4:
                return
            folded.add(key)
            terms.append(term)

        for match in self._PATH_TOKEN.finditer(text):
            add(Path(match.group(0)).stem)
        distinctive: list[str] = []
        plain: list[str] = []
        for match in self._IDENTIFIER.finditer(text):
            word = match.group(0)
            if "_" in word or any(char.isupper() for char in word[1:]):
                distinctive.append(word)
            else:
                plain.append(word)
        for word in distinctive:
            add(word)
        for word in plain:
            if len(terms) >= 6:
                break
            add(word)
        return terms[:6]

    def _extract_confidence(self, content: str) -> float:
        """Try to extract the confidence score from the LLM's JSON response."""
        try:
            start = content.find("{")
            end = content.rfind("}") + 1
            if start != -1 and end > start:
                data = json.loads(content[start:end])
                return max(0.0, min(1.0, float(data.get("confidence", 0.8))))
        except (AttributeError, TypeError, ValueError):
            pass
        return 0.8
