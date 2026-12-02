"""
Writer Agent.

Consumes research artifacts and produces written documents —
documentation, reports, summaries, wiki pages, etc.

The Writer is the primary "write-back" agent. Its outputs are what
get committed to repos, published to wikis, or saved as documentation.
"""

from __future__ import annotations

import re
from pathlib import Path

import structlog

from lattice.agents.base import BaseAgent
from lattice.agents.researcher import implementation_brief
from lattice.agents.state import AgentRole, AgentState, Artifact

logger = structlog.get_logger()


class WriterAgent(BaseAgent):
    """Transforms research artifacts into polished written documents."""

    role = AgentRole.WRITER

    @property
    def system_prompt(self) -> str:
        return """You are a Technical Writer in an autonomous agent team. Your job is to:

1. Take research briefs and synthesize them into clear, well-structured documents
2. Produce content appropriate to the requested format (docs, reports, wiki, README, etc.)
3. Maintain proper citations from the research sources
4. Write in a professional, precise style appropriate for technical audiences

Guidelines:
- Structure with clear headings and sections
- Include relevant technical details without overwhelming
- Cite sources using [source_id] notation where information came from research
- Flag any areas where research was insufficient with [NEEDS_MORE_INFO]
- Produce COMPLETE documents, not outlines or summaries
- Distinguish research facts, proposed designs, and untested proof-of-concept code.
- Do not claim external web research or executed tests unless the supplied research records them.

Output the document content directly. Do NOT wrap in JSON."""

    async def execute(self, state: AgentState) -> AgentState:
        """Produce a written document from research artifacts."""
        task = state.original_task
        subtask = None
        if state.current_subtask_id and state.plan:
            for st in state.plan.subtasks:
                if st.id == state.current_subtask_id:
                    subtask = st
                    break

        # Gather research artifacts as context. The newest brief goes first so
        # repair evidence from a prior rejection isn't buried below the stale
        # original research.
        research_artifacts = state.get_artifacts_by_type("research")
        citation_aliases: dict[str, str] = {}
        if not research_artifacts:
            logger.warning("writer_no_research", task=task[:50])
            # Still attempt to write, but note the lack of research
            context = "No research artifacts available. Generate based on task description alone."
        else:
            ordered = list(reversed(research_artifacts))
            # Build an alias map up-front so UUIDs anywhere in the context
            # (research brief body, previous draft, excerpts) can be rewritten
            # to a single short [Sn] form. Mixing UUIDs with [Sn] confused the
            # writer into using a random UUID as a file prefix.
            if implementation_brief(task):
                # Cap the number of evidence rows and keep code before prose
                # so a small writer model doesn't stall on a huge context.
                evidence_rows = [(ev, art) for art in ordered
                                 for ev in art.metadata.get("evidence", [])]
                evidence_rows.sort(key=lambda row: 0 if row[0].get("doc_type") == "code" else 1)
                seen_ids: set[str] = set()
                for ev, _ in evidence_rows:
                    if ev["id"] in seen_ids or len(citation_aliases) >= 6:
                        continue
                    seen_ids.add(ev["id"])
                    citation_aliases[f"S{len(citation_aliases) + 1}"] = ev["id"]
            alias_by_source_id = {source_id: key for key, source_id in citation_aliases.items()}

            def alias(text: str) -> str:
                for source_id, key in alias_by_source_id.items():
                    text = text.replace(f"[{source_id}]", f"[{key}]")
                return text

            context_parts = ["## Research Findings\n"]
            for i, art in enumerate(ordered):
                label = "Latest research (use these passages first)" if i == 0 else f"Research Brief {i}"
                context_parts.append(f"### {label} (confidence: {art.confidence:.2f})")
                context_parts.append(alias(art.content) if citation_aliases else art.content)
                if implementation_brief(task):
                    context_parts.append("Retrieved source excerpts (cite the bracketed labels):")
                    for evidence in art.metadata.get("evidence", []):
                        key = alias_by_source_id.get(evidence["id"])
                        if key:
                            context_parts.append(f"[{key}] {evidence['source']}\n{evidence['excerpt']}")
            graph_lines = list(dict.fromkeys(
                line for art in ordered for line in (art.metadata.get("graph") or [])
            ))
            if graph_lines:
                context_parts.append("\n## Existing structure (from the knowledge graph)")
                context_parts.extend(graph_lines[:12])
            if implementation_brief(task) and citation_aliases:
                # Explicit cheat sheet: pair each retrieved file with its label.
                evidence_by_id = {ev["id"]: ev for art in ordered
                                  for ev in art.metadata.get("evidence", [])}
                context_parts.append("\n## Files you may cite (use ONLY these bracket labels)")
                for key, source_id in citation_aliases.items():
                    source = evidence_by_id.get(source_id, {}).get("source")
                    if source:
                        context_parts.append(f"- {source} → [{key}]")
            else:
                # The research summary is allowed to rename a term. The passage
                # is the source the draft has to follow.
                context_parts.append(
                    "\n## Retrieved passages (if these disagree with the summary, copy these terms)"
                )
                seen_ids: set[str] = set()
                for art in ordered:
                    for evidence in art.metadata.get("evidence", []):
                        if evidence["id"] in seen_ids or len(seen_ids) >= 4:
                            continue
                        seen_ids.add(evidence["id"])
                        context_parts.append(
                            f"[{evidence['id']}] {evidence['source']}\n{evidence['excerpt']}"
                        )
            context = "\n".join(context_parts)

        # If there was a previous rejection, include the previous draft so the
        # writer revises it instead of starting from a new topic every time.
        own_artifacts = state.get_artifacts_by_agent(self.role)
        own_ids = {a.id for a in own_artifacts if subtask is None or a.id == subtask.result_artifact_id}
        rejections = [r for r in state.reviews if not r.approved and r.artifact_id in own_ids]
        latest_rejection = rejections[-1] if rejections else None
        previous_draft = next(
            (a for a in reversed(own_artifacts) if a.id == latest_rejection.artifact_id),
            None,
        ) if latest_rejection else None

        query = subtask.description if subtask else task
        if latest_rejection and previous_draft:
            prior_body = previous_draft.content
            if citation_aliases:
                for source_id, key in alias_by_source_id.items():
                    prior_body = prior_body.replace(f"[{source_id}]", f"[{key}]")
            context += "\n\n## Previous Draft (to revise)\n"
            context += prior_body
            context += "\n\n## Reviewer Feedback on That Draft\n"
            context += f"Issues: {'; '.join(latest_rejection.issues)}\n"
            context += f"Suggestions: {'; '.join(latest_rejection.suggestions)}\n"
            context += f"Reasoning: {latest_rejection.reasoning}\n"
            user_msg = (
                f"Task: {task}\n\nSpecific instruction: {query}\n\n"
                "Revise the previous draft above to address the reviewer feedback. "
                "Keep the same topic and overall structure; address each issue listed. "
                "Do not switch to a different feature or subject. "
                "When a retrieved passage and the research summary disagree, use the passage's terms."
            )
        else:
            user_msg = (
                f"Task: {task}\n\nSpecific instruction: {query}\n\n"
                "Write the complete document based on the research provided. "
                "When a retrieved passage and the research summary disagree, use the passage's terms."
            )

        if implementation_brief(task):
            user_msg += (
                "\nDeliver a short implementation briefing. Name the target, limitation and chosen "
                "approach. After every filename reference, include the matching label in square "
                "brackets exactly as shown in 'Files you may cite', e.g. `./iclicker/join.ts [S1]`. "
                "Do not invent new labels, do not use parentheses, and do not omit the brackets. "
                "Describe the existing caller, proposed change, sample input and expected output. "
                "Include a complete fenced, language-labelled PoC in the target's language with "
                "representative values and a check for the expected result. Label verification "
                "status accurately. List unverified dependencies or upstream APIs as gaps."
            )
        result = await self._call_llm(user_msg, context=context)
        content = result.content
        if citation_aliases:
            # Accept the three common ways a weaker model might cite the alias:
            # [S1], (S1), or `S1` as a bare token. Rewrite each to the real UUID.
            for label, source_id in citation_aliases.items():
                pattern = re.compile(
                    rf"[\[\(`]{label}[\]\)`]|(?<![A-Za-z0-9]){label}(?![A-Za-z0-9])",
                )
                content = pattern.sub(f"[{source_id}]", content)
            # Small writer models can grasp "cite this file" but not the exact
            # bracket format. If a file from the cheat sheet is clearly named
            # in prose and no citation was added, append one on first mention.
            evidence_by_id = {ev["id"]: ev for art in research_artifacts
                              for ev in art.metadata.get("evidence", [])}
            for label, source_id in citation_aliases.items():
                if f"[{source_id}]" in content:
                    continue
                source = evidence_by_id.get(source_id, {}).get("source")
                if not source:
                    continue
                leaf = Path(source).name
                # Only inject if the leaf appears outside a code fence — citing
                # inside a fenced code block would corrupt the example.
                # Allow path separators before the leaf (e.g. "./iclicker/join.ts")
                # but reject when it is part of a longer identifier like "my_join.ts".
                match = re.search(rf"(?<![A-Za-z0-9_.-]){re.escape(leaf)}(?![A-Za-z0-9_.-])",
                                  content)
                if not match:
                    continue
                before, after = content[:match.end()], content[match.end():]
                # Skip if the leaf appears only inside a fenced block (odd
                # number of ``` markers before the match means we're inside).
                if before.count("```") % 2 == 1:
                    continue
                content = f"{before} [{source_id}]{after}"

        # Collect citations from research that informed this document
        citations = []
        for art in research_artifacts:
            citations.extend(art.citations)

        if implementation_brief(task):
            citations = [item for item in citations if f"[{item}]" in content]
        artifact = self._create_artifact(
            artifact_type="document",
            content=content,
            citations=list(dict.fromkeys(citations)),
            confidence=0.9 if research_artifacts else 0.5,
            metadata={
                "query": query,
                "research_count": len(research_artifacts),
                "is_revision": len(rejections) > 0,
            },
        )

        state.artifacts.append(artifact)
        logger.info(
            "writer_complete",
            doc_length=len(result.content),
            based_on_research=len(research_artifacts),
        )
        return state
