"""The two graph phases the plugin adds to the ingestion of the sources (``cat.rabbit_hole.phases``).

Registered through the ``rabbithole_ingestion_phases`` hook (``main.py``) where the vector memory of the agent is
GraphRAG; the RabbitHole instantiates them without arguments for every run, so they keep no state: everything comes
from ``cat`` (the CheshireCat of the agent) and ``source``.

- ``graph_spacy_extraction`` (after ``embedding``): the NER, entity linking and similarity graph of the source;
- ``graph_llm_extraction`` (after the spaCy phase): the concepts and relations the agent's LLM extracts.

Both write the SAME graph (entities, PROVENANCE, RELATED_TO), but each phase owns its product: the spaCy phase
writes untagged nodes/edges (``concept_gen IS NULL``), the LLM phase tags everything it creates with the concept
generation (``concept_gen IS NOT NULL``). Each phase purges only its own artifacts, so re-running the LLM phase
keeps the spaCy graph (and vice versa); the LLM phase depends on the spaCy one and runs again when it runs.

The tag of the spaCy phase holds its models and the two extraction toggles (the concept toggle is in the spaCy tag
too: turning the concepts off must re-run the spaCy phase, and the LLM phase after it purges the concepts it wrote
before); technology patterns are refreshed on save (``refresh_technology_entities``), so they are not in its tag. The
tag of the LLM phase holds the full canonical concept material (parsed concept and relation definitions, stripped
prompt, agent LLM identity and the concept-relations toggle): every one of them changes the extracted concepts, so the
tag and reuse key move with them too. The save hook still recomputes concepts atomically when definitions/prompt
change. Migration impact: pre-existing phase tags, reuse keys and ``concept_gen`` tokens were computed without this
material and are intentionally invalidated once; affected sources re-run the phase and concepts are recomputed under
the new fingerprint.

``graphrag_handler`` is imported lazily (FX-9: the plugin loader reloads ``main.py`` before ``graphrag_handler.py``,
so a module-level binding would compare against the PRE-reload class and every ``isinstance`` guard would fail).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from typing import Any, Tuple

from cat.db.cruds import ingestions as crud_ingestions
from cat.log import log
from cat.rabbit_hole import chunks
from cat.rabbit_hole.diagnosis import Finding, PhaseDiagnosis
from cat.rabbit_hole.phases import (
    PHASE_EMBEDDING,
    IngestionPhase,
    IngestionSource,
    PhaseResult,
    ReuseDonor,
    ReuseStale,
)
from cat.services.factory.embedder import embedding_size
from cat.services.memory.models import VectorMemoryType

GRAPH_SPACY_PHASE = "graph_spacy_extraction"
GRAPH_LLM_PHASE = "graph_llm_extraction"

_INACTIVE = "graph backend is not active for this agent"
_STATUSES = ("done", "not_ready", "skipped", "error")


def graphrag_handler(cat):
    """The GraphRAG handler of the agent, or ``None`` when its vector memory is another one."""
    from .graphrag_handler import GraphRAGHandler

    handler = getattr(cat, "vector_memory_handler", None)
    return handler if isinstance(handler, GraphRAGHandler) else None


def collection_for_chat(chat_id: str | None) -> str:
    """The collection holding the points of a source: the knowledge base, or the episodic memory of its chat."""
    return str(VectorMemoryType.DECLARATIVE if chat_id is None else VectorMemoryType.EPISODIC)


def collection_of(source: IngestionSource) -> str:
    """The collection holding the points of the source: the knowledge base, or the episodic memory of its chat."""
    return collection_for_chat(source.chat_id)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=False)


def _reuse_key(phase_id: str, settings: Any, upstream: dict[str, str]) -> str:
    """The content reuse key of a graph phase: its id, settings and the upstream reuse keys (never the source name)."""
    folded = "|".join(f"{name}={upstream[name]}" for name in sorted(upstream))
    return hashlib.sha256(f"{phase_id}:{_canonical(settings)}:{folded}".encode()).hexdigest()


def _as_count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def to_result(phase_id: str, raw: Any) -> PhaseResult:
    """The handler's status dict as a ``PhaseResult``; anything else is an error, never a silent success."""
    if not isinstance(raw, dict) or raw.get("status") not in _STATUSES:
        return PhaseResult(status="error", reason=f"phase '{phase_id}' returned {raw!r}")
    retry_after = raw.get("retry_after")
    return PhaseResult(
        status=raw["status"],
        reason=raw.get("reason"),
        retry_after=float(retry_after) if isinstance(retry_after, (int, float)) else None,
        processed=_as_count(raw.get("processed")),
        expected=_as_count(raw.get("expected")),
        warnings=raw.get("warnings") or None,
    )


class _GraphPhase(IngestionPhase):
    #: The upstream reuse keys that must be present for this phase to deduplicate (its direct dependency).
    _reuse_required_upstream: Tuple[str, ...] = ()

    async def applies_to(self, source: IngestionSource, cat) -> Tuple[bool, str | None]:
        if graphrag_handler(cat) is None:
            return False, _INACTIVE
        return True, None

    async def delete(self, source: IngestionSource, cat) -> None:
        """Remove the graph artifacts THIS phase wrote for the source: its documents' entity edges and similarity
        edges (spaCy), its RELATED_TO provenance and the entities left orphaned, plus its pending extraction. The
        other graph phase's product is untouched. Idempotent; the documents themselves go with the points of the
        source (``embedding``)."""
        handler = graphrag_handler(cat)
        if handler is None:
            return
        await handler.purge_source_graph_artifacts(
            source.name, collection_of(source), source.chat_id, phase=self.id,
        )

    async def _embedder_size(self, cat) -> int:
        """The dimensionality of the active embedder (read-only)."""
        return await embedding_size(await cat.lizard.embedder())

    def _emit_once(self, key: tuple) -> bool:
        """Whether a tenant/collection-wide finding should be emitted for this run."""
        emitted = getattr(self, "_diagnose_emitted", None)
        if emitted is None:
            emitted = set()
            self._diagnose_emitted = emitted
        if key in emitted:
            return False
        emitted.add(key)
        return True

    def _mark_emitted(self, key: tuple) -> None:
        """Record a tenant/collection-wide finding as already emitted."""
        emitted = getattr(self, "_diagnose_emitted", None)
        if emitted is None:
            emitted = set()
            self._diagnose_emitted = emitted
        emitted.add(key)

    async def reuse_key(self, source: IngestionSource, cat) -> str | None:
        """The content key of the graph artifacts: the phase id, its settings and the upstream reuse keys.

        The source name is deliberately excluded: two sources with the same content and settings share the key.
        """
        upstream = {
            name: self.upstream_reuse_keys[name]
            for name in ("parsing_chunking", "embedding", "graph_spacy_extraction")
            if self.upstream_reuse_keys.get(name)
        }
        if not upstream or not any(
            self.upstream_reuse_keys.get(name) for name in self._reuse_required_upstream
        ):
            return None
        settings = await self.settings(cat)
        if settings is None:
            return None
        return _reuse_key(self.id, settings, upstream)

    async def _source_hash(self, source: IngestionSource, cat, handler) -> str | None:
        """The content hash of the source's stored chunks (the inputs the graph must match), or None without them."""
        rabbit_hole = getattr(cat, "rabbit_hole", None)
        pending = getattr(rabbit_hole, "_pending_chunks", None)
        if pending and pending[0] == source.name:
            docs = pending[1]
            return next((doc.metadata.get("hash") for doc in docs if doc.metadata.get("hash")), None)
        file_manager = getattr(cat, "file_manager", None)
        if file_manager is not None:
            try:
                docs, _ = await asyncio.to_thread(
                    chunks.read_chunks_payload, file_manager, source.agent_id, source.chat_id, source.name,
                )
                return next((doc.metadata.get("hash") for doc in docs if doc.metadata.get("hash")), None)
            except Exception:  # noqa: BLE001 - no stored chunks: fall back to the stored Document metadata
                pass
        try:
            pages = handler.iter_source_points(
                collection_of(source), source.name, source.chat_id, with_vectors=False
            )
            try:
                async for page in pages:
                    for point in page:
                        metadata = (getattr(point, "payload", None) or {}).get("metadata") or {}
                        if metadata.get("hash"):
                            return metadata["hash"]
            finally:
                aclose = getattr(pages, "aclose", None)
                if callable(aclose):
                    await aclose()
        except Exception:  # noqa: BLE001 - a read failure is a miss, never a failure of the phase
            return None
        return None

    async def _donor_handler(self, donor: ReuseDonor, source: IngestionSource, cat):
        """The donor cat and the GraphRAG handler that can read its tenant: the source's own or the donor agent's.

        The reuse key already folds the phase settings and the upstream reuse keys, so an aligned donor's graph is
        exactly the graph the source would extract. When the donor belongs to another agent, its graph is read
        through that agent's tenant-scoped handler (the current agent's handler filters by its own ``tenant_id``).
        The donor cat is returned together with its handler so the caller keeps it alive: dropping it runs
        ``CheshireCat.__del__`` -> ``shutdown()``, which closes the handler (and its driver) while the clone is still
        reading the donor's graph."""
        if donor.agent_id == source.agent_id:
            return cat, graphrag_handler(cat)
        lizard = getattr(cat, "lizard", None)
        if lizard is None:
            return None
        try:
            donor_cat = await lizard.get_cheshire_cat(donor.agent_id)
        except Exception as e:  # noqa: BLE001 - a missing donor agent is a dedup miss, never a failure of the phase
            log.warning(
                f"Agent id: {source.agent_id}. Cannot load the graph donor agent {donor.agent_id} "
                f"for {source.name}: {e}"
            )
            return None
        if donor_cat is None:
            return None
        handler = graphrag_handler(donor_cat)
        if handler is None:
            return None
        return donor_cat, handler

    async def copy(self, donor: ReuseDonor, source: IngestionSource, cat) -> PhaseResult | None:
        """Clone the donor source's graph artifacts for the source without running the extraction.

        The donor graph must match the source's stored chunks hash (``ReuseStale`` otherwise, before any write). The
        new source's Document nodes are created by the embedding phase copy; the clone maps the donor documents to
        them and copies the phase's artifacts under the same tenant/collection. A donor of another agent is read
        through that agent's GraphRAG handler (read-only, outside its write lock) and written through the source's.
        """
        handler = graphrag_handler(cat)
        if handler is None:
            return None
        donor_ref = await self._donor_handler(donor, source, cat)
        if donor_ref is None:
            return None
        # keep the donor cat alive for the whole copy: its finalizer shuts down the handler (closing the driver)
        _donor_cat, donor_handler = donor_ref
        if self.id == GRAPH_SPACY_PHASE:
            # the embedding copy started the extraction tasks of the new source: its graph is cloned, not extracted
            await handler._discard_source_tasks(source.name, source.chat_id)
        expected_hash = await self._source_hash(source, cat, handler)
        if expected_hash is None:
            return None
        try:
            counts = await handler.clone_source_graph(
                donor.name,
                collection_for_chat(donor.chat_id),
                donor.chat_id,
                source.name,
                collection_of(source),
                source.chat_id,
                self.id,
                expected_hash,
                donor_handler=donor_handler,
            )
        except ReuseStale:
            raise
        except Exception as e:  # noqa: BLE001 - the dedup is an optimization, never a failure of the phase
            log.warning(
                f"Agent id: {source.agent_id}. {self.id} reuse skipped for {source.name}: {e}"
            )
            return None
        if counts is None:
            return None
        log.info(
            f"Agent id: {source.agent_id}. Reused the {self.id} graph of {donor.name} for {source.name}."
        )
        return PhaseResult(status="done", processed=counts.get("processed"))

    def _empty_extraction_findings(self, row: dict[str, Any], source: IngestionSource) -> list[Finding]:
        """The ``graph.empty_extraction`` findings from THIS phase's diary warnings."""
        entry = (row.get("completed_phases") or {}).get(self.id) or {}
        findings: list[Finding] = []
        for warning in entry.get("warnings") or []:
            if not isinstance(warning, dict):
                warning = {"code": warning}
            if crud_ingestions.normalize_warning_code(warning.get("code")) != "empty_extraction":
                continue
            detail = (
                warning.get("message")
                or warning.get("detail")
                or f"Phase {self.id} reported an empty extraction for the source {source.name}"
            )
            findings.append(Finding(
                code="graph.empty_extraction", severity="warning", detail=str(detail),
            ))
        return findings

    def _crashed(self, error: Exception) -> PhaseDiagnosis:
        """The diagnosis of a phase whose diagnostic raised: the orchestrator reports it as crashed."""
        return PhaseDiagnosis(
            phase_id=self.id,
            status="failed",
            findings=(Finding(code="diagnostic.crashed", severity="error", detail=str(error)),),
        )


class GraphSpacyPhase(_GraphPhase):
    id = GRAPH_SPACY_PHASE
    label = "Extracting the entities"
    depends_on = (PHASE_EMBEDDING,)
    _reuse_required_upstream = ("embedding",)

    async def settings(self, cat) -> Any:
        handler = graphrag_handler(cat)
        return None if handler is None else handler.spacy_phase_settings()

    async def process(self, source: IngestionSource, cat) -> PhaseResult:
        handler = graphrag_handler(cat)
        if handler is None:
            return PhaseResult(status="skipped", reason=_INACTIVE)
        raw = await handler.run_spacy_extraction_phase(source.name, collection_of(source), source.chat_id)
        return to_result(self.id, raw)

    async def diagnose(self, source: IngestionSource, cat) -> PhaseDiagnosis:
        """Diagnose the graph artifacts the spaCy phase produced for the source (read-only).

        Owns the shared graph checks (documents, embeddings, dangling MENTIONS, indexes, Epoch, collection and
        document count) so the concept phase never reports them twice."""
        applies, reason = await self.applies_to(source, cat)
        if not applies:
            return PhaseDiagnosis(phase_id=self.id, status="skipped", reason=reason)
        handler = graphrag_handler(cat)
        if handler is None:
            return PhaseDiagnosis(phase_id=self.id, status="skipped", reason=_INACTIVE)
        try:
            embedder_size = await self._embedder_size(cat)
            context = await handler.diagnose_agent_context(collection_of(source))
            data = await handler.diagnose_source(
                source.name, collection_of(source), source.chat_id, self.id, embedder_size,
                context=context,
            )
            row = await crud_ingestions.get_status(source.agent_id, source.chat_id, source.name) or {}
            findings = self._empty_extraction_findings(row, source)
            findings.extend(self._spacy_findings(source, data, embedder_size))
            return PhaseDiagnosis(
                phase_id=self.id,
                status="ok" if not findings else "findings",
                findings=tuple(findings),
            )
        except Exception as e:  # noqa: BLE001 - the orchestrator reports a crashed phase
            return self._crashed(e)

    def _spacy_findings(self, source: IngestionSource, data: dict[str, Any], embedder_size: int) -> list[Finding]:
        """Map the ``diagnose_source`` counts of the spaCy phase's artifacts to findings."""
        findings: list[Finding] = []
        chunk_points = int(data.get("chunk_points") or 0)
        documents = int(data.get("documents") or 0)
        missing_documents = max(0, chunk_points - documents)
        if missing_documents:
            findings.append(Finding(
                code="graph.document_missing", severity="error",
                detail=(
                    f"{missing_documents} chunk points have no Document node "
                    f"for the source {source.name}"
                ),
                count=missing_documents, expected=chunk_points,
            ))
        if documents != chunk_points:
            findings.append(Finding(
                code="graph.document_count_mismatch", severity="warning",
                detail=(
                    f"The source {source.name} has {documents} Document nodes "
                    f"for {chunk_points} chunk points"
                ),
                count=documents, expected=chunk_points,
            ))
        documents_without_embedding = int(data.get("documents_without_embedding") or 0)
        if documents_without_embedding:
            findings.append(Finding(
                code="graph.document_embedding_missing", severity="error",
                detail=(
                    f"{documents_without_embedding} Document nodes lack the current-generation "
                    f"embedding for the source {source.name}"
                ),
                count=documents_without_embedding, expected=documents,
            ))
        entities_without_embedding = int(data.get("entities_without_embedding") or 0)
        if entities_without_embedding:
            findings.append(Finding(
                code="graph.entity_embedding_missing", severity="error",
                detail=(
                    f"{entities_without_embedding} Entity nodes lack the current-generation "
                    f"embedding for the source {source.name}"
                ),
                count=entities_without_embedding,
            ))
        mentions_dangling = int(data.get("mentions_dangling") or 0)
        if mentions_dangling:
            findings.append(Finding(
                code="graph.mentions_dangling", severity="error",
                detail=(
                    f"{mentions_dangling} MENTIONS edges cross the tenant boundary "
                    f"for the source {source.name}"
                ),
                count=mentions_dangling,
            ))
        generation = data.get("stored_generation")
        duplicate_entities = int(data.get("duplicate_entities") or 0)
        if duplicate_entities and self._emit_once(
            (source.agent_id, generation, "tenant", "duplicate_entities")
        ):
            findings.append(Finding(
                code="graph.duplicate_entities", severity="warning",
                detail=f"{duplicate_entities} duplicate entity name group(s) in the tenant",
                count=duplicate_entities,
            ))
        orphan_entities = int(data.get("orphan_entities") or 0)
        if orphan_entities and self._emit_once(
            (source.agent_id, generation, "tenant", "orphan_entity")
        ):
            findings.append(Finding(
                code="graph.orphan_entity", severity="warning",
                detail=f"{orphan_entities} Entity nodes have no incoming MENTIONS or PROVENANCE in the tenant",
                count=orphan_entities,
            ))
        missing_indexes: list[str] = []
        if not data.get("document_index_present"):
            missing_indexes.append(str(data.get("document_index_name") or "document vector index"))
        if not data.get("entity_index_present"):
            missing_indexes.append(str(data.get("entity_index_name") or "entity vector index"))
        if missing_indexes and self._emit_once(
            (source.agent_id, generation, "tenant", "index_missing")
        ):
            findings.append(Finding(
                code="graph.index_missing", severity="error",
                detail=f"Missing vector index(es): {', '.join(missing_indexes)}",
                count=len(missing_indexes),
            ))
        mismatched: list[str] = []
        document_dims = data.get("document_index_dimensions")
        if (
            data.get("document_index_present")
            and document_dims is not None
            and int(document_dims) != embedder_size
        ):
            mismatched.append(
                f"{data.get('document_index_name') or 'document vector index'}={document_dims}"
            )
        entity_dims = data.get("entity_index_dimensions")
        if (
            data.get("entity_index_present")
            and entity_dims is not None
            and int(entity_dims) != embedder_size
        ):
            mismatched.append(
                f"{data.get('entity_index_name') or 'entity vector index'}={entity_dims}"
            )
        if mismatched and self._emit_once(
            (source.agent_id, generation, "tenant", "index_dim_mismatch")
        ):
            findings.append(Finding(
                code="graph.index_dim_mismatch", severity="error",
                detail=(
                    f"Vector index dimensions differ from the embedder size {embedder_size}: "
                    f"{', '.join(mismatched)}"
                ),
                count=len(mismatched), expected=embedder_size,
            ))
        if not data.get("generation_matches", True) and self._emit_once(
            (source.agent_id, generation, "tenant", "epoch_mismatch")
        ):
            findings.append(Finding(
                code="graph.epoch_mismatch", severity="error",
                detail=(
                    f"Stored Epoch generation {data.get('stored_generation')!r} differs from "
                    f"the handler generation {data.get('handler_generation')!r}"
                ),
            ))
        collection_present = bool(data.get("collection_present", True))
        belongs_to_present = bool(data.get("belongs_to_present", True))
        if not collection_present or not belongs_to_present:
            belongs_missing = int(data.get("belongs_to_missing") or 0)
            collection_key = (
                source.agent_id, collection_of(source), generation, "collection_missing"
            )
            if belongs_missing > 0:
                emit = True
                self._mark_emitted(collection_key)
            else:
                emit = self._emit_once(collection_key)
            if emit:
                parts: list[str] = []
                if not collection_present:
                    parts.append("Collection node absent")
                if not belongs_to_present:
                    parts.append(
                        f"{belongs_missing} Document nodes lack BELONGS_TO"
                    )
                detail = "; ".join(parts)
                if belongs_missing > 0:
                    detail += f" for the source {source.name}"
                else:
                    detail += f" for collection {collection_of(source)}"
                findings.append(Finding(
                    code="graph.collection_missing", severity="error",
                    detail=detail,
                    count=belongs_missing if not belongs_to_present else None,
                ))
        return findings


class GraphConceptPhase(_GraphPhase):
    id = GRAPH_LLM_PHASE
    label = "Extracting the concepts"
    depends_on = (GRAPH_SPACY_PHASE,)
    _reuse_required_upstream = (GRAPH_SPACY_PHASE, PHASE_EMBEDDING)
    # An LLM-backed phase must not hold its source for the generic hour of
    # ``not_ready``. The concept extraction escalates the per-source call
    # timeout after timeouts (1x -> 2x -> 4x); at the default 180 s base timeout
    # that sequence is 1260 s plus the two 5 s retry sleeps, so 1500 s lets the
    # 4x attempt run instead of cutting it off at the old 300 s budget.
    not_ready_budget_seconds = 1500.0
    not_ready_budget_env = "CAT_INGESTION_LLM_PHASE_NOT_READY_BUDGET_SECONDS"

    async def settings(self, cat) -> Any:
        handler = graphrag_handler(cat)
        return None if handler is None else await handler.concept_phase_settings()

    async def process(self, source: IngestionSource, cat) -> PhaseResult:
        handler = graphrag_handler(cat)
        if handler is None:
            return PhaseResult(status="skipped", reason=_INACTIVE)
        raw = await handler.run_llm_extraction_phase(source.name, collection_of(source), source.chat_id, cat)
        return to_result(self.id, raw)

    async def diagnose(self, source: IngestionSource, cat) -> PhaseDiagnosis:
        """Diagnose the concept artifacts the LLM phase produced for the source (read-only).

        Owns only its own product: the empty-extraction warning and the dangling RELATED_TO/SIMILAR_TO edges."""
        applies, reason = await self.applies_to(source, cat)
        if not applies:
            return PhaseDiagnosis(phase_id=self.id, status="skipped", reason=reason)
        handler = graphrag_handler(cat)
        if handler is None:
            return PhaseDiagnosis(phase_id=self.id, status="skipped", reason=_INACTIVE)
        try:
            embedder_size = await self._embedder_size(cat)
            context = await handler.diagnose_agent_context(collection_of(source))
            data = await handler.diagnose_source(
                source.name, collection_of(source), source.chat_id, self.id, embedder_size,
                context=context,
            )
            row = await crud_ingestions.get_status(source.agent_id, source.chat_id, source.name) or {}
            findings = self._empty_extraction_findings(row, source)
            dangling = (
                int(data.get("related_to_dangling") or 0)
                + int(data.get("similar_to_dangling") or 0)
            )
            if dangling:
                findings.append(Finding(
                    code="graph.relation_dangling", severity="error",
                    detail=(
                        f"{dangling} RELATED_TO/SIMILAR_TO edges cross the tenant boundary "
                        f"for the source {source.name}"
                    ),
                    count=dangling,
                ))
            return PhaseDiagnosis(
                phase_id=self.id,
                status="ok" if not findings else "findings",
                findings=tuple(findings),
            )
        except Exception as e:  # noqa: BLE001 - the orchestrator reports a crashed phase
            return self._crashed(e)


__all__ = [
    "GRAPH_LLM_PHASE",
    "GRAPH_SPACY_PHASE",
    "GraphConceptPhase",
    "GraphSpacyPhase",
    "collection_for_chat",
    "collection_of",
    "to_result",
]
