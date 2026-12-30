"""Read-only graph diagnostics of the GraphRAG plugin (todos 9-11).

Standalone script (plugin rules: the body runs only as ``__main__``). No Neo4j, no network, no Redis: the handler's
session is an in-memory fake that answers the diagnostic Cypher and rejects any write query, and the phase diary is
patched in memory. Covers:

- ``_peek_generation``: read-only, stored generation returned, missing Epoch -> ``"v1"``;
- ``diagnose_source``: counts/flags for chunk points, Document nodes, missing embeddings, dangling
  MENTIONS/RELATED_TO/SIMILAR_TO, duplicate/orphan entities, Collection/BELONGS_TO, index presence/dimensions and
  generation match (including a fresh handler with ``_generation is None``), including the empty-graph case;
- ``diagnose_source_points``: Finding-shaped dicts for text points, no ``get_all_tenant_points`` call;
- both phase ``diagnose`` maps: the spaCy phase owns the shared codes plus its own ``graph.empty_extraction``; the
  concept phase owns only its own ``graph.empty_extraction`` and ``graph.relation_dangling``;
- inactive backend -> ``skipped`` with ``_INACTIVE``; exception -> ``status="failed"`` with ``diagnostic.crashed``;
- the fake write detector rejects any ``MERGE``/``CREATE``/``SET`` (and ``DELETE``/``DROP``/``REMOVE``) query
  (red/green proof via ``--red-proof``).

Run from the host venv with the core checkout on ``PYTHONPATH``:

    python tests/test_graph_diagnosis.py
"""

if __name__ == "__main__":
    import asyncio
    import hashlib
    import os
    import re
    import sys
    import traceback
    import types

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import graph_fakes as gf

    main, handler_mod, phases_mod = gf.bootstrap("_graphrag_diagnosis_test")

    from cat.db.cruds import ingestions as crud_ingestions
    from cat.rabbit_hole.diagnosis import Finding
    from cat.rabbit_hole.phases import IngestionSource

    WRITE_RE = re.compile(r"\b(MERGE|SET|CREATE|DELETE|DROP|REMOVE)\b", re.IGNORECASE)
    DIAG_TOKEN = hashlib.sha256(b"tenant1").hexdigest()[:16]
    WRITE_SAMPLES = [
        ("MERGE", "MERGE (e:Epoch {tenant_id: $tenant_id}) ON CREATE SET e.generation = 'v1'"),
        ("CREATE", "CREATE (e:Epoch {tenant_id: $tenant_id})"),
        ("SET", "MATCH (e:Epoch {tenant_id: $tenant_id}) SET e.generation = 'v1'"),
        ("DELETE", "MATCH (e:Epoch {tenant_id: $tenant_id}) DELETE e"),
        ("DROP", f"DROP INDEX document_embeddings_{DIAG_TOKEN}_v1"),
        ("REMOVE", "MATCH (e:Epoch {tenant_id: $tenant_id}) REMOVE e.generation"),
    ]

    class FakeResult:
        def __init__(self, records):
            self._records = list(records)

        async def single(self):
            return self._records[0] if self._records else None

        async def data(self):
            return list(self._records)

    class DiagnosisSession:
        """In-memory Neo4j session for the diagnostic Cypher; rejects any write query."""

        def __init__(self, state):
            self.state = state
            self.queries = []
            self.write_queries = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def run(self, query, **params):
            self.queries.append((query, params))
            if WRITE_RE.search(query):
                self.write_queries.append(query)
                raise AssertionError(f"write query detected: {query}")
            s = self.state
            q = query
            if "RETURN e.generation AS gen" in q:
                return FakeResult([{"gen": s.get("stored_generation")}])
            if "WITH d LIMIT 1" in q:
                return FakeResult([{"count": s.get("chunk_points", 0)}])
            if (
                "MATCH (c:Collection" in q
                and "RETURN count(d) AS count" in q
                and "WITH d LIMIT 1" not in q
            ):
                return FakeResult([{"count": s.get("chunk_points", 0)}])
            if "RETURN count(c) > 0 AS present" in q:
                return FakeResult([{"present": s.get("collection_present", True)}])
            if "AS documents" in q and "AS linked" in q:
                return FakeResult([{
                    "documents": s.get("documents", 0),
                    "linked": s.get("linked", 0),
                }])
            if "d.embedding_" in q and "IS NULL" in q and "RETURN count(d) AS count" in q:
                return FakeResult([{"count": s.get("documents_without_embedding", 0)}])
            if (
                "e.entity_embedding_" in q
                and "IS NULL" in q
                and "RETURN count(DISTINCT e) AS count" in q
            ):
                return FakeResult([{"count": s.get("entities_without_embedding", 0)}])
            if (
                "[:MENTIONS]->(e:Entity)" in q
                and "e.tenant_id IS NULL" in q
                and "RETURN count(*) AS count" in q
            ):
                return FakeResult([{"count": s.get("mentions_dangling", 0)}])
            if "RELATED_TO" in q:
                return FakeResult([{"count": s.get("related_to_dangling", 0)}])
            if "SIMILAR_TO_" in q:
                return FakeResult([{"count": s.get("similar_to_dangling", 0)}])
            if "toLower(trim(e.name))" in q:
                return FakeResult([{"count": s.get("duplicate_entities", 0)}])
            if "NOT (e)<-[:MENTIONS]-()" in q:
                count = s.get("orphan_entities", 0)
                if "NOT (e)<-[:PROVENANCE]-()" not in q:
                    # Without the PROVENANCE guard, CONCEPT entities (PROVENANCE
                    # only, no MENTIONS) are miscounted as orphans.
                    count += s.get("provenance_only_entities", 0)
                return FakeResult([{"count": count}])
            if "SHOW INDEXES" in q:
                gen = s.get("stored_generation") or "v1"
                records = []
                doc_dims = s.get("document_index_dimensions")
                if doc_dims is not None:
                    records.append({
                        "name": f"document_embeddings_{DIAG_TOKEN}_{gen}",
                        "type": "VECTOR",
                        "options": {"indexConfig": {"vector.dimensions": doc_dims}},
                    })
                ent_dims = s.get("entity_index_dimensions")
                if ent_dims is not None:
                    records.append({
                        "name": f"entity_embeddings_{DIAG_TOKEN}_{gen}",
                        "type": "VECTOR",
                        "options": {"indexConfig": {"vector.dimensions": ent_dims}},
                    })
                return FakeResult(records)
            if "RETURN c.embedder_name AS embedder_name" in q:
                cfg = s.get("collection_embedder_config")
                if cfg is None:
                    return FakeResult([{"embedder_name": None, "embedder_size": None}])
                return FakeResult([{"embedder_name": cfg[0], "embedder_size": cfg[1]}])
            if "RETURN d.id AS id, d.content AS content" in q:
                return FakeResult(s.get("points", []))
            raise AssertionError(f"unexpected query: {q}")

    class FakeLizard:
        def __init__(self, size):
            self._embedder = types.SimpleNamespace(size=size)

        async def embedder(self):
            return self._embedder

    class FakeCat:
        def __init__(self, handler, embedder_size=4):
            self.vector_memory_handler = handler
            self.lizard = FakeLizard(embedder_size)

    def make_state(**overrides):
        state = {
            "stored_generation": "v1",
            "chunk_points": 2,
            "collection_present": True,
            "documents": 2,
            "linked": 2,
            "documents_without_embedding": 0,
            "entities_without_embedding": 0,
            "mentions_dangling": 0,
            "related_to_dangling": 0,
            "similar_to_dangling": 0,
            "duplicate_entities": 0,
            "orphan_entities": 0,
            "provenance_only_entities": 0,
            "document_index_dimensions": 1024,
            "entity_index_dimensions": 1024,
            "collection_embedder_config": ("fake", 1024),
            "points": [],
        }
        state.update(overrides)
        return state

    def make_diagnosis_handler(state, *, generation="v1", embedder=None):
        handler = gf.make_handler(handler_mod, "tenant1", enable_entity_extraction=False)
        handler.agent_id = "tenant1"
        handler._generation = generation
        if generation is not None:
            handler._names = handler._versioned_names(generation)
        handler._embedder = embedder

        async def noop():
            return None

        async def no_system_embedder():
            return None

        handler._ensure_connected = noop
        handler._system_embedder = no_system_embedder
        session = DiagnosisSession(state)
        handler._get_session = lambda: session
        return handler, session

    def make_spacy_data(**overrides):
        data = {
            "chunk_points": 2,
            "documents": 2,
            "documents_without_embedding": 0,
            "entities_without_embedding": 0,
            "mentions_dangling": 0,
            "related_to_dangling": 0,
            "similar_to_dangling": 0,
            "duplicate_entities": 0,
            "orphan_entities": 0,
            "collection_present": True,
            "belongs_to_present": True,
            "belongs_to_missing": 0,
            "document_index_present": True,
            "document_index_dimensions": 4,
            "entity_index_present": True,
            "entity_index_dimensions": 4,
            "document_index_name": f"document_embeddings_{DIAG_TOKEN}_v1",
            "entity_index_name": f"entity_embeddings_{DIAG_TOKEN}_v1",
            "stored_generation": "v1",
            "handler_generation": "v1",
            "generation_matches": True,
        }
        data.update(overrides)
        return data

    def fake_context(handler):
        """A minimal agent context for tests that replace ``diagnose_source``."""
        async def _context(collection_name, *, refresh=False):
            return {
                "collection_name": collection_name,
                "stored_generation": "v1",
                "handler_generation": "v1",
                "generation_matches": True,
                "names": handler._versioned_names("v1"),
                "collection_present": True,
                "duplicate_entities": 0,
                "orphan_entities": 0,
                "document_index_dimensions": 4,
                "entity_index_dimensions": 4,
            }
        return _context

    async def with_row(row, coro_factory):
        original = crud_ingestions.get_status

        async def fake_get_status(*args, **kwargs):
            return row

        crud_ingestions.get_status = fake_get_status
        try:
            return await coro_factory()
        finally:
            crud_ingestions.get_status = original

    # ── todo 9: read-only generation probe ──────────────────────────────────
    async def test_peek_generation_read_only():
        state = make_state(stored_generation="v3")
        handler, session = make_diagnosis_handler(state)
        assert await handler._peek_generation() == "v3"
        assert session.write_queries == []
        assert len(session.queries) == 1
        query, params = session.queries[0]
        assert "MATCH (e:Epoch {tenant_id: $tenant_id}) RETURN e.generation AS gen" in query
        assert params == {"tenant_id": "tenant1"}

        state["stored_generation"] = None
        handler2, session2 = make_diagnosis_handler(state)
        assert await handler2._peek_generation("tenant-x") == "v1"
        assert session2.write_queries == []
        assert session2.queries[0][1] == {"tenant_id": "tenant-x"}

    # ── todo 10: diagnose_source ────────────────────────────────────────────
    async def test_diagnose_source_clean():
        state = make_state()
        handler, session = make_diagnosis_handler(state)
        diag = await handler.diagnose_source(
            "doc.txt", "declarative", None, "graph_spacy_extraction", 1024,
        )
        assert diag["source"] == "doc.txt"
        assert diag["collection_name"] == "declarative"
        assert diag["chat_id"] is None
        assert diag["phase_id"] == "graph_spacy_extraction"
        assert diag["embedder_size"] == 1024
        assert diag["chunk_points"] == 2
        assert diag["documents"] == 2
        assert diag["documents_without_embedding"] == 0
        assert diag["entities_without_embedding"] == 0
        assert diag["mentions_dangling"] == 0
        assert diag["related_to_dangling"] == 0
        assert diag["similar_to_dangling"] == 0
        assert diag["duplicate_entities"] == 0
        assert diag["orphan_entities"] == 0
        assert diag["collection_present"] is True
        assert diag["belongs_to_present"] is True
        assert diag["belongs_to_missing"] == 0
        assert diag["document_index_present"] is True
        assert diag["document_index_dimensions"] == 1024
        assert diag["entity_index_present"] is True
        assert diag["entity_index_dimensions"] == 1024
        expected_names = handler._versioned_names("v1", handler.agent_id)
        assert diag["document_index_name"] == expected_names["index"], diag
        assert diag["entity_index_name"] == expected_names["entity_index"], diag
        assert DIAG_TOKEN in diag["document_index_name"]
        assert DIAG_TOKEN in diag["entity_index_name"]
        assert diag["stored_generation"] == "v1"
        assert diag["handler_generation"] == "v1"
        assert diag["generation_matches"] is True
        assert session.write_queries == []
        source_queries = [params for q, params in session.queries if "source_frag" in params]
        assert source_queries
        assert all(p["source_frag"] == '"source": "doc.txt"' for p in source_queries)
        assert all("chat_frag" not in p for p in source_queries)

    async def test_diagnose_source_empty_graph():
        state = make_state(
            chunk_points=0,
            documents=0,
            linked=0,
            collection_present=True,
            document_index_dimensions=1024,
            entity_index_dimensions=1024,
        )
        handler, session = make_diagnosis_handler(state)
        diag = await handler.diagnose_source(
            "doc.txt", "declarative", None, "graph_spacy_extraction", 1024,
        )
        assert diag["chunk_points"] == 0
        assert diag["documents"] == 0
        assert diag["duplicate_entities"] == 0
        assert diag["orphan_entities"] == 0
        assert diag["belongs_to_present"] is True
        assert diag["belongs_to_missing"] == 0
        assert session.write_queries == []
        tenant_queries = [
            (q, p) for q, p in session.queries
            if "toLower(trim(e.name))" in q or "NOT (e)<-[:MENTIONS]-()" in q
        ]
        assert len(tenant_queries) == 2
        assert all(p == {"tenant_id": "tenant1"} for _, p in tenant_queries)
        assert all(
            not WRITE_RE.search(q) for q, _ in tenant_queries
        ), tenant_queries

    async def test_diagnose_source_flags():
        state = make_state(
            stored_generation="v2",
            chunk_points=3,
            documents=2,
            linked=1,
            documents_without_embedding=1,
            entities_without_embedding=2,
            mentions_dangling=1,
            related_to_dangling=2,
            similar_to_dangling=3,
            duplicate_entities=1,
            orphan_entities=2,
            collection_present=False,
            document_index_dimensions=2367,
            entity_index_dimensions=None,
        )
        handler, session = make_diagnosis_handler(state, generation="v1")
        diag = await handler.diagnose_source(
            "doc.txt", "declarative", "chat-1", "graph_spacy_extraction", 1024,
        )
        assert diag["chunk_points"] == 3
        assert diag["documents"] == 2
        assert diag["documents_without_embedding"] == 1
        assert diag["entities_without_embedding"] == 2
        assert diag["mentions_dangling"] == 1
        assert diag["related_to_dangling"] == 2
        assert diag["similar_to_dangling"] == 3
        assert diag["duplicate_entities"] == 1
        assert diag["orphan_entities"] == 2
        assert diag["collection_present"] is False
        assert diag["belongs_to_present"] is False
        assert diag["belongs_to_missing"] == 1
        assert diag["document_index_present"] is True
        assert diag["document_index_dimensions"] == 2367
        assert diag["entity_index_present"] is False
        assert diag["entity_index_dimensions"] is None
        assert diag["stored_generation"] == "v2"
        assert diag["handler_generation"] == "v1"
        assert diag["generation_matches"] is False
        assert session.write_queries == []
        source_queries = [params for q, params in session.queries if "source_frag" in params]
        assert source_queries
        assert all(p.get("chat_frag") == '"chat_id": "chat-1"' for p in source_queries)
        tenant_queries = [
            params for q, params in session.queries
            if "toLower(trim(e.name))" in q or "NOT (e)<-[:MENTIONS]-()" in q
        ]
        assert len(tenant_queries) == 2
        assert all(p == {"tenant_id": "tenant1"} for p in tenant_queries)

    async def test_diagnose_agent_context_orphan_query_excludes_provenance_entities():
        # CONCEPT entities carry PROVENANCE edges and no MENTIONS: they are not
        # orphans. Real orphans (no MENTIONS and no PROVENANCE) are still counted.
        state = make_state(orphan_entities=2, provenance_only_entities=3)
        handler, session = make_diagnosis_handler(state)
        context = await handler.diagnose_agent_context("declarative")
        assert context["orphan_entities"] == 2
        orphan_queries = [
            q for q, _ in session.queries if "NOT (e)<-[:MENTIONS]-()" in q
        ]
        assert len(orphan_queries) == 1
        assert "NOT (e)<-[:PROVENANCE]-()" in orphan_queries[0]
        assert session.write_queries == []

        # Only PROVENANCE-linked entities -> zero orphans.
        state2 = make_state(orphan_entities=0, provenance_only_entities=3)
        handler2, session2 = make_diagnosis_handler(state2)
        context2 = await handler2.diagnose_agent_context("declarative")
        assert context2["orphan_entities"] == 0
        assert session2.write_queries == []

    async def test_diagnose_source_fresh_handler_no_epoch_mismatch():
        state = make_state(stored_generation="v2")
        handler, session = make_diagnosis_handler(state, generation=None)
        assert handler._generation is None
        diag = await handler.diagnose_source(
            "doc.txt", "declarative", None, "graph_spacy_extraction", 1024,
        )
        assert diag["stored_generation"] == "v2"
        assert diag["handler_generation"] == "v2"
        assert diag["generation_matches"] is True
        assert session.write_queries == []

        cat = FakeCat(handler, embedder_size=1024)
        source = IngestionSource("tenant1", None, "doc.txt")
        phase_diag = await with_row(
            {}, lambda: phases_mod.GraphSpacyPhase().diagnose(source, cat)
        )
        assert "graph.epoch_mismatch" not in {f.code for f in phase_diag.findings}

    async def test_diagnose_source_missing_indexes():
        state = make_state(document_index_dimensions=None, entity_index_dimensions=None)
        handler, session = make_diagnosis_handler(state)
        diag = await handler.diagnose_source(
            "doc.txt", "declarative", None, "graph_spacy_extraction", 1024,
        )
        assert diag["document_index_present"] is False
        assert diag["document_index_dimensions"] is None
        assert diag["entity_index_present"] is False
        assert diag["entity_index_dimensions"] is None
        assert session.write_queries == []

    # ── todo 10: diagnose_source_points ─────────────────────────────────────
    async def test_diagnose_source_points_clean_and_shape():
        embedder = types.SimpleNamespace(
            max_input_tokens=512,
            _estimate_tokens=lambda text: max(1, len(text) // 3),
        )
        state = make_state(
            collection_embedder_config=("fake", 4),
            points=[
                {
                    "id": "d1", "content": "alpha", "metadata": '{"source": "doc.txt"}',
                    "embedding": [0.1, 0.2, 0.3, 0.4],
                },
                {
                    "id": "d2", "content": "beta", "metadata": '{"source": "doc.txt"}',
                    "embedding": [0.5, 0.6, 0.7, 0.8],
                },
            ],
        )
        handler, session = make_diagnosis_handler(state, embedder=embedder)

        async def forbidden(*args, **kwargs):
            raise AssertionError("get_all_tenant_points must not be called")

        handler.get_all_tenant_points = forbidden
        findings = await handler.diagnose_source_points("declarative", "doc.txt", None)
        assert findings == []
        assert session.write_queries == []
        point_queries = [
            (q, p) for q, p in session.queries if "RETURN d.id AS id, d.content AS content" in q
        ]
        assert len(point_queries) == 1
        _, params = point_queries[0]
        assert params["source_frag"] == '"source": "doc.txt"'
        assert params["image_frag"] == '"image": true'
        assert params["segment_frag"] == '"is_catalogue_card_segment": true'
        assert params["limit"] > 0

    async def test_diagnose_source_points_findings():
        embedder = types.SimpleNamespace(
            max_input_tokens=512,
            _estimate_tokens=lambda text: max(1, len(text) // 3),
        )
        state = make_state(
            collection_embedder_config=("fake", 4),
            points=[
                {
                    "id": "d1", "content": "short", "metadata": '{"source": "doc.txt"}',
                    "embedding": None,
                },
                {
                    "id": "d2", "content": "short", "metadata": '{"source": "doc.txt"}',
                    "embedding": [0.1, 0.2],
                },
                {
                    "id": "d3", "content": "short", "metadata": '{"source": "doc.txt"}',
                    "embedding": [0.0, 0.0, 0.0, 0.0],
                },
                {
                    "id": "d3", "content": "short", "metadata": '{"source": "doc.txt"}',
                    "embedding": [0.1, 0.2, 0.3, 0.4],
                },
                {
                    "id": "d4", "content": "x" * 2000, "metadata": '{"source": "doc.txt"}',
                    "embedding": [0.1, 0.2, 0.3, 0.4],
                },
            ],
        )
        handler, session = make_diagnosis_handler(state, embedder=embedder)
        findings = await handler.diagnose_source_points("declarative", "doc.txt", None)
        by_code = {f["code"]: f for f in findings}
        assert set(by_code) == {
            "embedding.vector_missing",
            "embedding.vector_dim_mismatch",
            "embedding.vector_invalid",
            "embedding.duplicate_point_ids",
            "embedding.chunk_over_budget",
        }
        assert by_code["embedding.vector_missing"]["severity"] == "error"
        assert by_code["embedding.vector_missing"]["count"] == 1
        assert by_code["embedding.vector_dim_mismatch"]["severity"] == "error"
        assert by_code["embedding.vector_dim_mismatch"]["count"] == 1
        assert by_code["embedding.vector_dim_mismatch"]["expected"] == 4
        assert by_code["embedding.vector_invalid"]["severity"] == "error"
        assert by_code["embedding.vector_invalid"]["count"] == 1
        assert by_code["embedding.duplicate_point_ids"]["severity"] == "error"
        assert by_code["embedding.duplicate_point_ids"]["count"] == 1
        assert by_code["embedding.chunk_over_budget"]["severity"] == "warning"
        assert by_code["embedding.chunk_over_budget"]["count"] == 1
        assert "embedding.text_points_count_mismatch" not in by_code
        for finding in findings:
            assert set(finding) >= {"code", "severity", "detail"}
            converted = Finding(**finding)
            assert converted.code == finding["code"]
            assert converted.severity == finding["severity"]
        assert session.write_queries == []

    async def test_diagnose_source_points_uses_system_embedder_budget():
        system_embedder = types.SimpleNamespace(
            max_input_tokens=29491,
            _estimate_tokens=lambda text: 10 if text.startswith("x") else 29492,
        )
        state = make_state(
            collection_embedder_config=("fake", 4),
            points=[
                {
                    "id": "d1", "content": "x" * 2000, "metadata": '{"source": "doc.txt"}',
                    "embedding": [0.1, 0.2, 0.3, 0.4],
                },
            ],
        )
        handler, session = make_diagnosis_handler(state, embedder=None)

        async def fake_system_embedder():
            return system_embedder

        handler._system_embedder = fake_system_embedder
        findings = await handler.diagnose_source_points("declarative", "doc.txt", None)
        assert "embedding.chunk_over_budget" not in {f["code"] for f in findings}
        assert session.write_queries == []

        state["points"] = [
            {
                "id": "d2", "content": "y" * 10, "metadata": '{"source": "doc.txt"}',
                "embedding": [0.1, 0.2, 0.3, 0.4],
            },
        ]
        findings = await handler.diagnose_source_points("declarative", "doc.txt", None)
        by_code = {f["code"]: f for f in findings}
        assert by_code["embedding.chunk_over_budget"]["expected"] == 29491
        assert by_code["embedding.chunk_over_budget"]["count"] == 1
        assert session.write_queries == []

    async def test_diagnose_source_points_fallback_without_embedder():
        state = make_state(
            collection_embedder_config=("fake", 4),
            points=[
                {
                    "id": "d1", "content": "x" * 2000, "metadata": '{"source": "doc.txt"}',
                    "embedding": [0.1, 0.2, 0.3, 0.4],
                },
            ],
        )
        handler, session = make_diagnosis_handler(state, embedder=None)
        previous = os.environ.get("CAT_INGESTION_SPLIT_OVERSIZED")
        os.environ["CAT_INGESTION_SPLIT_OVERSIZED"] = "true"
        try:
            findings = await handler.diagnose_source_points("declarative", "doc.txt", None)
        finally:
            if previous is None:
                os.environ.pop("CAT_INGESTION_SPLIT_OVERSIZED", None)
            else:
                os.environ["CAT_INGESTION_SPLIT_OVERSIZED"] = previous
        by_code = {f["code"]: f for f in findings}
        assert by_code["embedding.chunk_over_budget"]["expected"] == 512
        assert by_code["embedding.chunk_over_budget"]["count"] == 1
        assert session.write_queries == []

    async def test_diagnose_source_points_missing_points():
        state = make_state(collection_embedder_config=("fake", 4), points=[])
        handler, session = make_diagnosis_handler(state)
        findings = await handler.diagnose_source_points("declarative", "doc.txt", None)
        assert len(findings) == 1
        assert findings[0]["code"] == "embedding.points_missing"
        assert findings[0]["severity"] == "error"
        assert "doc.txt" in findings[0]["detail"]
        assert session.write_queries == []

    async def test_diagnose_source_points_expected_size_fallback():
        state = make_state(
            collection_embedder_config=None,
            document_index_dimensions=4,
            points=[
                {
                    "id": "d1", "content": "short", "metadata": '{"source": "doc.txt"}',
                    "embedding": [0.1, 0.2],
                },
            ],
        )
        handler, session = make_diagnosis_handler(state)
        findings = await handler.diagnose_source_points("declarative", "doc.txt", None)
        by_code = {f["code"]: f for f in findings}
        assert "embedding.vector_dim_mismatch" in by_code
        assert by_code["embedding.vector_dim_mismatch"]["expected"] == 4
        assert session.write_queries == []

    # ── todo 11: phase diagnose maps ────────────────────────────────────────
    async def test_phase_diagnose_inactive_backend():
        source = IngestionSource("tenant1", None, "doc.txt")
        cat = types.SimpleNamespace(vector_memory_handler=object())
        for phase_class in (phases_mod.GraphSpacyPhase, phases_mod.GraphConceptPhase):
            diag = await phase_class().diagnose(source, cat)
            assert diag.status == "skipped", diag
            assert diag.reason == phases_mod._INACTIVE, diag
            assert diag.findings == ()

    async def test_phase_diagnose_crashed():
        handler = gf.make_handler(handler_mod, "tenant1", enable_entity_extraction=False)

        async def boom(*args, **kwargs):
            raise RuntimeError("boom")

        handler.diagnose_source = boom
        handler.diagnose_agent_context = fake_context(handler)
        cat = FakeCat(handler, embedder_size=4)
        source = IngestionSource("tenant1", None, "doc.txt")
        for phase_class in (phases_mod.GraphSpacyPhase, phases_mod.GraphConceptPhase):
            diag = await phase_class().diagnose(source, cat)
            assert diag.status == "failed", diag
            assert len(diag.findings) == 1
            finding = diag.findings[0]
            assert finding.code == "diagnostic.crashed"
            assert finding.severity == "error"
            assert "boom" in finding.detail

    async def test_spacy_phase_diagnose_maps_shared_codes():
        handler = gf.make_handler(handler_mod, "tenant1", enable_entity_extraction=False)
        calls = []
        data = make_spacy_data(
            chunk_points=3,
            documents=2,
            documents_without_embedding=1,
            entities_without_embedding=2,
            mentions_dangling=1,
            related_to_dangling=2,
            similar_to_dangling=3,
            collection_present=False,
            belongs_to_present=False,
            belongs_to_missing=1,
            document_index_present=True,
            document_index_dimensions=2367,
            entity_index_present=False,
            entity_index_dimensions=None,
            stored_generation="v2",
            handler_generation="v1",
            generation_matches=False,
        )

        async def fake_diagnose(*args, **kwargs):
            calls.append(args)
            return data

        handler.diagnose_source = fake_diagnose
        handler.diagnose_agent_context = fake_context(handler)

        async def forbidden(*args, **kwargs):
            raise AssertionError("process/delete must not be called by diagnose")

        handler.run_spacy_extraction_phase = forbidden
        handler.run_llm_extraction_phase = forbidden
        handler.purge_source_graph_artifacts = forbidden
        cat = FakeCat(handler, embedder_size=4)
        source = IngestionSource("tenant1", None, "doc.txt")
        row = {
            "completed_phases": {
                phases_mod.GRAPH_SPACY_PHASE: {
                    "warnings": [{"code": "empty-extraction", "message": "no entities"}],
                },
                phases_mod.GRAPH_LLM_PHASE: {
                    "warnings": [{"code": "empty_extraction", "message": "no concepts"}],
                },
            },
        }
        diag = await with_row(row, lambda: phases_mod.GraphSpacyPhase().diagnose(source, cat))
        assert diag.status == "findings", diag
        by_code = {f.code: f for f in diag.findings}
        assert set(by_code) == {
            "graph.empty_extraction",
            "graph.document_missing",
            "graph.document_count_mismatch",
            "graph.document_embedding_missing",
            "graph.entity_embedding_missing",
            "graph.mentions_dangling",
            "graph.index_missing",
            "graph.index_dim_mismatch",
            "graph.epoch_mismatch",
            "graph.collection_missing",
        }
        assert by_code["graph.empty_extraction"].severity == "warning"
        assert by_code["graph.empty_extraction"].detail == "no entities"
        assert by_code["graph.document_missing"].severity == "error"
        assert by_code["graph.document_missing"].count == 1
        assert by_code["graph.document_missing"].expected == 3
        assert by_code["graph.document_count_mismatch"].severity == "warning"
        assert by_code["graph.document_count_mismatch"].count == 2
        assert by_code["graph.document_count_mismatch"].expected == 3
        assert by_code["graph.document_embedding_missing"].severity == "error"
        assert by_code["graph.document_embedding_missing"].count == 1
        assert by_code["graph.document_embedding_missing"].expected == 2
        assert by_code["graph.entity_embedding_missing"].severity == "error"
        assert by_code["graph.entity_embedding_missing"].count == 2
        assert by_code["graph.mentions_dangling"].severity == "error"
        assert by_code["graph.mentions_dangling"].count == 1
        assert by_code["graph.index_missing"].severity == "error"
        assert by_code["graph.index_missing"].count == 1
        assert by_code["graph.index_dim_mismatch"].severity == "error"
        assert by_code["graph.index_dim_mismatch"].count == 1
        assert by_code["graph.index_dim_mismatch"].expected == 4
        assert by_code["graph.epoch_mismatch"].severity == "error"
        assert by_code["graph.collection_missing"].severity == "error"
        assert by_code["graph.collection_missing"].count == 1
        assert "graph.relation_dangling" not in by_code
        assert calls == [("doc.txt", "declarative", None, phases_mod.GRAPH_SPACY_PHASE, 4)], calls

    async def test_spacy_phase_ignores_other_diary_and_relation_dangling():
        handler = gf.make_handler(handler_mod, "tenant1", enable_entity_extraction=False)
        data = make_spacy_data(related_to_dangling=2, similar_to_dangling=3)

        async def fake_diagnose(*args, **kwargs):
            return data

        handler.diagnose_source = fake_diagnose
        handler.diagnose_agent_context = fake_context(handler)
        cat = FakeCat(handler, embedder_size=4)
        source = IngestionSource("tenant1", None, "doc.txt")
        row = {
            "completed_phases": {
                phases_mod.GRAPH_LLM_PHASE: {
                    "warnings": [{"code": "empty_extraction", "message": "no concepts"}],
                },
            },
        }
        diag = await with_row(row, lambda: phases_mod.GraphSpacyPhase().diagnose(source, cat))
        assert diag.status == "ok", diag
        assert diag.findings == ()

    async def test_spacy_phase_maps_duplicate_and_orphan_entities():
        handler = gf.make_handler(handler_mod, "tenant1", enable_entity_extraction=False)
        data = make_spacy_data(duplicate_entities=1, orphan_entities=2)

        async def fake_diagnose(*args, **kwargs):
            return data

        handler.diagnose_source = fake_diagnose
        handler.diagnose_agent_context = fake_context(handler)
        cat = FakeCat(handler, embedder_size=4)
        source = IngestionSource("tenant1", None, "doc.txt")
        diag = await with_row({}, lambda: phases_mod.GraphSpacyPhase().diagnose(source, cat))
        assert diag.status == "findings", diag
        by_code = {f.code: f for f in diag.findings}
        assert set(by_code) == {"graph.duplicate_entities", "graph.orphan_entity"}
        assert by_code["graph.duplicate_entities"].severity == "warning"
        assert by_code["graph.duplicate_entities"].count == 1
        assert by_code["graph.orphan_entity"].severity == "warning"
        assert by_code["graph.orphan_entity"].count == 2

    async def test_spacy_phase_empty_graph_is_ok():
        handler = gf.make_handler(handler_mod, "tenant1", enable_entity_extraction=False)
        data = make_spacy_data(
            chunk_points=0,
            documents=0,
            documents_without_embedding=0,
            entities_without_embedding=0,
            mentions_dangling=0,
            related_to_dangling=0,
            similar_to_dangling=0,
            duplicate_entities=0,
            orphan_entities=0,
            belongs_to_missing=0,
        )

        async def fake_diagnose(*args, **kwargs):
            return data

        handler.diagnose_source = fake_diagnose
        handler.diagnose_agent_context = fake_context(handler)
        cat = FakeCat(handler, embedder_size=4)
        source = IngestionSource("tenant1", None, "doc.txt")
        diag = await with_row({}, lambda: phases_mod.GraphSpacyPhase().diagnose(source, cat))
        assert diag.status == "ok", diag
        assert diag.findings == ()

    async def test_concept_phase_diagnose_maps_own_codes():
        handler = gf.make_handler(handler_mod, "tenant1", enable_entity_extraction=False)
        calls = []
        data = make_spacy_data(
            chunk_points=3,
            documents=2,
            documents_without_embedding=1,
            entities_without_embedding=2,
            mentions_dangling=1,
            related_to_dangling=2,
            similar_to_dangling=3,
            collection_present=False,
            belongs_to_present=False,
            belongs_to_missing=1,
            document_index_present=False,
            entity_index_present=False,
            document_index_dimensions=None,
            entity_index_dimensions=None,
            stored_generation="v2",
            handler_generation="v1",
            generation_matches=False,
        )

        async def fake_diagnose(*args, **kwargs):
            calls.append(args)
            return data

        handler.diagnose_source = fake_diagnose
        handler.diagnose_agent_context = fake_context(handler)

        async def forbidden(*args, **kwargs):
            raise AssertionError("process/delete must not be called by diagnose")

        handler.run_spacy_extraction_phase = forbidden
        handler.run_llm_extraction_phase = forbidden
        handler.purge_source_graph_artifacts = forbidden
        cat = FakeCat(handler, embedder_size=4)
        source = IngestionSource("tenant1", "chat-1", "doc.txt")
        row = {
            "completed_phases": {
                phases_mod.GRAPH_SPACY_PHASE: {
                    "warnings": [{"code": "empty_extraction", "message": "no entities"}],
                },
                phases_mod.GRAPH_LLM_PHASE: {
                    "warnings": [{"code": "empty_extraction", "detail": "no concepts"}],
                },
            },
        }
        diag = await with_row(row, lambda: phases_mod.GraphConceptPhase().diagnose(source, cat))
        assert diag.status == "findings", diag
        by_code = {f.code: f for f in diag.findings}
        assert set(by_code) == {"graph.empty_extraction", "graph.relation_dangling"}
        assert by_code["graph.empty_extraction"].severity == "warning"
        assert by_code["graph.empty_extraction"].detail == "no concepts"
        assert by_code["graph.relation_dangling"].severity == "error"
        assert by_code["graph.relation_dangling"].count == 5
        assert calls == [("doc.txt", "episodic", "chat-1", phases_mod.GRAPH_LLM_PHASE, 4)], calls

    async def test_concept_phase_ignores_shared_codes_and_other_diary():
        handler = gf.make_handler(handler_mod, "tenant1", enable_entity_extraction=False)
        data = make_spacy_data(
            chunk_points=3,
            documents=2,
            documents_without_embedding=1,
            entities_without_embedding=2,
            mentions_dangling=1,
            collection_present=False,
            belongs_to_present=False,
            belongs_to_missing=1,
            document_index_present=False,
            entity_index_present=False,
            document_index_dimensions=None,
            entity_index_dimensions=None,
            stored_generation="v2",
            handler_generation="v1",
            generation_matches=False,
        )

        async def fake_diagnose(*args, **kwargs):
            return data

        handler.diagnose_source = fake_diagnose
        handler.diagnose_agent_context = fake_context(handler)
        cat = FakeCat(handler, embedder_size=4)
        source = IngestionSource("tenant1", None, "doc.txt")
        row = {
            "completed_phases": {
                phases_mod.GRAPH_SPACY_PHASE: {
                    "warnings": [{"code": "empty_extraction", "message": "no entities"}],
                },
            },
        }
        diag = await with_row(row, lambda: phases_mod.GraphConceptPhase().diagnose(source, cat))
        assert diag.status == "ok", diag
        assert diag.findings == ()

    # ── tenant-wide hoisting and context cache ──────────────────────────────
    async def test_tenant_wide_queries_run_once_across_sources():
        state = make_state()
        handler, session = make_diagnosis_handler(state)
        context = await handler.diagnose_agent_context("declarative")
        for index in range(3):
            diag = await handler.diagnose_source(
                f"doc{index}.txt", "declarative", None, "graph_spacy_extraction", 1024,
                context=context,
            )
            assert diag["duplicate_entities"] == 0
            assert diag["orphan_entities"] == 0

        def count(fragment):
            return sum(1 for q, _ in session.queries if fragment in q)

        assert count("toLower(trim(e.name))") == 1
        assert count("NOT (e)<-[:MENTIONS]-()") == 1
        assert count("SHOW INDEXES") == 2  # document + entity index
        assert count("RETURN count(c) > 0 AS present") == 1
        assert count("RETURN e.generation AS gen") == 1
        assert session.write_queries == []

    async def test_diagnose_agent_context_cache_invalidates_on_generation_change():
        state = make_state(stored_generation="v1")
        handler, session = make_diagnosis_handler(state)
        first = await handler.diagnose_agent_context("declarative")
        second = await handler.diagnose_agent_context("declarative")
        assert first["stored_generation"] == "v1"
        assert second["stored_generation"] == "v1"

        def count(fragment):
            return sum(1 for q, _ in session.queries if fragment in q)

        assert count("toLower(trim(e.name))") == 1
        state["stored_generation"] = "v2"
        third = await handler.diagnose_agent_context("declarative")
        assert third["stored_generation"] == "v2"
        assert count("toLower(trim(e.name))") == 2
        assert count("RETURN e.generation AS gen") == 3
        assert session.write_queries == []

    async def test_spacy_phase_emits_tenant_wide_findings_once():
        state = make_state(
            stored_generation="v2",
            duplicate_entities=1,
            orphan_entities=2,
            document_index_dimensions=None,
            entity_index_dimensions=None,
            collection_present=False,
        )
        handler, session = make_diagnosis_handler(state, generation="v1")
        phase = phases_mod.GraphSpacyPhase()
        cat = FakeCat(handler, embedder_size=4)
        source1 = IngestionSource("tenant1", None, "doc1.txt")
        source2 = IngestionSource("tenant1", None, "doc2.txt")
        diag1 = await with_row({}, lambda: phase.diagnose(source1, cat))
        diag2 = await with_row({}, lambda: phase.diagnose(source2, cat))
        tenant_codes = {
            "graph.duplicate_entities",
            "graph.orphan_entity",
            "graph.index_missing",
            "graph.epoch_mismatch",
            "graph.collection_missing",
        }
        codes1 = {f.code for f in diag1.findings}
        codes2 = {f.code for f in diag2.findings}
        assert tenant_codes <= codes1, codes1
        assert not (tenant_codes & codes2), codes2

        def count(fragment):
            return sum(1 for q, _ in session.queries if fragment in q)

        assert count("toLower(trim(e.name))") == 1
        assert count("NOT (e)<-[:MENTIONS]-()") == 1
        assert count("SHOW INDEXES") == 2
        assert count("RETURN count(c) > 0 AS present") == 1
        assert session.write_queries == []

    async def test_diagnose_source_result_is_reused_across_phases():
        state = make_state()
        handler, session = make_diagnosis_handler(state)
        context = await handler.diagnose_agent_context("declarative")
        first = await handler.diagnose_source(
            "doc.txt", "declarative", None, "graph_spacy_extraction", 1024,
            context=context,
        )
        source_queries_after_first = sum(
            1 for _q, p in session.queries if "source_frag" in p
        )
        second = await handler.diagnose_source(
            "doc.txt", "declarative", None, "graph_llm_extraction", 512,
            context=context,
        )
        source_queries_after_second = sum(
            1 for _q, p in session.queries if "source_frag" in p
        )
        assert source_queries_after_first > 0
        assert source_queries_after_second == source_queries_after_first
        assert second["phase_id"] == "graph_llm_extraction"
        assert second["embedder_size"] == 512
        assert second["documents"] == first["documents"]
        refreshed = await handler.diagnose_source(
            "doc.txt", "declarative", None, "graph_llm_extraction", 512,
            context=context, refresh=True,
        )
        source_queries_after_refresh = sum(
            1 for _q, p in session.queries if "source_frag" in p
        )
        assert source_queries_after_refresh == source_queries_after_first * 2
        assert refreshed["documents"] == first["documents"]
        assert session.write_queries == []

    # ── write detector red/green proof ──────────────────────────────────────
    async def test_write_detector_rejects_writes():
        session = DiagnosisSession(make_state())
        await session.run(
            "MATCH (e:Epoch {tenant_id: $tenant_id}) RETURN e.generation AS gen",
            tenant_id="t",
        )
        assert session.write_queries == []
        for label, query in WRITE_SAMPLES:
            try:
                await session.run(query, tenant_id="t")
            except AssertionError as exc:
                assert "write query detected" in str(exc), (label, exc)
            else:
                raise AssertionError(f"write detector did not reject {label}: {query}")
        assert len(session.write_queries) == len(WRITE_SAMPLES)

    TESTS = [
        v for k, v in dict(globals()).items()
        if k.startswith("test_") and asyncio.iscoroutinefunction(v)
    ]

    async def run_all():
        failed = 0
        for test in TESTS:
            try:
                await test()
                print(f"PASS {test.__name__}")
            except Exception:  # noqa: BLE001 - report every failure
                failed += 1
                print(f"FAIL {test.__name__}")
                traceback.print_exc()
        print(f"\ntest_graph_diagnosis: {len(TESTS) - failed}/{len(TESTS)} passed")
        return failed

    async def red_proof():
        session = DiagnosisSession(make_state())
        await session.run(
            "MATCH (e:Epoch {tenant_id: $tenant_id}) RETURN e.generation AS gen",
            tenant_id="t",
        )
        print("ok: read query accepted")
        for label, query in WRITE_SAMPLES:
            try:
                await session.run(query, tenant_id="t")
            except AssertionError as exc:
                print(f"ok: write detector rejected {label}: {exc}")
            else:
                raise AssertionError(f"write detector did not reject {label}: {query}")
        return 0

    if "--red-proof" in sys.argv:
        sys.exit(asyncio.run(red_proof()))
    sys.exit(1 if asyncio.run(run_all()) else 0)
