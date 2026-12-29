"""Document metadata compaction and single derived-graph finalization (fix 1 + fix 2).

Standalone, import-safe harness (the host imports every ``.py`` under the plugin): the ENTIRE body lives inside
``if __name__ == "__main__":`` so importing this file executes nothing. It stubs the external services the plugin
imports (no real Cat/Neo4j/spaCy is loaded) and drives the REAL ``GraphRAGHandler`` against an in-memory graph at
the Neo4j session boundary.

What is verified:

- fix 1 — the Neo4j Document row JSON drops ONLY ``source_chunks`` (the full source element list, already summarized
  by ``page_start``/``page_end`` and kept in the chunks artifact), preserving every other key and never mutating the
  caller's dict; both Document write paths (``add_point_to_tenant`` and ``add_points_to_tenant``) store the compact
  metadata; ``retrieve_tenant_points``/``_stored_metadata`` read it back with the page keys intact;
- fix 2 — the ingestion route (``_ROUTE_PHASE``) never builds the derived graph per batch; ``finalize_source_graph``
  builds it once from the store index (empty ``stored_points``) and the result equals the old per-call build on a
  multi-batch fixture; the outside routes (``_ROUTE_JOB``, ``_ROUTE_RESUME``, ``_ROUTE_SIMILARITY``) keep their
  per-call behavior; a source with a fake store index and empty stored_points builds the graph via finalize; a
  source with no index rows returns cleanly; a finalizer failure propagates.

Run as a plain script:

    python tests/test_document_metadata_finalize.py [--manual-qa] [--adversarial]
"""

if __name__ == "__main__":
    import argparse
    import asyncio
    import importlib
    import importlib.util
    import json
    import os
    import sys
    import traceback
    import types

    TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
    REPO_ROOT = os.path.dirname(TESTS_DIR)

    def _load_kg_harness():
        """Reuse the import-safe stub set from the sibling standalone test."""
        path = os.path.join(TESTS_DIR, "test_kg_master_switch.py")
        spec = importlib.util.spec_from_file_location("_kg_stub_harness_meta", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module._install_stubs()
        return module

    _load_kg_harness()

    _pkg = types.ModuleType("catgraphrag_metafinalize")
    _pkg.__path__ = [REPO_ROOT]
    sys.modules["catgraphrag_metafinalize"] = _pkg
    graphrag_handler = importlib.import_module("catgraphrag_metafinalize.graphrag_handler")
    from cat.db.cruds import ingestions as crud_ingestions
    from cat.services.memory.models import PointStruct, VectorMemoryType

    DECLARATIVE = str(VectorMemoryType.DECLARATIVE)
    EPISODIC = str(VectorMemoryType.EPISODIC)
    AGENT = "agent_meta"

    # ── in-memory graph at the Neo4j session boundary ────────────────────────

    class FakeGraph:
        def __init__(self):
            self.collections = set()  # (tenant_id, collection_name)
            self.docs = {}  # id -> {"id", "tenant_id", "collection", "content", "metadata", "vector"}
            self.sourcefiles = set()  # (tenant_id, key)
            self.part_of = set()  # (doc_id, key)
            self.next_edges = set()  # (curr, next)
            self.labels = {}  # doc_id -> set(labels)
            self.child_of = set()  # (child, parent)
            self.has_summary = set()  # (key, card_id)
            self.document_writes = []  # rows per Document CREATE call
            self.embedding_writes = []  # rows per embedding SET call
            self.after_outside_routes = []  # (collection, routes)
            self.queries = []  # (query, params)

        def matching_docs(self, tenant, collection, params):
            fragments = [v for k, v in params.items() if k.startswith("meta_")]
            if "source_fragment" in params:
                fragments.append(params["source_fragment"])
            if "chat_fragment" in params:
                fragments.append(params["chat_fragment"])
            out = []
            for doc in self.docs.values():
                if doc["tenant_id"] != tenant:
                    continue
                if collection is not None and doc["collection"] != collection:
                    continue
                meta_json = json.dumps(doc["metadata"])
                if all(frag in meta_json for frag in fragments):
                    out.append(doc)
            return out

    class _Result:
        def __init__(self, records=()):
            self._records = list(records)

        def __aiter__(self):
            return self._iter()

        async def _iter(self):
            for record in self._records:
                yield record

        async def data(self):
            return list(self._records)

        async def single(self):
            return self._records[0] if self._records else None

        async def consume(self):
            return None

    class _Session:
        def __init__(self, graph):
            self.graph = graph

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def run(self, query, **params):
            return self._dispatch(query, params)

        def _dispatch(self, query, params):
            g = self.graph
            g.queries.append((query, params))
            q = query
            tenant = params.get("tenant_id")

            # ── Document CREATE (UNWIND batch or legacy per-point) ───────────
            if "CREATE (d:Document" in q:
                if "UNWIND $rows AS row" in q:
                    rows = params["rows"]
                    g.document_writes.append(len(rows))
                    if (tenant, params["collection_name"]) not in g.collections:
                        return _Result()
                    created = []
                    for row in rows:
                        g.docs[row["id"]] = {
                            "id": row["id"],
                            "tenant_id": tenant,
                            "collection": params["collection_name"],
                            "content": row["content"],
                            "metadata": json.loads(row["metadata"]),
                            "vector": None,
                        }
                        created.append({"id": row["id"]})
                    return _Result(created)
                g.document_writes.append(1)
                if (tenant, params["collection_name"]) not in g.collections:
                    return _Result()
                g.docs[params["id"]] = {
                    "id": params["id"],
                    "tenant_id": tenant,
                    "collection": params["collection_name"],
                    "content": params["content"],
                    "metadata": json.loads(params["metadata"]),
                    "vector": None,
                }
                return _Result([{"id": params["id"]}])

            # ── conditional embedding SET (UNWIND batch or legacy per-point) ─
            if "SET d." in q and ("row.embedding" in q or "$embedding" in q):
                if "UNWIND $rows AS row" in q:
                    rows = params["rows"]
                    g.embedding_writes.append(len(rows))
                    for row in rows:
                        doc = g.docs.get(row["id"])
                        if doc is not None and doc["tenant_id"] == tenant:
                            doc["vector"] = row["embedding"]
                    return _Result()
                g.embedding_writes.append(1)
                doc = g.docs.get(params["id"])
                if doc is not None and doc["tenant_id"] == tenant:
                    doc["vector"] = params["embedding"]
                return _Result()

            # ── create_derived_graph_for_source: the source's ordered index ──
            if (
                "RETURN d.id AS id, d.metadata AS metadata" in q
                and "ORDER BY d.id" in q
                and "SKIP $skip" not in q
            ):
                rows = g.matching_docs(tenant, params.get("collection_name"), params)
                rows.sort(key=lambda d: d["id"])
                return _Result([
                    {"id": doc["id"], "metadata": json.dumps(doc["metadata"])} for doc in rows
                ])

            # ── derived graph writes (idempotent MERGEs) ─────────────────────
            if "MERGE (sf:SourceFile" in q:
                g.sourcefiles.add((tenant, params["key"]))
                return _Result()
            if "MERGE (d)-[:PART_OF]->(sf)" in q:
                for pid in params["point_ids"]:
                    if pid in g.docs:
                        g.part_of.add((pid, params["key"]))
                return _Result()
            if "MERGE (a)-[:NEXT]->(b)" in q:
                for pair in params["pairs"]:
                    if pair["curr"] in g.docs and pair["next"] in g.docs:
                        g.next_edges.add((pair["curr"], pair["next"]))
                return _Result()
            if "SET d:Section" in q:
                for pid in params["ids"]:
                    if pid in g.docs:
                        g.labels.setdefault(pid, set()).add("Section")
                return _Result()
            if "SET d:Paragraph" in q:
                for pid in params["ids"]:
                    if pid in g.docs:
                        g.labels.setdefault(pid, set()).add("Paragraph")
                return _Result()
            if "SET d:FormulaChunk" in q:
                for pid in params["ids"]:
                    if pid in g.docs:
                        g.labels.setdefault(pid, set()).add("FormulaChunk")
                return _Result()
            if "MERGE (child)-[:CHILD_OF]->(parent)" in q:
                for pair in params["pairs"]:
                    if pair["child"] in g.docs and pair["parent"] in g.docs:
                        g.child_of.add((pair["child"], pair["parent"]))
                return _Result()
            if "MERGE (sf)-[:HAS_SUMMARY]->(card)" in q:
                if params["card_id"] in g.docs:
                    g.has_summary.add((params["key"], params["card_id"]))
                return _Result()

            raise AssertionError(f"Unhandled query in fake session:\n{q}\nparams={params}")

    # ── handler with the storage boundary replaced by the fake graph ─────────

    def make_handler(graph, agent=AGENT):
        handler = graphrag_handler.GraphRAGHandler(
            neo4j_uri="bolt://fake",
            neo4j_user="u",
            neo4j_password="p",
            enable_entity_extraction=True,
            enable_concept_relations=False,
        )
        handler.agent_id = agent
        handler._generation = "v1"
        handler._names = handler._versioned_names("v1", agent)
        handler._get_session = lambda: _Session(graph)

        async def noop(*args, **kwargs):
            return None

        async def read_generation(*args, **kwargs):
            return "v1"

        async def after_outside(collection_name, routes):
            graph.after_outside_routes.append((collection_name, dict(routes)))

        async def run_cached(key, generation, params):
            if key == "retrieve_tenant_points":
                return [
                    {
                        "id": d,
                        "content": graph.docs[d]["content"],
                        "metadata": json.dumps(graph.docs[d]["metadata"]),
                        "embedding": graph.docs[d]["vector"],
                    }
                    for d in params["ids"]
                    if d in graph.docs
                ]
            raise AssertionError(f"unexpected cached query {key}")

        handler._ensure_connected = noop
        handler._read_generation = read_generation
        handler._rebuild_for_generation = lambda gen, tenant_id=None: None
        handler._ensure_current_embedder = noop
        handler._after_outside_writes = after_outside
        handler._run_cached = run_cached
        return handler

    # ── fixtures / helpers ───────────────────────────────────────────────────

    def set_status(row):
        async def get_status(agent_id, chat_id, source):
            return row

        crud_ingestions.get_status = get_status

    INGESTION_ROW = {"status": "processing", "phase": "embedding"}

    def make_points(source, texts, chat_id=None, card=True, start_index=True, chunk_levels=None,
                    parent_ids=None, formulas=None, source_chunks=None):
        meta_base = {"source": source} | ({"chat_id": chat_id} if chat_id else {})
        points = []
        for i, text in enumerate(texts):
            meta = dict(meta_base) | {"chunk_index": i}
            if start_index:
                meta["start_index"] = i * 100
            if chunk_levels and i < len(chunk_levels) and chunk_levels[i]:
                meta["chunk_level"] = chunk_levels[i]
            if parent_ids and i < len(parent_ids) and parent_ids[i]:
                meta["parent_id"] = parent_ids[i]
            if formulas and i < len(formulas) and formulas[i]:
                meta["has_formula"] = True
            if source_chunks is not None:
                meta["source_chunks"] = source_chunks
            points.append(PointStruct(
                id=f"{source}-{chat_id or 'kb'}-{i}",
                payload={"page_content": text, "metadata": meta},
                vector=[1.0, float(i + 1)],
            ))
        if card:
            card_meta = dict(meta_base) | {"is_catalogue_card": True, "chunk_index": len(texts)}
            if source_chunks is not None:
                card_meta["source_chunks"] = source_chunks
            points.append(PointStruct(
                id=f"{source}-{chat_id or 'kb'}-card",
                payload={"page_content": "# CATALOGUE CARD\nTitle: x", "metadata": card_meta},
                vector=[1.0, 99.0],
            ))
        return points

    def canonical_dump(graph, source, collection, chat_id=None, tenant=AGENT):
        ids = {
            d for d, doc in graph.docs.items()
            if doc["tenant_id"] == tenant and doc["collection"] == collection
            and doc["metadata"].get("source") == source
            and doc["metadata"].get("chat_id") == chat_id
        }
        key = graphrag_handler.provenance_key(source, chat_id)
        return {
            "docs": {
                d: {
                    "content": graph.docs[d]["content"],
                    "metadata": graph.docs[d]["metadata"],
                    "vector": graph.docs[d]["vector"],
                }
                for d in sorted(ids)
            },
            "sourcefiles": sorted(k for t, k in graph.sourcefiles if t == tenant and k == key),
            "part_of": sorted((d, k) for d, k in graph.part_of if d in ids and k == key),
            "next": sorted((a, b) for a, b in graph.next_edges if a in ids and b in ids),
            "labels": {
                d: sorted(graph.labels.get(d, set()))
                for d in sorted(ids) if graph.labels.get(d)
            },
            "child_of": sorted((c, p) for c, p in graph.child_of if c in ids and p in ids),
            "has_summary": sorted((k, c) for k, c in graph.has_summary if k == key and c in ids),
        }

    # ── fix 1: metadata compaction ───────────────────────────────────────────

    async def test_document_metadata_drops_only_source_chunks():
        meta = {
            "source": "book.md", "chat_id": "c1", "chunk_index": 3, "start_index": 300,
            "chunk_level": "paragraph", "parent_id": "p0", "has_formula": True, "formula_count": 2,
            "oversized_formula": False, "page_start": 10, "page_end": 12, "page": 11,
            "page_number": 11, "slide": 4, "hash": "abc", "when": "2026-01-01",
            "is_catalogue_card": False,
            "source_chunks": [{"text": "x" * 1000, "metadata": {"source": "book.md"}}],
        }
        compact = graphrag_handler._document_metadata(meta)
        assert "source_chunks" not in compact
        assert compact == {k: v for k, v in meta.items() if k != "source_chunks"}
        assert "source_chunks" in meta, "the caller's dict was mutated"
        assert compact is not meta
        # shallow copy: nested values are the same objects
        nested = {"a": 1}
        assert graphrag_handler._document_metadata({"source_chunks": [], "nested": nested})["nested"] is nested
        # metadata without source_chunks is unchanged
        plain = {"source": "a.pdf", "chunk_index": 0, "page_start": 1, "page_end": 1}
        assert graphrag_handler._document_metadata(plain) == plain
        assert graphrag_handler._document_metadata(None) == {}
        assert graphrag_handler._document_metadata({}) == {}
        print("PASS test_document_metadata_drops_only_source_chunks")

    async def test_document_metadata_strips_source_chunks_keeps_page_range():
        """LS-f regression: stored Document metadata drops source_chunks and keeps the page range."""
        meta = {
            "source": "book.pdf", "chat_id": "c1", "chunk_index": 2, "start_index": 200,
            "page_start": 4, "page_end": 6, "page": 5, "page_number": 5, "slide": 2,
            "hash": "abc", "has_formula": True, "is_catalogue_card": False,
            "source_chunks": [
                {"text": "x" * 1000, "metadata": {"source": "book.pdf", "page_start": 4, "page_end": 6}},
            ],
        }
        compact = graphrag_handler._document_metadata(meta)
        assert "source_chunks" not in compact
        assert compact["page_start"] == 4 and compact["page_end"] == 6
        assert compact["page"] == 5 and compact["page_number"] == 5 and compact["slide"] == 2
        assert compact == {k: v for k, v in meta.items() if k != "source_chunks"}
        assert "source_chunks" in meta, "the caller's dict was mutated"
        print("PASS test_document_metadata_strips_source_chunks_keeps_page_range")

    async def test_add_points_to_tenant_stores_compact_metadata_and_keeps_in_memory_metadata():
        graph = FakeGraph()
        graph.collections.add((AGENT, DECLARATIVE))
        handler = make_handler(graph)
        set_status(INGESTION_ROW)
        big = [{"text": "x" * 1000, "metadata": {"source": "book.md"}}]
        points = make_points("book.md", ["Alice met Bob", "Carol saw Dave"], source_chunks=big)
        captured = []
        real_write = handler._write_document_rows

        async def spy_write(collection_name, rows):
            captured.extend(rows)
            return await real_write(collection_name, rows)

        handler._write_document_rows = spy_write
        await handler.add_points_to_tenant(DECLARATIVE, points)

        assert captured, "no rows reached _write_document_rows"
        for row in captured:
            stored = json.loads(row["metadata"])
            assert "source_chunks" not in stored, stored
            assert stored["source"] == "book.md"
            assert "chunk_index" in stored
            assert row["metadata_dict"].get("source_chunks") == big, (
                "the in-memory metadata lost source_chunks"
            )
        for doc in graph.docs.values():
            assert "source_chunks" not in doc["metadata"]
            assert doc["metadata"]["source"] == "book.md"
            assert "chunk_index" in doc["metadata"]
        assert points[0].payload["metadata"]["source_chunks"] == big, "the caller's point metadata was mutated"
        print("PASS test_add_points_to_tenant_stores_compact_metadata_and_keeps_in_memory_metadata")

    async def test_add_point_to_tenant_stores_compact_metadata():
        graph = FakeGraph()
        graph.collections.add((AGENT, DECLARATIVE))
        handler = make_handler(graph)
        set_status(INGESTION_ROW)
        big = [{"text": "x" * 1000}]
        meta = {
            "source": "book.md", "chunk_index": 0, "page_start": 1, "page_end": 2, "hash": "h",
            "source_chunks": big,
        }
        result = await handler.add_point_to_tenant(
            DECLARATIVE, "Alice met Bob", [1.0, 2.0], meta, "p1",
        )
        assert result is not None
        stored = graph.docs["p1"]["metadata"]
        assert "source_chunks" not in stored
        assert stored == {k: v for k, v in meta.items() if k != "source_chunks"}
        assert meta["source_chunks"] == big, "the caller's metadata was mutated"
        assert result.payload["metadata"] is meta, "the returned point must keep the caller's metadata"
        print("PASS test_add_point_to_tenant_stores_compact_metadata")

    async def test_retrieve_tenant_points_reads_back_compact_metadata_with_page_keys():
        graph = FakeGraph()
        graph.collections.add((AGENT, DECLARATIVE))
        handler = make_handler(graph)
        set_status(INGESTION_ROW)
        meta = {
            "source": "book.md", "chunk_index": 0, "page_start": 10, "page_end": 12,
            "hash": "h", "has_formula": True, "source_chunks": [{"text": "x" * 1000}],
        }
        await handler.add_point_to_tenant(DECLARATIVE, "Alice met Bob", [1.0, 2.0], meta, "p1")

        records = await handler.retrieve_tenant_points(DECLARATIVE, ["p1"])

        assert len(records) == 1
        read = records[0].payload["metadata"]
        assert "source_chunks" not in read
        assert read["page_start"] == 10 and read["page_end"] == 12
        assert read["hash"] == "h" and read["chunk_index"] == 0 and read["has_formula"] is True
        assert read["source"] == "book.md"
        stored_json = json.dumps(graph.docs["p1"]["metadata"] | {"tenant_id": "t"})
        parsed = graphrag_handler._stored_metadata(stored_json)
        assert parsed["page_start"] == 10 and parsed["page_end"] == 12
        assert "tenant_id" not in parsed and "source_chunks" not in parsed
        print("PASS test_retrieve_tenant_points_reads_back_compact_metadata_with_page_keys")

    # ── fix 2: derived graph built once after the embedding batches ──────────

    async def test_route_phase_skips_per_batch_derived_graph_and_finalize_builds_it_once():
        points = make_points(
            "a.pdf",
            ["Alice met Bob", "Carol saw Dave", "Erin met Frank", "Grace met Heidi", "Ivan met Judy"],
            chunk_levels=["section", "paragraph", None, None, None],
            parent_ids=[None, "a.pdf-kb-0", None, None, None],
            formulas=[False, False, True, False, False],
        )
        graph = FakeGraph()
        graph.collections.add((AGENT, DECLARATIVE))
        handler = make_handler(graph)
        set_status(INGESTION_ROW)
        calls = []
        real_derived = handler.create_derived_graph_for_source

        async def spy_derived(source, stored_points=None, chat_id=None, collection_name=None):
            calls.append((source, list(stored_points or []), chat_id, collection_name))
            return await real_derived(source, stored_points, chat_id, collection_name=collection_name)

        handler.create_derived_graph_for_source = spy_derived

        await handler.add_points_to_tenant(DECLARATIVE, points[:3])
        await handler.add_points_to_tenant(DECLARATIVE, points[3:])
        assert calls == [], f"the ingestion route built the derived graph per batch: {calls}"
        assert graph.sourcefiles == set() and graph.part_of == set() and graph.next_edges == set()

        await handler.finalize_source_graph(DECLARATIVE, "a.pdf")

        assert len(calls) == 1, calls
        assert calls[0][0] == "a.pdf" and calls[0][1] == [] and calls[0][2] is None
        assert calls[0][3] == DECLARATIVE
        dump = canonical_dump(graph, "a.pdf", DECLARATIVE)

        # the same canonical graph the old per-call build produced for the whole source
        reference_graph = FakeGraph()
        reference_graph.collections.add((AGENT, DECLARATIVE))
        reference_handler = make_handler(reference_graph)
        set_status(None)  # _ROUTE_JOB: the old per-call build
        await reference_handler.add_points_to_tenant(DECLARATIVE, points)
        expected = canonical_dump(reference_graph, "a.pdf", DECLARATIVE)
        assert dump == expected, f"finalized graph differs:\n{dump}\n!=\n{expected}"
        assert ("a.pdf-kb-2", "a.pdf-kb-3") in graph.next_edges
        assert graph.has_summary == {("a.pdf", "a.pdf-kb-card")}
        print("PASS test_route_phase_skips_per_batch_derived_graph_and_finalize_builds_it_once")

    async def test_route_job_still_builds_derived_graph_per_call():
        points = make_points("dump.json", ["Alice met Bob", "Carol saw Dave", "Erin met Frank"], card=False)
        graph = FakeGraph()
        graph.collections.add((AGENT, DECLARATIVE))
        handler = make_handler(graph)
        set_status(None)  # no state row: _ROUTE_JOB
        calls = []
        real_derived = handler.create_derived_graph_for_source

        async def spy_derived(source, stored_points=None, chat_id=None, collection_name=None):
            calls.append((source, len(stored_points or []), chat_id, collection_name))
            return await real_derived(source, stored_points, chat_id, collection_name=collection_name)

        handler.create_derived_graph_for_source = spy_derived

        await handler.add_points_to_tenant(DECLARATIVE, points[:2])
        await handler.add_points_to_tenant(DECLARATIVE, points[2:])

        assert len(calls) == 2, calls
        assert [c[1] for c in calls] == [2, 1], calls
        assert graph.after_outside_routes[-1][1] == {("dump.json", None): graphrag_handler._ROUTE_JOB}
        assert ("dump.json-kb-0", "dump.json-kb-1") in graph.next_edges
        assert ("dump.json-kb-1", "dump.json-kb-2") in graph.next_edges
        print("PASS test_route_job_still_builds_derived_graph_per_call")

    async def test_route_resume_still_builds_derived_graph_per_call():
        graph = FakeGraph()
        graph.collections.add((AGENT, DECLARATIVE))
        handler = make_handler(graph)
        set_status({"status": "completed", "phase": None})
        calls = []
        real_derived = handler.create_derived_graph_for_source

        async def spy_derived(source, stored_points=None, chat_id=None, collection_name=None):
            calls.append((source, len(stored_points or [])))
            return await real_derived(source, stored_points, chat_id, collection_name=collection_name)

        handler.create_derived_graph_for_source = spy_derived
        points = make_points("c.pdf", ["Alice met Bob", "Carol saw Dave"], card=False)
        await handler.add_points_to_tenant(DECLARATIVE, points)
        assert calls == [("c.pdf", 2)], calls
        assert graph.after_outside_routes[-1][1] == {("c.pdf", None): graphrag_handler._ROUTE_RESUME}
        print("PASS test_route_resume_still_builds_derived_graph_per_call")

    async def test_sourceless_similarity_route_unchanged():
        graph = FakeGraph()
        graph.collections.add((AGENT, DECLARATIVE))
        handler = make_handler(graph)
        set_status(None)
        calls = []
        real_derived = handler.create_derived_graph_for_source

        async def spy_derived(source, stored_points=None, chat_id=None, collection_name=None):
            calls.append(source)
            return await real_derived(source, stored_points, chat_id, collection_name=collection_name)

        async def noop_similarity(*args, **kwargs):
            return None

        handler.create_derived_graph_for_source = spy_derived
        handler._create_similarity_relationships = noop_similarity
        point = PointStruct(id="n0", payload={"page_content": "Carol", "metadata": {}}, vector=[1.0, 1.0])
        await handler.add_points_to_tenant(DECLARATIVE, [point])
        await asyncio.gather(*handler._pending_entity_tasks, return_exceptions=True)
        assert calls == []
        assert graph.after_outside_routes[-1][1] == {(None, None): graphrag_handler._ROUTE_SIMILARITY}
        print("PASS test_sourceless_similarity_route_unchanged")

    async def test_mixed_sources_in_one_call_keep_per_call_build_for_non_phase_routes():
        graph = FakeGraph()
        graph.collections.add((AGENT, DECLARATIVE))
        handler = make_handler(graph)

        async def get_status(agent_id, chat_id, source):
            if source == "phase.pdf":
                return INGESTION_ROW
            return None

        crud_ingestions.get_status = get_status
        calls = []
        real_derived = handler.create_derived_graph_for_source

        async def spy_derived(source, stored_points=None, chat_id=None, collection_name=None):
            calls.append((source, len(stored_points or [])))
            return await real_derived(source, stored_points, chat_id, collection_name=collection_name)

        handler.create_derived_graph_for_source = spy_derived
        phase_points = make_points("phase.pdf", ["Alice met Bob"], card=False)
        job_points = make_points("job.pdf", ["Carol saw Dave"], card=False)
        await handler.add_points_to_tenant(DECLARATIVE, phase_points + job_points)

        assert calls == [("job.pdf", 1)], calls
        assert graph.sourcefiles == {(AGENT, "job.pdf")}
        await handler.finalize_source_graph(DECLARATIVE, "phase.pdf")
        assert graph.sourcefiles == {(AGENT, "job.pdf"), (AGENT, "phase.pdf")}
        print("PASS test_mixed_sources_in_one_call_keep_per_call_build_for_non_phase_routes")

    async def test_finalize_builds_from_store_index_with_empty_stored_points():
        points = make_points(
            "idx.pdf",
            ["Alice met Bob", "Carol saw Dave", "Erin met Frank"],
            chunk_levels=["section", "paragraph", None],
            parent_ids=[None, "idx.pdf-kb-0", None],
            formulas=[False, False, True],
        )
        graph = FakeGraph()
        graph.collections.add((AGENT, DECLARATIVE))
        for point in points:
            meta = (point.payload or {}).get("metadata", {}) or {}
            graph.docs[str(point.id)] = {
                "id": str(point.id),
                "tenant_id": AGENT,
                "collection": DECLARATIVE,
                "content": point.payload["page_content"],
                "metadata": dict(meta),
                "vector": list(point.vector),
            }
        handler = make_handler(graph)
        set_status(INGESTION_ROW)

        await handler.finalize_source_graph(DECLARATIVE, "idx.pdf")

        assert graph.sourcefiles == {(AGENT, "idx.pdf")}
        assert ("idx.pdf-kb-0", "idx.pdf-kb-1") in graph.next_edges
        assert ("idx.pdf-kb-1", "idx.pdf-kb-2") in graph.next_edges
        assert graph.labels["idx.pdf-kb-0"] == {"Section"}
        assert graph.labels["idx.pdf-kb-1"] == {"Paragraph"}
        assert graph.labels["idx.pdf-kb-2"] == {"FormulaChunk"}
        assert graph.child_of == {("idx.pdf-kb-1", "idx.pdf-kb-0")}
        assert graph.has_summary == {("idx.pdf", "idx.pdf-kb-card")}

        # create_derived_graph_for_source accepts None stored_points too
        graph2 = FakeGraph()
        graph2.collections.add((AGENT, DECLARATIVE))
        graph2.docs = dict(graph.docs)
        handler2 = make_handler(graph2)
        await handler2.create_derived_graph_for_source("idx.pdf", None, collection_name=DECLARATIVE)
        assert graph2.sourcefiles == {(AGENT, "idx.pdf")}
        print("PASS test_finalize_builds_from_store_index_with_empty_stored_points")

    async def test_finalize_with_no_index_rows_returns_cleanly():
        graph = FakeGraph()
        graph.collections.add((AGENT, DECLARATIVE))
        handler = make_handler(graph)
        set_status(INGESTION_ROW)

        await handler.finalize_source_graph(DECLARATIVE, "missing.pdf")
        await handler.create_derived_graph_for_source("missing.pdf", [])
        await handler.create_derived_graph_for_source("missing.pdf", None)

        assert graph.sourcefiles == set() and graph.part_of == set() and graph.next_edges == set()
        assert graph.has_summary == set()
        assert not any("MERGE" in q for q, _ in graph.queries), graph.queries
        print("PASS test_finalize_with_no_index_rows_returns_cleanly")

    async def test_finalize_failure_propagates():
        graph = FakeGraph()
        graph.collections.add((AGENT, DECLARATIVE))
        handler = make_handler(graph)
        set_status(INGESTION_ROW)

        async def boom(*args, **kwargs):
            raise RuntimeError("neo4j unavailable")

        handler.create_derived_graph_for_source = boom
        try:
            await handler.finalize_source_graph(DECLARATIVE, "a.pdf")
            raise AssertionError("the finalizer failure did not propagate")
        except RuntimeError as exc:
            assert "neo4j unavailable" in str(exc), exc
        print("PASS test_finalize_failure_propagates")

    TESTS = [v for k, v in dict(globals()).items() if k.startswith("test_")]

    async def run_all():
        failed = 0
        for test in TESTS:
            try:
                await test()
            except Exception:  # noqa: BLE001 - report every failure
                failed += 1
                print(f"FAIL {test.__name__}")
                traceback.print_exc()
        print(f"\ntest_document_metadata_finalize: {len(TESTS) - failed}/{len(TESTS)} passed")
        return failed

    async def manual_qa():
        """Observable: a 1.36 MB source_chunks metadata is stored small; finalize builds the derived graph."""
        graph = FakeGraph()
        graph.collections.add((AGENT, DECLARATIVE))
        handler = make_handler(graph)
        set_status(INGESTION_ROW)
        big_text = "x" * 1_358_024
        big = [{"text": big_text, "metadata": {"source": "book.md"}}]
        points = make_points(
            "book.md",
            ["Alice met Bob", "Carol saw Dave", "Erin met Frank"],
            chunk_levels=["section", "paragraph", None],
            parent_ids=[None, "book.md-kb-0", None],
            formulas=[False, False, True],
            source_chunks=big,
        )
        print("MANUAL QA fix 1 + fix 2 (book.md-like 1.36MB source_chunks)")
        print(f"  input_source_chunks_chars={len(big_text)}")
        print(f"  input_metadata_json_bytes={len(json.dumps(points[0].payload['metadata']))}")
        await handler.add_points_to_tenant(DECLARATIVE, points[:2])
        await handler.add_points_to_tenant(DECLARATIVE, points[2:])
        stored_sizes = [len(json.dumps(doc["metadata"])) for doc in graph.docs.values()]
        print(f"  stored_docs={len(graph.docs)}")
        print(f"  stored_metadata_json_bytes_max={max(stored_sizes)}")
        print(f"  stored_metadata_json_bytes_total={sum(stored_sizes)}")
        print(f"  stored_has_source_chunks={any('source_chunks' in doc['metadata'] for doc in graph.docs.values())}")
        print(f"  derived_before_finalize_sourcefiles={len(graph.sourcefiles)}")
        await handler.finalize_source_graph(DECLARATIVE, "book.md")
        print(f"  derived_after_finalize_sourcefiles={len(graph.sourcefiles)}")
        print(f"  derived_part_of={len(graph.part_of)} next={len(graph.next_edges)} "
              f"labels={sum(len(v) for v in graph.labels.values())} child_of={len(graph.child_of)} "
              f"has_summary={len(graph.has_summary)}")
        assert max(stored_sizes) < 10_000, max(stored_sizes)
        assert not any("source_chunks" in doc["metadata"] for doc in graph.docs.values())
        assert len(graph.sourcefiles) == 1 and len(graph.part_of) == 3
        assert len(graph.next_edges) == 2 and len(graph.has_summary) == 1
        print("MANUAL QA ASSERTIONS PASSED")

    async def adversarial():
        """Probe malformed input, stale state and misleading success output."""
        print("ADVERSARIAL metadata without source_chunks unchanged")
        plain = {"source": "a.pdf", "chunk_index": 0, "page_start": 1, "page_end": 1, "hash": "h"}
        assert graphrag_handler._document_metadata(plain) == plain
        print("  unchanged=True")

        print("ADVERSARIAL empty stored_points finalize")
        graph = FakeGraph()
        graph.collections.add((AGENT, DECLARATIVE))
        handler = make_handler(graph)
        set_status(INGESTION_ROW)
        await handler.finalize_source_graph(DECLARATIVE, "empty.pdf")
        print(f"  sourcefiles={len(graph.sourcefiles)} merges={sum(1 for q, _ in graph.queries if 'MERGE' in q)}")

        print("ADVERSARIAL source with no index rows")
        await handler.create_derived_graph_for_source("none.pdf", [])
        print(f"  sourcefiles={len(graph.sourcefiles)}")

        print("ADVERSARIAL finalizer failure")
        async def boom(*args, **kwargs):
            raise RuntimeError("neo4j unavailable")
        handler.create_derived_graph_for_source = boom
        try:
            await handler.finalize_source_graph(DECLARATIVE, "a.pdf")
            print("  propagated=False")
        except RuntimeError as exc:
            print(f"  propagated=True error={exc}")

        print("ADVERSARIAL outside route still builds derived graph")
        graph2 = FakeGraph()
        graph2.collections.add((AGENT, DECLARATIVE))
        handler2 = make_handler(graph2)
        set_status(None)
        points = make_points("dump.json", ["Alice met Bob", "Carol saw Dave"], card=False)
        await handler2.add_points_to_tenant(DECLARATIVE, points)
        print(f"  sourcefiles={len(graph2.sourcefiles)} next={len(graph2.next_edges)} "
              f"routes={graph2.after_outside_routes[-1][1]}")

    parser = argparse.ArgumentParser()
    parser.add_argument("--manual-qa", action="store_true")
    parser.add_argument("--adversarial", action="store_true")
    args = parser.parse_args()
    if args.manual_qa:
        asyncio.run(manual_qa())
    elif args.adversarial:
        asyncio.run(adversarial())
    else:
        sys.exit(1 if asyncio.run(run_all()) else 0)
