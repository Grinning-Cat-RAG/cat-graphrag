"""Content reuse of the graph phases (todo 6).

Standalone script (plugin rules: the body runs only as ``__main__``). Uses the REAL core ingestion engine and the
plugin's phases with an in-memory graph at the Neo4j boundary (``graph_fakes.FakeGraphStore``), plus a RabbitHole
whose parsing/embedding phases implement the core content reuse keys so the graph phases receive their upstream keys.
Covers:

- ``reuse_key``: excludes the source name, changes with the phase settings and the upstream reuse keys, None without
  upstream keys;
- two identical-content sources (different names): one graph extraction, the second source's graph is the cloned
  donor graph (spaCy and concept phases), no LLM call for the duplicate;
- stale donor graph: ``ReuseStale`` and no writes on failure; through the engine it falls through to ``process``;
- the real handler clone: read-only donor queries before any write, stale donor writes nothing.

Needs the core checkout and a Redis Stack on localhost:6379 (database 14 is used and cleaned). Run from the core
checkout with the plugin's dependencies importable (see tests/README.md):

    cd ../grinning-cat-core
    .venv/bin/python /path/to/cat-graphrag/tests/test_graph_reuse.py
"""

if __name__ == "__main__":
    import asyncio
    import hashlib
    import json
    import os
    import re
    import sys
    import traceback
    import types
    import uuid

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import graph_fakes as gf

    main, handler_mod, phases_mod = gf.bootstrap("_graphrag_reuse_test")

    from langchain_core.documents import Document as LangChainDocument

    from cat.rabbit_hole import chunks, engine
    from cat.rabbit_hole.phases import (
        IngestionSource,
        PhaseResult,
        ReuseDonor,
        ReuseStale,
    )
    from cat.services.memory.models import PointStruct

    WRITE_RE = re.compile(r"\b(MERGE|SET|CREATE|DELETE|DROP|REMOVE)\b", re.IGNORECASE)

    class MemoryFileManager:
        """In-memory file manager for the core ``chunks`` helpers (no disk)."""

        def __init__(self):
            self._root_dir = "/mem"
            self.files = {}

        def write_file(self, content, name, folder):
            if isinstance(content, str):
                content = content.encode()
            self.files[os.path.join(folder, name)] = content
            return True

        def read_file(self, name, folder):
            return self.files.get(os.path.join(folder, name))

        def remove_file(self, path):
            self.files.pop(path, None)

        def _list_files(self, root):
            prefix = root[len(self._root_dir):].lstrip("/") + "/"
            return [
                types.SimpleNamespace(name=key[len(prefix):])
                for key in self.files
                if key.startswith(prefix)
            ]

    class ReuseRabbitHole:
        """The built-in phases with content reuse keys and stored chunks (the core's parsing/embedding reuse)."""

        def __init__(self, files, point_struct):
            self.files = files
            self.PointStruct = point_struct
            self._pending_chunks = None

        @staticmethod
        def collection(chat_id):
            return gf.DECLARATIVE if chat_id is None else gf.EPISODIC

        def _collection(self, chat_id):
            return self.collection(chat_id)

        @staticmethod
        def _source_filter(source):
            return {"source": source.name} | (
                {"chat_id": source.chat_id} if source.chat_id is not None else {}
            )

        async def _stored_points_hook(self, source, points):
            return None

        async def _read_kept_bytes(self, source):
            content = self.files.get((source.chat_id, source.name))
            if content is None:
                return None
            return "\n".join(content).encode()

        async def _prepare_documents(self, docs, source, file_hash, metadata, chat_id):
            for doc in docs:
                doc.metadata = (
                    doc.metadata
                    | metadata
                    | {"source": source, "hash": file_hash}
                    | ({"chat_id": chat_id} if chat_id is not None else {})
                )
            return docs

        async def run_parsing_chunking(self, source, cat):
            content = self.files.get((source.chat_id, source.name))
            if content is None:
                return PhaseResult(status="error", reason=f"Cannot parse {source.name}")
            file_bytes = "\n".join(content).encode()
            file_hash = hashlib.sha256(file_bytes).hexdigest()
            docs = [
                LangChainDocument(page_content=text, metadata={"chunk_index": i})
                for i, text in enumerate(content)
            ]
            docs = await self._prepare_documents(docs, source.name, file_hash, {}, source.chat_id)
            chunks.write_chunks(cat.file_manager, source.agent_id, source.chat_id, source.name, docs, [])
            self._pending_chunks = (source.name, docs, [], file_bytes)
            return PhaseResult(status="done", processed=len(docs))

        async def delete_parsing_chunking(self, source, cat):
            chunks.delete_all(cat.file_manager, source.agent_id, source.chat_id, source.name)

        async def run_embedding(self, source, cat):
            pending = self._pending_chunks
            if pending and pending[0] == source.name:
                _, docs, _, _ = pending
            else:
                docs, _ = chunks.read_chunks(
                    cat.file_manager, source.agent_id, source.chat_id, source.name,
                )
            handler = cat.vector_memory_handler
            collection = self.collection(source.chat_id)
            old, _ = await handler.get_all_tenant_points(
                collection, metadata=self._source_filter(source), with_vectors=False,
            )
            points = [
                self.PointStruct(
                    id=uuid.uuid4().hex,
                    payload={"page_content": doc.page_content, "metadata": dict(doc.metadata)},
                    vector=[1.0, float(i + 1)],
                )
                for i, doc in enumerate(docs)
            ]
            await handler.add_points_to_tenant(collection_name=collection, points=points)
            new_ids = {p.id for p in points}
            old_ids = [p.id for p in old if p.id not in new_ids]
            if old_ids:
                await handler.delete_tenant_points_by_ids(collection, old_ids)
            await self._stored_points_hook(source.name, points)
            return PhaseResult(status="done", processed=len(points))

        async def delete_embedding(self, source, cat):
            await cat.vector_memory_handler.delete_tenant_points(
                self.collection(source.chat_id), self._source_filter(source),
            )

    class ReuseCat(gf.FakeCat):
        def __init__(self, agent_key, handler, main_module, rabbit_hole):
            super().__init__(agent_key, handler, main_module)
            self.rabbit_hole = rabbit_hole
            self.file_manager = MemoryFileManager()

    class Env:
        """One agent with its store, handler, cat and RabbitHole; cleaned on exit."""

        def __init__(self, **handler_overrides):
            self.agent = f"reusetest_{uuid.uuid4().hex[:10]}"
            self.store = gf.FakeGraphStore()
            self.handler = self.store.install(
                gf.make_handler(handler_mod, self.agent, **handler_overrides),
            )
            original_get = self.handler.get_all_tenant_points

            async def get_points(collection_name, limit=None, offset=None, metadata=None, with_vectors=True):
                points, next_offset = await original_get(
                    collection_name, limit=limit, offset=offset, metadata=metadata, with_vectors=with_vectors,
                )
                return [
                    PointStruct(id=p.id, payload=p.payload, vector=p.vector or []) for p in points
                ], next_offset

            self.handler.get_all_tenant_points = get_points
            self.concept_calls = []
            original_concepts = self.handler._extract_concept_relations

            async def counting_concepts(source, *args, **kwargs):
                self.concept_calls.append(source)
                return await original_concepts(source, *args, **kwargs)

            self.handler._extract_concept_relations = counting_concepts
            self.files = {}
            self.rh = ReuseRabbitHole(self.files, PointStruct)
            self.cat = ReuseCat(self.agent, self.handler, main, self.rh)

        async def __aenter__(self):
            await gf.create_agent(self.agent)
            return self

        async def __aexit__(self, *exc):
            await gf.destroy_agent(self.agent)
            return False

        async def upload(self, name, content, chat=None):
            self.files[(chat, name)] = list(content)
            return await gf.ingest(engine, self.rh, self.cat, chat, name)

    # ── reuse key ───────────────────────────────────────────────────────────
    async def test_reuse_key_excludes_source_name_and_changes_with_settings_and_upstream():
        handler = gf.make_handler(handler_mod, "tenant1")
        cat = gf.FakeCat("tenant1", handler, main)
        source_a = IngestionSource("tenant1", None, "a.pdf")
        source_b = IngestionSource("tenant1", None, "b.pdf")

        spacy = phases_mod.GraphSpacyPhase()
        spacy.upstream_reuse_keys = {"parsing_chunking": "p1", "embedding": "e1"}
        key_a = await spacy.reuse_key(source_a, cat)
        key_b = await spacy.reuse_key(source_b, cat)
        assert key_a is not None and key_a == key_b, (key_a, key_b)

        spacy.upstream_reuse_keys = {"parsing_chunking": "p1", "embedding": "e2"}
        assert await spacy.reuse_key(source_a, cat) != key_a, "upstream embedding key must change the key"
        spacy.upstream_reuse_keys = {"parsing_chunking": "p2", "embedding": "e1"}
        assert await spacy.reuse_key(source_a, cat) != key_a, "upstream parsing key must change the key"

        spacy.upstream_reuse_keys = {"parsing_chunking": "p1", "embedding": "e1"}
        handler._spacy_models = {"en": "en_core_web_lg"}
        assert await spacy.reuse_key(source_a, cat) != key_a, "spaCy settings must change the key"

        spacy.upstream_reuse_keys = {}
        assert await spacy.reuse_key(source_a, cat) is None, "missing upstream keys must disable reuse"
        spacy.upstream_reuse_keys = {"parsing_chunking": "p1"}
        assert await spacy.reuse_key(source_a, cat) is None, "missing embedding key must disable reuse"

        concept = phases_mod.GraphConceptPhase()
        concept.upstream_reuse_keys = {"graph_spacy_extraction": "s1"}
        concept_key = await concept.reuse_key(source_a, cat)
        assert concept_key is not None and concept_key == await concept.reuse_key(source_b, cat)
        concept.upstream_reuse_keys = {"graph_spacy_extraction": "s2"}
        assert await concept.reuse_key(source_a, cat) != concept_key
        concept.upstream_reuse_keys = {"graph_spacy_extraction": "s1"}
        handler._enable_concept_relations = False
        assert await concept.reuse_key(source_a, cat) != concept_key, "concept settings must change the key"
        concept.upstream_reuse_keys = {}
        assert await concept.reuse_key(source_a, cat) is None
        concept.upstream_reuse_keys = {"parsing_chunking": "p1"}
        assert await concept.reuse_key(source_a, cat) is None, "missing spacy/embedding key must disable reuse"

    # ── happy path: two identical-content sources ───────────────────────────
    async def test_two_identical_sources_clone_the_graph():
        async with Env() as env:
            row_a = await env.upload("a.pdf", ["Alice met Bob", "Carol saw Dave"])
            assert row_a["status"] == "completed", row_a
            assert env.concept_calls == ["a.pdf"], env.concept_calls
            ids_a = env.store.scoped_doc_ids("a.pdf", gf.DECLARATIVE, None)
            assert ids_a

            row_b = await env.upload("b.pdf", ["Alice met Bob", "Carol saw Dave"])
            assert row_b["status"] == "completed", row_b
            assert env.concept_calls == ["a.pdf"], f"the duplicate called the LLM: {env.concept_calls}"

            write_ops = [w for w in env.store.writes if w[0].startswith("write source graph")]
            assert len(write_ops) == 1 and "a.pdf" in write_ops[0][0], write_ops
            clone_ops = [w for w in env.store.writes if w[0].startswith("clone source graph")]
            assert any("b.pdf" in w[0] for w in clone_ops), clone_ops

            ids_b = env.store.scoped_doc_ids("b.pdf", gf.DECLARATIVE, None)
            assert ids_b
            assert env.store.actual_for(ids_b, "b.pdf") == env.store.expected_for(ids_b, True)
            assert {e for d, e in env.store.mentions if d in ids_b} == {
                e for d, e in env.store.mentions if d in ids_a
            }
            assert {e for d, e in env.store.provenance if d in ids_b} == {
                e for d, e in env.store.provenance if d in ids_a
            }
            assert env.store.related_of("b.pdf") == env.store.related_of("a.pdf")
            assert ids_b <= env.store.similar
            assert not env.handler._pending_source_tasks.get(("b.pdf", None))

    # ── stale donor: ReuseStale, no writes, falls through to process ────────
    async def test_stale_donor_copy_raises_and_writes_nothing():
        async with Env() as env:
            row = await env.upload("a.pdf", ["Alice met Bob"])
            assert row["status"] == "completed", row
            donor_ids = env.store.scoped_doc_ids("a.pdf", gf.DECLARATIVE, None)
            donor_doc = env.store.docs[next(iter(donor_ids))]
            hash_a = donor_doc["metadata"]["hash"]
            env.store.docs["b-doc-0"] = {
                "collection": gf.DECLARATIVE,
                "content": donor_doc["content"],
                "metadata": {"source": "b.pdf", "chunk_index": 0, "hash": hash_a},
                "vector": [1.0, 1.0],
            }
            env.rh._pending_chunks = (
                "b.pdf",
                [LangChainDocument(page_content=donor_doc["content"], metadata={"hash": hash_a})],
                [],
                b"Alice met Bob",
            )
            for d in donor_ids:
                env.store.docs[d]["metadata"]["hash"] = "stale"
            before = (
                set(env.store.mentions),
                set(env.store.provenance),
                {k: set(v) for k, v in env.store.related.items()},
                set(env.store.similar),
                list(env.store.writes),
            )
            donor = ReuseDonor(env.agent, None, "a.pdf")
            source = IngestionSource(env.agent, None, "b.pdf")
            for phase_class in (phases_mod.GraphSpacyPhase, phases_mod.GraphConceptPhase):
                try:
                    await phase_class().copy(donor, source, env.cat)
                except ReuseStale:
                    pass
                else:
                    raise AssertionError(f"{phase_class.__name__}.copy did not raise ReuseStale")
            after = (
                set(env.store.mentions),
                set(env.store.provenance),
                {k: set(v) for k, v in env.store.related.items()},
                set(env.store.similar),
                list(env.store.writes),
            )
            assert after == before, "a stale donor copy wrote to the graph"

    async def test_stale_donor_falls_through_to_process():
        async with Env() as env:
            row = await env.upload("a.pdf", ["Alice met Bob"])
            assert row["status"] == "completed", row
            donor_ids = env.store.scoped_doc_ids("a.pdf", gf.DECLARATIVE, None)
            donor_doc = env.store.docs[next(iter(donor_ids))]
            hash_a = donor_doc["metadata"]["hash"]
            env.store.docs["b-doc-0"] = {
                "collection": gf.DECLARATIVE,
                "content": donor_doc["content"],
                "metadata": {"source": "b.pdf", "chunk_index": 0, "hash": hash_a},
                "vector": [1.0, 1.0],
            }
            env.rh._pending_chunks = (
                "b.pdf",
                [LangChainDocument(page_content=donor_doc["content"], metadata={"hash": hash_a})],
                [],
                b"Alice met Bob",
            )
            for d in donor_ids:
                env.store.docs[d]["metadata"]["hash"] = "stale"
            donor = ReuseDonor(env.agent, None, "a.pdf")
            source = IngestionSource(env.agent, None, "b.pdf")
            for phase_class in (phases_mod.GraphSpacyPhase, phases_mod.GraphConceptPhase):
                try:
                    await phase_class().copy(donor, source, env.cat)
                except ReuseStale:
                    pass
                else:
                    raise AssertionError(f"{phase_class.__name__}.copy did not raise ReuseStale")
            row_b = await env.upload("b.pdf", ["Alice met Bob"])
            assert row_b["status"] == "completed", row_b
            assert any(
                "write source graph for 'b.pdf'" in w[0] for w in env.store.writes
            ), env.store.writes
            assert "b.pdf" in env.concept_calls, env.concept_calls
            ids_b = env.store.scoped_doc_ids("b.pdf", gf.DECLARATIVE, None)
            assert env.store.actual_for(ids_b, "b.pdf") == env.store.expected_for(ids_b, True)

    # ── real handler clone: read-only donor queries, no writes on stale ─────
    class FakeResult:
        def __init__(self, records):
            self._records = list(records)
            self._it = iter(self._records)

        async def single(self):
            return self._records[0] if self._records else None

        async def data(self):
            return list(self._records)

        def __aiter__(self):
            self._it = iter(self._records)
            return self

        async def __anext__(self):
            try:
                return next(self._it)
            except StopIteration:
                raise StopAsyncIteration

    class CloneTx:
        def __init__(self, session):
            self.session = session

        async def run(self, query, **params):
            self.session.queries.append((query, params))
            if WRITE_RE.search(query):
                self.session.write_queries.append(query)
            return FakeResult([])

    class CloneSession:
        def __init__(self, donor_docs, new_docs, artifacts):
            self.donor_docs = donor_docs
            self.new_docs = new_docs
            self.artifacts = artifacts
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
            if "RETURN e.generation AS gen" in query:
                return FakeResult([{"gen": "v1"}])
            if "RETURN d.id AS id, d.content AS content, d.metadata AS metadata" in query:
                if params.get("source_frag") == '"source": "donor.pdf"':
                    return FakeResult(self.donor_docs)
                return FakeResult(self.new_docs)
            if "RETURN DISTINCT e.id AS id" in query:
                return FakeResult(self.artifacts.get("entities", []))
            if "RETURN d.id AS doc_id, e.id AS entity_id, r.confidence AS confidence" in query:
                return FakeResult(self.artifacts.get("mentions", []))
            if "RETURN d.id AS doc_id, e.id AS entity_id" in query:
                return FakeResult(self.artifacts.get("provenance", []))
            if "RETURN s.id AS source_id, t.id AS target_id, r.type AS rel_type" in query:
                return FakeResult(self.artifacts.get("relations", []))
            if "RETURN a.id AS doc_id, b.id AS other_id, r.score AS score" in query:
                return FakeResult(self.artifacts.get("similar", []))
            raise AssertionError(f"unexpected query: {query}")

        async def execute_write(self, fn):
            return await fn(CloneTx(self))

    def make_clone_handler(donor_docs, new_docs, artifacts):
        handler = gf.make_handler(handler_mod, "tenant1", enable_entity_extraction=False)

        async def noop():
            return None

        handler._ensure_connected = noop
        session = CloneSession(donor_docs, new_docs, artifacts)
        handler._get_session = lambda: session
        return handler, session

    def doc_record(doc_id, source, content, file_hash):
        return {
            "id": doc_id,
            "content": content,
            "metadata": json.dumps({"source": source, "chunk_index": 0, "hash": file_hash}),
        }

    async def test_real_clone_reads_donor_before_writing_and_stale_writes_nothing():
        donor_docs = [doc_record("d1", "donor.pdf", "Alice met Bob", "stale")]
        new_docs = [doc_record("n1", "new.pdf", "Alice met Bob", "good")]
        handler, session = make_clone_handler(donor_docs, new_docs, {})
        try:
            await handler_mod.GraphRAGHandler.clone_source_graph.__wrapped__(
                handler, "donor.pdf", "declarative", None, "new.pdf", "declarative", None,
                phases_mod.GRAPH_SPACY_PHASE, "good",
            )
        except ReuseStale:
            pass
        else:
            raise AssertionError("stale donor did not raise ReuseStale")
        assert session.write_queries == [], session.write_queries
        assert not any(WRITE_RE.search(q) for q, _ in session.queries), session.queries
        doc_reads = [
            q for q, _ in session.queries
            if "RETURN d.id AS id, d.content AS content, d.metadata AS metadata" in q
        ]
        assert len(doc_reads) == 1, "the stale donor must be rejected before reading the new source"

        donor_docs = [doc_record("d1", "donor.pdf", "Alice met Bob", "good")]
        new_docs = [doc_record("n1", "new.pdf", "Alice met Bob", "good")]
        artifacts = {
            "entities": [{
                "id": "e1", "name": "alice", "type": "PERSON", "types": ["PERSON"],
                "metadata": json.dumps({"source_documents": ["d1"], "confidence": 0.9}),
                "embedding": [0.1, 0.2],
            }],
            "mentions": [{"doc_id": "d1", "entity_id": "e1", "confidence": 0.9}],
            "provenance": [{"doc_id": "d1", "entity_id": "e1"}],
            "relations": [{"source_id": "e1", "target_id": "e2", "rel_type": "NEXT_TO", "weight": 1.0}],
            "similar": [{"doc_id": "d1", "other_id": "other-doc", "score": 0.9}],
        }
        handler, session = make_clone_handler(donor_docs, new_docs, artifacts)
        result = await handler_mod.GraphRAGHandler.clone_source_graph.__wrapped__(
            handler, "donor.pdf", "declarative", None, "new.pdf", "declarative", None,
            phases_mod.GRAPH_SPACY_PHASE, "good",
        )
        assert result == {"processed": 2}, result
        assert session.write_queries, "the clone wrote nothing"
        first_write = next(
            i for i, (q, _) in enumerate(session.queries) if WRITE_RE.search(q)
        )
        assert all(
            not WRITE_RE.search(q) for q, _ in session.queries[:first_write]
        ), "a write query ran before the donor reads completed"
        similar_params = [
            params for q, params in session.queries
            if "UNWIND $similar AS sim" in q
        ]
        assert similar_params and similar_params[0]["similar"] == [
            {"doc_id": "n1", "other_id": "other-doc", "score": 0.9}
        ], similar_params

        concept_artifacts = {
            "entities": [{
                "id": "c1", "name": "concept", "type": "CONCEPT", "types": ["CONCEPT"],
                "metadata": json.dumps({"source_documents": ["d1"], "confidence": 0.0}),
                "concept_gen": "g1", "concept_gen_active": None, "embedding": None,
            }],
            "provenance": [{"doc_id": "d1", "entity_id": "c1"}],
            "relations": [{
                "source_id": "c1", "target_id": "e1", "rel_type": "DESCRIBES",
                "weight": 1.0, "text": "describes", "concept_gen": "g1",
            }],
            "similar": [{"doc_id": "d1", "other_id": "other-doc", "score": 0.9}],
        }
        handler, session = make_clone_handler(donor_docs, new_docs, concept_artifacts)
        result = await handler_mod.GraphRAGHandler.clone_source_graph.__wrapped__(
            handler, "donor.pdf", "declarative", None, "new.pdf", "declarative", None,
            phases_mod.GRAPH_LLM_PHASE, "good",
        )
        assert result == {"processed": 1}, result
        assert session.write_queries, "the concept clone wrote nothing"

    tests = [
        v for k, v in dict(globals()).items()
        if k.startswith("test_") and asyncio.iscoroutinefunction(v)
    ]
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1]
        tests = [test for test in tests if test.__name__ == only]
        if not tests:
            raise SystemExit(f"unknown test: {only}")

    async def run_all():
        failed = 0
        for test in tests:
            try:
                await test()
                print(f"PASS {test.__name__}")
            except Exception:  # noqa: BLE001 - report every failure
                failed += 1
                print(f"FAIL {test.__name__}")
                traceback.print_exc()
        print(f"\ntest_graph_reuse: {len(tests) - failed}/{len(tests)} passed")
        return failed

    sys.exit(1 if asyncio.run(run_all()) else 0)
