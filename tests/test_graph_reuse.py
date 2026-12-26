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
    import copy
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

    async def test_source_hash_uses_payload_and_bounded_pages():
        async with Env() as env:
            phase = phases_mod.GraphSpacyPhase()
            source = IngestionSource(env.agent, None, "h.pdf")
            env.rh._pending_chunks = None

            reads = []
            original_get = env.handler.get_all_tenant_points

            async def spy_get(collection_name, limit=None, offset=None, metadata=None, with_vectors=True):
                reads.append((limit, offset, with_vectors))
                return await original_get(
                    collection_name, limit=limit, offset=offset, metadata=metadata,
                    with_vectors=with_vectors,
                )

            async def forbidden_get_source_points(*args, **kwargs):
                raise AssertionError("_source_hash must not call get_source_points")

            env.handler.get_all_tenant_points = spy_get
            env.handler.get_source_points = forbidden_get_source_points

            payload_calls = []
            original_payload = chunks.read_chunks_payload
            original_read_chunks = chunks.read_chunks

            def spy_payload(*args, **kwargs):
                payload_calls.append(args)
                return original_payload(*args, **kwargs)

            def forbidden_read_chunks(*args, **kwargs):
                raise AssertionError("_source_hash must not call read_chunks")

            chunks.read_chunks_payload = spy_payload
            chunks.read_chunks = forbidden_read_chunks
            old_batch = os.environ.get("CAT_INGESTION_POINT_BATCH_SIZE")
            os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = "1"
            try:
                # 1. Stored chunks payload: hash from the payload, no point reads, no read_chunks.
                docs = [LangChainDocument(page_content="hello", metadata={"hash": "hash-file"})]
                chunks.write_chunks(env.cat.file_manager, env.agent, None, "f.pdf", docs, [])
                file_source = IngestionSource(env.agent, None, "f.pdf")
                file_hash = await phase._source_hash(file_source, env.cat, env.handler)
                assert file_hash == "hash-file", file_hash
                assert payload_calls, "read_chunks_payload was not used"
                assert reads == [], f"file payload path must not read points: {reads}"

                # 2. No stored chunks: bounded paged point fallback, stops at the first hash.
                env.store.docs["h1"] = {
                    "collection": gf.DECLARATIVE,
                    "content": "first",
                    "metadata": {"source": "h.pdf", "chunk_index": 0},
                    "vector": [1.0, 1.0],
                }
                env.store.docs["h2"] = {
                    "collection": gf.DECLARATIVE,
                    "content": "second",
                    "metadata": {"source": "h.pdf", "chunk_index": 1, "hash": "hash-2"},
                    "vector": [1.0, 1.0],
                }
                env.store.docs["h3"] = {
                    "collection": gf.DECLARATIVE,
                    "content": "third",
                    "metadata": {"source": "h.pdf", "chunk_index": 2, "hash": "hash-3"},
                    "vector": [1.0, 1.0],
                }
                point_hash = await phase._source_hash(source, env.cat, env.handler)
                assert point_hash == "hash-2", point_hash
                assert reads, "no point read recorded"
                assert all(limit is not None and limit <= 1 for limit, _o, _v in reads), reads
                assert all(with_vectors is False for _l, _o, with_vectors in reads), reads
                assert len(reads) == 2, f"must stop at the first hash: {reads}"
            finally:
                chunks.read_chunks_payload = original_payload
                chunks.read_chunks = original_read_chunks
                if old_batch is None:
                    os.environ.pop("CAT_INGESTION_POINT_BATCH_SIZE", None)
                else:
                    os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = old_batch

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
            if "RETURN id AS id, e.metadata AS metadata" in query:
                existing = getattr(self.session, "existing_metadata", {})
                return FakeResult([
                    {"id": entity_id, "metadata": existing.get(entity_id)}
                    for entity_id in params.get("ids", [])
                    if entity_id in existing
                ])
            if "UNWIND $entities AS ent" in query and hasattr(self.session, "apply_entity_write"):
                self.session.apply_entity_write(query, params.get("entities", []))
            return FakeResult([])

    class CloneSession:
        def __init__(self, donor_docs, new_docs, artifacts, concept_marker=None):
            self.donor_docs = donor_docs
            self.new_docs = new_docs
            self.artifacts = artifacts
            self.concept_marker = concept_marker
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
            if "RETURN c.concept_gen_active AS gen LIMIT 1" in query:
                if self.concept_marker is None:
                    return FakeResult([])
                return FakeResult([{"gen": self.concept_marker}])
            if "RETURN 1 AS hit LIMIT 1" in query:
                donor_gen = params.get("donor_gen")
                stale = False
                for ent in self.artifacts.get("entities", []):
                    cg = ent.get("concept_gen")
                    if cg is not None and cg != donor_gen and ent.get("concept_gen_active", True) is not False:
                        stale = True
                for rel in self.artifacts.get("relations", []):
                    cg = rel.get("concept_gen")
                    if cg is not None and cg != donor_gen and rel.get("concept_gen_active", True) is not False:
                        stale = True
                return FakeResult([{"hit": 1}] if stale else [])
            if "RETURN d.id AS id, d.content AS content, d.metadata AS metadata" in query:
                if params.get("source_frag") == '"source": "donor.pdf"':
                    return FakeResult(self.donor_docs)
                return FakeResult(self.new_docs)
            if "RETURN DISTINCT e.id AS id" in query:
                entities = self.artifacts.get("entities", [])
                if "donor_gen" in params:
                    entities = [e for e in entities if e.get("concept_gen") == params["donor_gen"]]
                return FakeResult(entities)
            if "RETURN d.id AS doc_id, e.id AS entity_id, r.confidence AS confidence" in query:
                return FakeResult(self.artifacts.get("mentions", []))
            if "RETURN d.id AS doc_id, e.id AS entity_id" in query:
                provenance = self.artifacts.get("provenance", [])
                if "donor_gen" in params:
                    active_ids = {
                        e["id"] for e in self.artifacts.get("entities", [])
                        if e.get("concept_gen") == params["donor_gen"]
                    }
                    provenance = [p for p in provenance if p.get("entity_id") in active_ids]
                return FakeResult(provenance)
            if "RETURN s.id AS source_id" in query:
                relations = self.artifacts.get("relations", [])
                if "donor_gen" in params:
                    relations = [r for r in relations if r.get("concept_gen") == params["donor_gen"]]
                return FakeResult(relations)
            if "RETURN a.id AS doc_id, b.id AS other_id, r.score AS score" in query:
                return FakeResult(self.artifacts.get("similar", []))
            raise AssertionError(f"unexpected query: {query}")

        async def execute_write(self, fn):
            return await fn(CloneTx(self))

    def make_clone_handler(donor_docs, new_docs, artifacts, fingerprint="fp-test"):
        handler = gf.make_handler(handler_mod, "tenant1", enable_entity_extraction=False)

        async def noop():
            return None

        async def concept_fingerprint():
            return fingerprint

        handler._ensure_connected = noop
        session = CloneSession(donor_docs, new_docs, artifacts)
        handler._get_session = lambda: session
        handler._concept_fingerprint = concept_fingerprint
        return handler, session

    def doc_record(doc_id, source, content, file_hash):
        return {
            "id": doc_id,
            "content": content,
            "metadata": json.dumps({"source": source, "chunk_index": 0, "hash": file_hash}),
        }

    class TenantCloneSession:
        """A clone session bound to one tenant/generation, recording every query and its tenant."""

        def __init__(
            self, tenant_id, generation, docs_by_source, artifacts=None,
            existing_metadata=None, concept_marker=None, existing_entities=None,
        ):
            self.tenant_id = tenant_id
            self.generation = generation
            self.docs_by_source = docs_by_source
            self.artifacts = artifacts or {}
            self.existing_metadata = existing_metadata or {}
            self.concept_marker = concept_marker
            self.entities = copy.deepcopy(existing_entities or {})
            self.queries = []
            self.write_queries = []

        def apply_entity_write(self, query, entities):
            """Apply the entity MERGE's ON CREATE/ON MATCH semantics to the in-memory nodes."""
            guarded_gen = (
                "e.concept_gen = CASE WHEN e.concept_gen IS NOT NULL THEN ent.concept_gen ELSE e.concept_gen END"
                in query
            )
            guarded_active = (
                "e.concept_gen_active = CASE WHEN e.concept_gen IS NOT NULL THEN ent.concept_gen_active ELSE e.concept_gen_active END"
                in query
            )
            removes_concept_gen = "REMOVE e.concept_gen, e.concept_gen_active" in query
            for ent in entities:
                node = self.entities.get(ent["id"])
                if node is None:
                    self.entities[ent["id"]] = {
                        "concept_gen": ent.get("concept_gen"),
                        "concept_gen_active": ent.get("concept_gen_active"),
                    }
                    continue
                if removes_concept_gen:
                    node.pop("concept_gen", None)
                    node.pop("concept_gen_active", None)
                    continue
                if guarded_gen:
                    if node.get("concept_gen") is not None:
                        node["concept_gen"] = ent.get("concept_gen")
                else:
                    node["concept_gen"] = ent.get("concept_gen")
                if guarded_active:
                    if node.get("concept_gen") is not None:
                        node["concept_gen_active"] = ent.get("concept_gen_active")
                else:
                    node["concept_gen_active"] = ent.get("concept_gen_active")

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def run(self, query, **params):
            self.queries.append((query, params))
            if WRITE_RE.search(query):
                self.write_queries.append(query)
            if "RETURN e.generation AS gen" in query:
                assert params.get("tenant_id") == self.tenant_id, params
                return FakeResult([{"gen": self.generation}])
            if "RETURN c.concept_gen_active AS gen LIMIT 1" in query:
                assert params.get("tenant_id") == self.tenant_id, params
                if self.concept_marker is None:
                    return FakeResult([])
                return FakeResult([{"gen": self.concept_marker}])
            if "RETURN 1 AS hit LIMIT 1" in query:
                assert params.get("tenant_id") == self.tenant_id, params
                donor_gen = params.get("donor_gen")
                stale = False
                for ent in self.artifacts.get("entities", []):
                    cg = ent.get("concept_gen")
                    if cg is not None and cg != donor_gen and ent.get("concept_gen_active", True) is not False:
                        stale = True
                for rel in self.artifacts.get("relations", []):
                    cg = rel.get("concept_gen")
                    if cg is not None and cg != donor_gen and rel.get("concept_gen_active", True) is not False:
                        stale = True
                return FakeResult([{"hit": 1}] if stale else [])
            if "RETURN d.id AS id, d.content AS content, d.metadata AS metadata" in query:
                assert params.get("tenant_id") == self.tenant_id, params
                for source_name, docs in self.docs_by_source.items():
                    if params.get("source_frag") == f'"source": {json.dumps(source_name)}':
                        return FakeResult(docs)
                return FakeResult([])
            if "RETURN DISTINCT e.id AS id" in query:
                assert params.get("tenant_id") == self.tenant_id, params
                entities = self.artifacts.get("entities", [])
                if "donor_gen" in params:
                    entities = [e for e in entities if e.get("concept_gen") == params["donor_gen"]]
                return FakeResult(entities)
            if "RETURN d.id AS doc_id, e.id AS entity_id, r.confidence AS confidence" in query:
                assert params.get("tenant_id") == self.tenant_id, params
                return FakeResult(self.artifacts.get("mentions", []))
            if "RETURN d.id AS doc_id, e.id AS entity_id" in query:
                assert params.get("tenant_id") == self.tenant_id, params
                provenance = self.artifacts.get("provenance", [])
                if "donor_gen" in params:
                    active_ids = {
                        e["id"] for e in self.artifacts.get("entities", [])
                        if e.get("concept_gen") == params["donor_gen"]
                    }
                    provenance = [p for p in provenance if p.get("entity_id") in active_ids]
                return FakeResult(provenance)
            if "RETURN s.id AS source_id" in query:
                assert params.get("tenant_id") == self.tenant_id, params
                relations = self.artifacts.get("relations", [])
                if "donor_gen" in params:
                    relations = [r for r in relations if r.get("concept_gen") == params["donor_gen"]]
                return FakeResult(relations)
            if "RETURN a.id AS doc_id, b.id AS other_id, r.score AS score" in query:
                assert params.get("tenant_id") == self.tenant_id, params
                return FakeResult(self.artifacts.get("similar", []))
            raise AssertionError(f"unexpected query: {query}")

        async def execute_write(self, fn):
            return await fn(CloneTx(self))

    def make_tenant_clone_handler(tenant_id, session, fingerprint="fp-test"):
        handler = gf.make_handler(handler_mod, tenant_id, enable_entity_extraction=False)

        async def noop():
            return None

        async def concept_fingerprint():
            return fingerprint

        handler._ensure_connected = noop
        handler._get_session = lambda: session
        handler._concept_fingerprint = concept_fingerprint
        return handler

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
            "relations": [{
                "source_id": "e1", "source_name": "alice", "source_type": "PERSON",
                "target_id": "e2", "target_name": "bob", "target_type": "PERSON",
                "rel_type": "NEXT_TO", "weight": 1.0,
            }],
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
        assert similar_params == [], similar_params

        concept_artifacts = {
            "entities": [{
                "id": "c1", "name": "concept", "type": "CONCEPT", "types": ["CONCEPT"],
                "metadata": json.dumps({"source_documents": ["d1"], "confidence": 0.0}),
                "concept_gen": "fp-test", "concept_gen_active": None, "embedding": None,
            }],
            "provenance": [{"doc_id": "d1", "entity_id": "c1"}],
            "relations": [{
                "source_id": "c1", "source_name": "concept", "source_type": "CONCEPT",
                "target_id": "e1", "target_name": "alice", "target_type": "PERSON",
                "rel_type": "DESCRIBES",
                "weight": 1.0, "text": "describes", "concept_gen": "fp-test",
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

    async def test_real_clone_uses_donor_handler_and_versioned_names():
        donor_docs = [
            doc_record("d1", "donor.pdf", "Alice met Bob", "good"),
            doc_record("d2", "donor.pdf", "Carol saw Dave", "good"),
        ]
        new_docs = [
            doc_record("n1", "new.pdf", "Alice met Bob", "good"),
            doc_record("n2", "new.pdf", "Carol saw Dave", "good"),
        ]
        spacy_artifacts = {
            "entities": [{
                "id": "e1", "name": "alice", "type": "PERSON", "types": ["PERSON"],
                "metadata": json.dumps({"source_documents": ["d1"], "confidence": 0.9}),
                "embedding": [0.1, 0.2],
            }],
            "mentions": [{"doc_id": "d1", "entity_id": "e1", "confidence": 0.9}],
            "provenance": [{"doc_id": "d1", "entity_id": "e1"}],
            "relations": [{
                "source_id": "e1", "source_name": "alice", "source_type": "PERSON",
                "target_id": "e2", "target_name": "bob", "target_type": "PERSON",
                "rel_type": "NEXT_TO", "weight": 1.0,
            }],
            "similar": [{"doc_id": "d1", "other_id": "d2", "score": 0.9}],
        }
        donor_session = TenantCloneSession(
            "donor_tenant", "v2", {"donor.pdf": donor_docs}, spacy_artifacts,
        )
        source_session = TenantCloneSession(
            "source_tenant", "v1", {"new.pdf": new_docs},
        )
        donor_handler = make_tenant_clone_handler("donor_tenant", donor_session)
        source_handler = make_tenant_clone_handler("source_tenant", source_session)

        result = await handler_mod.GraphRAGHandler.clone_source_graph.__wrapped__(
            source_handler, "donor.pdf", "declarative", None, "new.pdf", "declarative", None,
            phases_mod.GRAPH_SPACY_PHASE, "good", donor_handler=donor_handler,
        )
        assert result == {"processed": 2}, result
        assert donor_session.write_queries == [], donor_session.write_queries
        assert source_session.write_queries, "the clone wrote nothing"
        donor_queries = [q for q, _ in donor_session.queries]
        source_queries = [q for q, _ in source_session.queries]
        donor_names = donor_handler._versioned_names("v2", donor_handler.agent_id)
        source_names = source_handler._versioned_names("v1", source_handler.agent_id)
        assert donor_names["entity_embedding_prop"] != source_names["entity_embedding_prop"]
        assert any("RETURN e.generation AS gen" in q for q in donor_queries), donor_queries
        assert any("RETURN e.generation AS gen" in q for q in source_queries), source_queries
        assert any(donor_names["entity_embedding_prop"] in q for q in donor_queries), donor_queries
        assert any(donor_names["relation"] in q for q in donor_queries), donor_queries
        assert not any(source_names["entity_embedding_prop"] in q for q in donor_queries), donor_queries
        assert any(source_names["entity_embedding_prop"] in q for q in source_queries), source_queries
        assert any(source_names["relation"] in q for q in source_queries), source_queries
        assert not any(donor_names["entity_embedding_prop"] in q for q in source_queries), source_queries
        assert all(
            params.get("tenant_id") == "donor_tenant" for _, params in donor_session.queries
        ), donor_session.queries
        assert all(
            params.get("tenant_id") == "source_tenant" for _, params in source_session.queries
        ), source_session.queries

        concept_artifacts = {
            "entities": [{
                "id": "c1", "name": "concept", "type": "CONCEPT", "types": ["CONCEPT"],
                "metadata": json.dumps({"source_documents": ["d1"], "confidence": 0.0}),
                "concept_gen": "fp-test", "concept_gen_active": None, "embedding": None,
            }],
            "provenance": [{"doc_id": "d1", "entity_id": "c1"}],
            "relations": [{
                "source_id": "c1", "source_name": "concept", "source_type": "CONCEPT",
                "target_id": "e1", "target_name": "alice", "target_type": "PERSON",
                "rel_type": "DESCRIBES",
                "weight": 1.0, "text": "describes", "concept_gen": "fp-test",
            }],
            "similar": [{"doc_id": "d1", "other_id": "d2", "score": 0.9}],
        }
        donor_session = TenantCloneSession(
            "donor_tenant", "v2", {"donor.pdf": donor_docs}, concept_artifacts,
        )
        source_session = TenantCloneSession(
            "source_tenant", "v1", {"new.pdf": new_docs},
        )
        donor_handler = make_tenant_clone_handler("donor_tenant", donor_session)
        source_handler = make_tenant_clone_handler("source_tenant", source_session)

        result = await handler_mod.GraphRAGHandler.clone_source_graph.__wrapped__(
            source_handler, "donor.pdf", "declarative", None, "new.pdf", "declarative", None,
            phases_mod.GRAPH_LLM_PHASE, "good", donor_handler=donor_handler,
        )
        assert result == {"processed": 1}, result
        assert donor_session.write_queries == [], donor_session.write_queries
        assert source_session.write_queries, "the concept clone wrote nothing"
        donor_queries = [q for q, _ in donor_session.queries]
        source_queries = [q for q, _ in source_session.queries]
        donor_names = donor_handler._versioned_names("v2", donor_handler.agent_id)
        source_names = source_handler._versioned_names("v1", source_handler.agent_id)
        assert any(donor_names["entity_embedding_prop"] in q for q in donor_queries), donor_queries
        assert any(donor_names["relation"] in q for q in donor_queries), donor_queries
        assert any(source_names["entity_embedding_prop"] in q for q in source_queries), source_queries
        assert any(source_names["relation"] in q for q in source_queries), source_queries
        assert all(
            params.get("tenant_id") == "donor_tenant" for _, params in donor_session.queries
        ), donor_session.queries
        assert all(
            params.get("tenant_id") == "source_tenant" for _, params in source_session.queries
        ), source_session.queries

    async def test_real_clone_accepts_explicit_generation_names():
        donor_docs = [
            doc_record("d1", "donor.pdf", "Alice met Bob", "good"),
            doc_record("d2", "donor.pdf", "Carol saw Dave", "good"),
        ]
        new_docs = [
            doc_record("n1", "new.pdf", "Alice met Bob", "good"),
            doc_record("n2", "new.pdf", "Carol saw Dave", "good"),
        ]
        artifacts = {
            "entities": [{
                "id": "e1", "name": "alice", "type": "PERSON", "types": ["PERSON"],
                "metadata": json.dumps({"source_documents": ["d1"], "confidence": 0.9}),
                "embedding": [0.1, 0.2],
            }],
            "mentions": [{"doc_id": "d1", "entity_id": "e1", "confidence": 0.9}],
            "provenance": [{"doc_id": "d1", "entity_id": "e1"}],
            "relations": [{
                "source_id": "e1", "source_name": "alice", "source_type": "PERSON",
                "target_id": "e2", "target_name": "bob", "target_type": "PERSON",
                "rel_type": "NEXT_TO", "weight": 1.0,
            }],
            "similar": [{"doc_id": "d1", "other_id": "d2", "score": 0.9}],
        }
        donor_session = TenantCloneSession(
            "donor_tenant", "unused", {"donor.pdf": donor_docs}, artifacts,
        )
        source_session = TenantCloneSession(
            "source_tenant", "unused", {"new.pdf": new_docs},
        )
        donor_handler = make_tenant_clone_handler("donor_tenant", donor_session)
        source_handler = make_tenant_clone_handler("source_tenant", source_session)

        result = await handler_mod.GraphRAGHandler.clone_source_graph.__wrapped__(
            source_handler, "donor.pdf", "declarative", None, "new.pdf", "declarative", None,
            phases_mod.GRAPH_SPACY_PHASE, "good",
            donor_handler=donor_handler, donor_generation="v3", source_generation="v4",
        )
        assert result == {"processed": 2}, result
        donor_queries = [q for q, _ in donor_session.queries]
        source_queries = [q for q, _ in source_session.queries]
        donor_names = donor_handler._versioned_names("v3", donor_handler.agent_id)
        source_names = source_handler._versioned_names("v4", source_handler.agent_id)
        assert not any("RETURN e.generation AS gen" in q for q in donor_queries), donor_queries
        assert not any("RETURN e.generation AS gen" in q for q in source_queries), source_queries
        assert any(donor_names["entity_embedding_prop"] in q for q in donor_queries), donor_queries
        assert any(donor_names["relation"] in q for q in donor_queries), donor_queries
        assert any(source_names["entity_embedding_prop"] in q for q in source_queries), source_queries
        assert any(source_names["relation"] in q for q in source_queries), source_queries

    def entity_hash(name, entity_type, tenant):
        return handler_mod.EntityExtractor.get_entity_hash(name, entity_type, tenant)

    async def test_cross_agent_clone_remaps_entity_ids_metadata_and_similar_edges():
        donor_tenant = "donor_tenant"
        source_tenant = "source_tenant"
        donor_docs = [
            doc_record("d1", "donor.pdf", "Alice met Bob", "good"),
            doc_record("d2", "donor.pdf", "Carol saw Dave", "good"),
        ]
        new_docs = [
            doc_record("n1", "new.pdf", "Alice met Bob", "good"),
            doc_record("n2", "new.pdf", "Carol saw Dave", "good"),
        ]
        donor_alice = entity_hash("alice", "PERSON", donor_tenant)
        donor_bob = entity_hash("bob", "PERSON", donor_tenant)
        donor_carol = entity_hash("carol", "PERSON", donor_tenant)
        donor_shared = entity_hash("shared", "ORG", donor_tenant)
        source_alice = entity_hash("alice", "PERSON", source_tenant)
        source_bob = entity_hash("bob", "PERSON", source_tenant)
        source_carol = entity_hash("carol", "PERSON", source_tenant)
        source_shared = entity_hash("shared", "ORG", source_tenant)
        assert donor_alice != source_alice, "the test needs distinct donor/source hashes"

        spacy_artifacts = {
            "entities": [
                {
                    "id": donor_alice, "name": "alice", "type": "PERSON", "types": ["PERSON"],
                    "metadata": json.dumps({"source_documents": ["d1", "d-other"], "confidence": 0.9}),
                    "embedding": [0.1, 0.2],
                },
                {
                    "id": donor_bob, "name": "bob", "type": "PERSON", "types": ["PERSON"],
                    "metadata": json.dumps({"source_documents": ["d1"], "confidence": 0.8}),
                    "embedding": [0.3, 0.4],
                },
                {
                    "id": donor_carol, "name": "carol", "type": "PERSON", "types": ["PERSON"],
                    "metadata": json.dumps({"source_documents": ["d2"], "confidence": 0.7}),
                    "embedding": [0.5, 0.6],
                },
            ],
            "mentions": [
                {"doc_id": "d1", "entity_id": donor_alice, "confidence": 0.9},
                {"doc_id": "d1", "entity_id": donor_bob, "confidence": 0.8},
                {"doc_id": "d2", "entity_id": donor_carol, "confidence": 0.7},
            ],
            "provenance": [
                {"doc_id": "d1", "entity_id": donor_alice},
                {"doc_id": "d1", "entity_id": donor_bob},
                {"doc_id": "d2", "entity_id": donor_carol},
            ],
            "relations": [
                {
                    "source_id": donor_alice, "source_name": "alice", "source_type": "PERSON",
                    "target_id": donor_bob, "target_name": "bob", "target_type": "PERSON",
                    "rel_type": "NEXT_TO", "weight": 1.0,
                },
                {
                    "source_id": donor_alice, "source_name": "alice", "source_type": "PERSON",
                    "target_id": donor_shared, "target_name": "shared", "target_type": "ORG",
                    "rel_type": "WORKS_AT", "weight": 0.5,
                },
            ],
            "similar": [
                {"doc_id": "d1", "other_id": "d2", "score": 0.9},
                {"doc_id": "d1", "other_id": "d-other", "score": 0.8},
            ],
        }
        donor_session = TenantCloneSession(
            donor_tenant, "v2", {"donor.pdf": donor_docs}, spacy_artifacts,
        )
        source_session = TenantCloneSession(
            source_tenant, "v1", {"new.pdf": new_docs},
            existing_metadata={
                source_alice: json.dumps({"source_documents": ["existing-doc"], "confidence": 0.5}),
            },
        )
        donor_handler = make_tenant_clone_handler(donor_tenant, donor_session)
        source_handler = make_tenant_clone_handler(source_tenant, source_session)

        result = await handler_mod.GraphRAGHandler.clone_source_graph.__wrapped__(
            source_handler, "donor.pdf", "declarative", None, "new.pdf", "declarative", None,
            phases_mod.GRAPH_SPACY_PHASE, "good", donor_handler=donor_handler,
        )
        assert result == {"processed": 5}, result
        assert donor_session.write_queries == [], donor_session.write_queries
        assert source_session.write_queries, "the clone wrote nothing"
        assert all(
            params.get("tenant_id") == donor_tenant for _, params in donor_session.queries
        ), donor_session.queries
        assert all(
            params.get("tenant_id") == source_tenant for _, params in source_session.queries
        ), source_session.queries

        def write_params(marker):
            return [params for q, params in source_session.queries if marker in q]

        entity_writes = write_params("UNWIND $entities AS ent")
        assert entity_writes, source_session.queries
        entities = {ent["id"]: ent for ent in entity_writes[0]["entities"]}
        assert set(entities) == {source_alice, source_bob, source_carol}, entities
        assert not (set(entities) & {donor_alice, donor_bob, donor_carol, donor_shared})
        alice_meta = json.loads(entities[source_alice]["metadata"])
        assert alice_meta["source_documents"] == ["existing-doc", "n1"], alice_meta
        assert alice_meta["confidence"] == 0.9, alice_meta
        assert "d1" not in alice_meta["source_documents"]
        assert "d-other" not in alice_meta["source_documents"]
        bob_meta = json.loads(entities[source_bob]["metadata"])
        assert bob_meta["source_documents"] == ["n1"], bob_meta
        carol_meta = json.loads(entities[source_carol]["metadata"])
        assert carol_meta["source_documents"] == ["n2"], carol_meta

        mention_writes = write_params("UNWIND $mentions AS m")
        assert mention_writes, source_session.queries
        mentions = {(m["doc_id"], m["entity_id"]) for m in mention_writes[0]["mentions"]}
        assert mentions == {
            ("n1", source_alice), ("n1", source_bob), ("n2", source_carol),
        }, mentions

        provenance_writes = write_params("UNWIND $provenance AS p")
        assert provenance_writes, source_session.queries
        provenance = {(p["doc_id"], p["entity_id"]) for p in provenance_writes[0]["provenance"]}
        assert provenance == {
            ("n1", source_alice), ("n1", source_bob), ("n2", source_carol),
        }, provenance

        relation_writes = write_params("UNWIND $relations AS rel")
        assert relation_writes, source_session.queries
        relations = {
            (r["source_id"], r["target_id"], r["rel_type"]): r
            for r in relation_writes[0]["relations"]
        }
        assert set(relations) == {
            (source_alice, source_bob, "NEXT_TO"),
            (source_alice, source_shared, "WORKS_AT"),
        }, relations
        assert all(r["source_files"] == ["new.pdf"] for r in relations.values()), relations
        assert not any(
            donor_id in {r["source_id"], r["target_id"]}
            for r in relations.values()
            for donor_id in (donor_alice, donor_bob, donor_carol, donor_shared)
        )

        similar_writes = write_params("UNWIND $similar AS sim")
        assert similar_writes, source_session.queries
        assert similar_writes[0]["similar"] == [
            {"doc_id": "n1", "other_id": "n2", "score": 0.9}
        ], similar_writes

        meta_reads = [
            params for q, params in source_session.queries
            if "RETURN id AS id, e.metadata AS metadata" in q
        ]
        assert meta_reads and meta_reads[0]["tenant_id"] == source_tenant, meta_reads
        assert set(meta_reads[0]["ids"]) == {source_alice, source_bob, source_carol}

        written = json.dumps([
            params for q, params in source_session.queries if WRITE_RE.search(q)
        ])
        assert donor_tenant not in written, written
        for donor_id in (donor_alice, donor_bob, donor_carol, donor_shared):
            assert donor_id not in written, (donor_id, written)

    async def test_cross_agent_concept_clone_remaps_entity_ids_and_metadata():
        donor_tenant = "donor_tenant"
        source_tenant = "source_tenant"
        donor_fp = "source-fp"
        source_fp = "source-fp"
        donor_docs = [
            doc_record("d1", "donor.pdf", "Alice met Bob", "good"),
            doc_record("d2", "donor.pdf", "Carol saw Dave", "good"),
        ]
        new_docs = [
            doc_record("n1", "new.pdf", "Alice met Bob", "good"),
            doc_record("n2", "new.pdf", "Carol saw Dave", "good"),
        ]
        donor_concept = entity_hash("concept", "CONCEPT", donor_tenant)
        donor_alice = entity_hash("alice", "PERSON", donor_tenant)
        donor_shared = entity_hash("shared", "ORG", donor_tenant)
        source_concept = entity_hash("concept", "CONCEPT", source_tenant)
        source_alice = entity_hash("alice", "PERSON", source_tenant)
        source_shared = entity_hash("shared", "ORG", source_tenant)

        concept_artifacts = {
            "entities": [
                {
                    "id": donor_concept, "name": "concept", "type": "CONCEPT", "types": ["CONCEPT"],
                    "metadata": json.dumps({"source_documents": ["d1", "d-other"], "confidence": 0.0}),
                    "concept_gen": donor_fp, "concept_gen_active": None, "embedding": None,
                },
                {
                    "id": donor_alice, "name": "alice", "type": "PERSON", "types": ["PERSON"],
                    "metadata": json.dumps({"source_documents": ["d1"], "confidence": 0.9}),
                    "concept_gen": donor_fp, "concept_gen_active": None, "embedding": [0.1, 0.2],
                },
            ],
            "provenance": [
                {"doc_id": "d1", "entity_id": donor_concept},
                {"doc_id": "d1", "entity_id": donor_alice},
            ],
            "relations": [
                {
                    "source_id": donor_concept, "source_name": "concept", "source_type": "CONCEPT",
                    "target_id": donor_alice, "target_name": "alice", "target_type": "PERSON",
                    "rel_type": "DESCRIBES", "weight": 1.0, "text": "describes",
                    "concept_gen": donor_fp,
                },
                {
                    "source_id": donor_concept, "source_name": "concept", "source_type": "CONCEPT",
                    "target_id": donor_shared, "target_name": "shared", "target_type": "ORG",
                    "rel_type": "DESCRIBES", "weight": 0.5, "text": "describes shared",
                    "concept_gen": donor_fp,
                },
            ],
            "similar": [
                {"doc_id": "d1", "other_id": "d2", "score": 0.9},
                {"doc_id": "d1", "other_id": "d-other", "score": 0.8},
            ],
        }
        donor_artifacts_before = copy.deepcopy(concept_artifacts)
        donor_session = TenantCloneSession(
            donor_tenant, "v2", {"donor.pdf": donor_docs}, concept_artifacts,
            concept_marker=donor_fp,
        )
        source_session = TenantCloneSession(
            source_tenant, "v1", {"new.pdf": new_docs},
            existing_metadata={
                source_concept: json.dumps({"source_documents": ["existing-concept-doc"], "confidence": 0.0}),
            },
            concept_marker=source_fp,
        )
        donor_handler = make_tenant_clone_handler(donor_tenant, donor_session, fingerprint=donor_fp)
        source_handler = make_tenant_clone_handler(source_tenant, source_session, fingerprint=source_fp)

        result = await handler_mod.GraphRAGHandler.clone_source_graph.__wrapped__(
            source_handler, "donor.pdf", "declarative", None, "new.pdf", "declarative", None,
            phases_mod.GRAPH_LLM_PHASE, "good", donor_handler=donor_handler,
        )
        assert result == {"processed": 2}, result
        assert donor_session.write_queries == [], donor_session.write_queries
        assert source_session.write_queries, "the concept clone wrote nothing"
        assert concept_artifacts == donor_artifacts_before, "the donor artifacts were modified"
        assert await donor_handler._concept_fingerprint() == donor_fp

        def write_params(marker):
            return [params for q, params in source_session.queries if marker in q]

        entity_writes = write_params("UNWIND $entities AS ent")
        assert entity_writes, source_session.queries
        entities = {ent["id"]: ent for ent in entity_writes[0]["entities"]}
        assert set(entities) == {source_concept, source_alice}, entities
        assert not (set(entities) & {donor_concept, donor_alice, donor_shared})
        concept_meta = json.loads(entities[source_concept]["metadata"])
        assert concept_meta["source_documents"] == ["existing-concept-doc", "n1"], concept_meta
        assert all(ent["concept_gen"] == source_fp for ent in entities.values()), entities
        assert all(ent["concept_gen_active"] is None for ent in entities.values()), entities

        provenance_writes = write_params("UNWIND $provenance AS p")
        assert provenance_writes, source_session.queries
        provenance = {(p["doc_id"], p["entity_id"]) for p in provenance_writes[0]["provenance"]}
        assert provenance == {
            ("n1", source_concept), ("n1", source_alice),
        }, provenance

        relation_writes = write_params("UNWIND $relations AS rel")
        assert relation_writes, source_session.queries
        relations = {
            (r["source_id"], r["target_id"], r["rel_type"]): r
            for r in relation_writes[0]["relations"]
        }
        assert set(relations) == {
            (source_concept, source_alice, "DESCRIBES"),
            (source_concept, source_shared, "DESCRIBES"),
        }, relations
        assert all(r["source_files"] == ["new.pdf"] for r in relations.values()), relations
        assert all(r["concept_gen"] == source_fp for r in relations.values()), relations

        # The source marker gate sees the cloned concepts: the active generation is the source fingerprint and every
        # written concept node/edge carries it.
        assert any(
            "RETURN c.concept_gen_active AS gen LIMIT 1" in q for q, _ in source_session.queries
        ), source_session.queries
        active_gen = await source_handler._active_concept_gen()
        assert active_gen == source_fp, active_gen
        assert all(ent["concept_gen"] == active_gen for ent in entities.values()), entities
        assert all(r["concept_gen"] == active_gen for r in relations.values()), relations

        # Only the donor's active generation was read.
        concept_reads = [
            params for q, params in donor_session.queries
            if "e.concept_gen = $donor_gen" in q or "r.concept_gen = $donor_gen" in q
        ]
        assert concept_reads, donor_session.queries
        assert all(params.get("donor_gen") == donor_fp for params in concept_reads), concept_reads

        similar_writes = write_params("UNWIND $similar AS sim")
        assert similar_writes, source_session.queries
        assert similar_writes[0]["similar"] == [
            {"doc_id": "n1", "other_id": "n2", "score": 0.9}
        ], similar_writes

        written = json.dumps([
            params for q, params in source_session.queries if WRITE_RE.search(q)
        ])
        assert donor_tenant not in written, written
        assert source_fp in written, written
        for donor_id in (donor_concept, donor_alice, donor_shared):
            assert donor_id not in written, (donor_id, written)

    def make_concept_clone_case(
        donor_marker=None,
        source_marker=None,
        donor_fp="source-fp",
        source_fp="source-fp",
        donor_concept_gen=None,
        donor_concept_gen_active=None,
        extra_entities=None,
        extra_relations=None,
    ):
        donor_tenant = "donor_tenant"
        source_tenant = "source_tenant"
        donor_docs = [doc_record("d1", "donor.pdf", "Alice met Bob", "good")]
        new_docs = [doc_record("n1", "new.pdf", "Alice met Bob", "good")]
        donor_concept = entity_hash("concept", "CONCEPT", donor_tenant)
        donor_alice = entity_hash("alice", "PERSON", donor_tenant)
        source_concept = entity_hash("concept", "CONCEPT", source_tenant)
        source_alice = entity_hash("alice", "PERSON", source_tenant)
        cg = donor_concept_gen if donor_concept_gen is not None else donor_fp
        concept_artifacts = {
            "entities": [
                {
                    "id": donor_concept, "name": "concept", "type": "CONCEPT", "types": ["CONCEPT"],
                    "metadata": json.dumps({"source_documents": ["d1"], "confidence": 0.0}),
                    "concept_gen": cg, "concept_gen_active": donor_concept_gen_active, "embedding": None,
                },
                {
                    "id": donor_alice, "name": "alice", "type": "PERSON", "types": ["PERSON"],
                    "metadata": json.dumps({"source_documents": ["d1"], "confidence": 0.9}),
                    "concept_gen": cg, "concept_gen_active": donor_concept_gen_active, "embedding": [0.1, 0.2],
                },
            ],
            "provenance": [
                {"doc_id": "d1", "entity_id": donor_concept},
                {"doc_id": "d1", "entity_id": donor_alice},
            ],
            "relations": [
                {
                    "source_id": donor_concept, "source_name": "concept", "source_type": "CONCEPT",
                    "target_id": donor_alice, "target_name": "alice", "target_type": "PERSON",
                    "rel_type": "DESCRIBES", "weight": 1.0, "text": "describes",
                    "concept_gen": cg,
                },
            ],
            "similar": [],
        }
        if extra_entities:
            concept_artifacts["entities"].extend(extra_entities)
        if extra_relations:
            concept_artifacts["relations"].extend(extra_relations)
        donor_session = TenantCloneSession(
            donor_tenant, "v2", {"donor.pdf": donor_docs}, concept_artifacts,
            concept_marker=donor_marker,
        )
        source_session = TenantCloneSession(
            source_tenant, "v1", {"new.pdf": new_docs},
            concept_marker=source_marker,
        )
        donor_handler = make_tenant_clone_handler(donor_tenant, donor_session, fingerprint=donor_fp)
        source_handler = make_tenant_clone_handler(source_tenant, source_session, fingerprint=source_fp)
        return {
            "donor_tenant": donor_tenant,
            "source_tenant": source_tenant,
            "donor_session": donor_session,
            "source_session": source_session,
            "donor_handler": donor_handler,
            "source_handler": source_handler,
            "concept_artifacts": concept_artifacts,
            "donor_concept": donor_concept,
            "donor_alice": donor_alice,
            "source_concept": source_concept,
            "source_alice": source_alice,
        }

    async def test_cross_agent_concept_clone_source_marker_states():
        for source_marker in (None, "source-fp"):
            case = make_concept_clone_case(source_marker=source_marker)
            result = await handler_mod.GraphRAGHandler.clone_source_graph.__wrapped__(
                case["source_handler"], "donor.pdf", "declarative", None, "new.pdf", "declarative", None,
                phases_mod.GRAPH_LLM_PHASE, "good", donor_handler=case["donor_handler"],
            )
            assert result == {"processed": 1}, (source_marker, result)
            assert case["donor_session"].write_queries == []
            assert case["source_session"].write_queries
            active_gen = await case["source_handler"]._active_concept_gen()
            assert active_gen == "source-fp", (source_marker, active_gen)
            entity_writes = [
                params for q, params in case["source_session"].queries
                if "UNWIND $entities AS ent" in q
            ]
            assert entity_writes
            assert all(
                ent["concept_gen"] == active_gen and ent["concept_gen_active"] is None
                for ent in entity_writes[0]["entities"]
            ), entity_writes

        # A different source marker hides the source fingerprint: fall back to processing (None), no writes.
        case = make_concept_clone_case(source_marker="other-gen")
        result = await handler_mod.GraphRAGHandler.clone_source_graph.__wrapped__(
            case["source_handler"], "donor.pdf", "declarative", None, "new.pdf", "declarative", None,
            phases_mod.GRAPH_LLM_PHASE, "good", donor_handler=case["donor_handler"],
        )
        assert result is None, result
        assert case["donor_session"].write_queries == []
        assert case["source_session"].write_queries == []

    async def test_cross_agent_concept_clone_rejects_stale_donor_generation():
        # Donor marker differs from the donor fingerprint: the donor's active concepts are stale.
        case = make_concept_clone_case(donor_marker="old-gen")
        try:
            await handler_mod.GraphRAGHandler.clone_source_graph.__wrapped__(
                case["source_handler"], "donor.pdf", "declarative", None, "new.pdf", "declarative", None,
                phases_mod.GRAPH_LLM_PHASE, "good", donor_handler=case["donor_handler"],
            )
        except ReuseStale:
            pass
        else:
            raise AssertionError("stale donor marker did not raise ReuseStale")
        assert case["donor_session"].write_queries == []
        assert case["source_session"].write_queries == []

        # Donor marker absent but visible concepts tagged with another generation: stale too.
        case = make_concept_clone_case(donor_concept_gen="old-gen")
        try:
            await handler_mod.GraphRAGHandler.clone_source_graph.__wrapped__(
                case["source_handler"], "donor.pdf", "declarative", None, "new.pdf", "declarative", None,
                phases_mod.GRAPH_LLM_PHASE, "good", donor_handler=case["donor_handler"],
            )
        except ReuseStale:
            pass
        else:
            raise AssertionError("stale donor concepts did not raise ReuseStale")
        assert case["donor_session"].write_queries == []
        assert case["source_session"].write_queries == []

    async def test_cross_agent_concept_clone_rejects_donor_with_different_fingerprint():
        # The donor's concepts are current for donor_fp, but donor_fp != source_fp: the donor was
        # extracted under different concept settings/LLM and must not be copied.
        case = make_concept_clone_case(
            donor_marker="donor-fp",
            source_marker="source-fp",
            donor_fp="donor-fp",
            source_fp="source-fp",
        )
        donor_artifacts_before = copy.deepcopy(case["concept_artifacts"])
        try:
            await handler_mod.GraphRAGHandler.clone_source_graph.__wrapped__(
                case["source_handler"], "donor.pdf", "declarative", None, "new.pdf", "declarative", None,
                phases_mod.GRAPH_LLM_PHASE, "good", donor_handler=case["donor_handler"],
            )
        except ReuseStale:
            pass
        else:
            raise AssertionError("a donor with a different concept fingerprint did not raise ReuseStale")
        assert case["donor_session"].write_queries == []
        assert case["source_session"].write_queries == []
        assert case["concept_artifacts"] == donor_artifacts_before, "the donor artifacts were modified"

    async def test_cross_agent_concept_clone_preserves_ner_owned_entity_untagged():
        # A pre-existing NER-owned entity (concept_gen NULL) in the source tenant must stay
        # untagged: the clone retags only nodes that already carry a concept_gen, matching
        # _store_concept_relations.
        case = make_concept_clone_case(
            donor_marker="source-fp",
            source_marker="source-fp",
        )
        case["source_session"].existing_metadata[case["source_alice"]] = json.dumps(
            {"source_documents": ["existing-ner-doc"], "confidence": 0.9}
        )
        case["source_session"].entities[case["source_alice"]] = {
            "concept_gen": None, "concept_gen_active": None,
        }
        case["source_session"].entities[case["source_concept"]] = {
            "concept_gen": "old-gen", "concept_gen_active": False,
        }
        result = await handler_mod.GraphRAGHandler.clone_source_graph.__wrapped__(
            case["source_handler"], "donor.pdf", "declarative", None, "new.pdf", "declarative", None,
            phases_mod.GRAPH_LLM_PHASE, "good", donor_handler=case["donor_handler"],
        )
        assert result == {"processed": 1}, result
        entity_writes = [
            (q, params) for q, params in case["source_session"].queries
            if "UNWIND $entities AS ent" in q
        ]
        assert entity_writes, case["source_session"].queries
        query, params = entity_writes[0]
        on_match = query.split("ON MATCH SET", 1)[1]
        assert (
            "e.concept_gen = CASE WHEN e.concept_gen IS NOT NULL THEN ent.concept_gen ELSE e.concept_gen END"
            in on_match
        ), on_match
        assert (
            "e.concept_gen_active = CASE WHEN e.concept_gen IS NOT NULL THEN ent.concept_gen_active ELSE e.concept_gen_active END"
            in on_match
        ), on_match
        assert "e.concept_gen = ent.concept_gen," not in on_match, on_match
        assert "e.concept_gen_active = ent.concept_gen_active," not in on_match, on_match
        # The pre-existing NER-owned entity is in the write batch (metadata merged) and stays
        # untagged; a pre-existing concept-owned entity is retagged to the source generation.
        ner_entity = next(ent for ent in params["entities"] if ent["id"] == case["source_alice"])
        assert json.loads(ner_entity["metadata"])["source_documents"] == ["existing-ner-doc", "n1"]
        assert ner_entity["concept_gen"] == "source-fp"
        assert ner_entity["concept_gen_active"] is None
        assert case["source_session"].entities[case["source_alice"]] == {
            "concept_gen": None, "concept_gen_active": None,
        }
        assert case["source_session"].entities[case["source_concept"]] == {
            "concept_gen": "source-fp", "concept_gen_active": None,
        }

    async def test_cross_agent_concept_clone_reads_only_active_generation():
        donor_tenant = "donor_tenant"
        source_tenant = "source_tenant"
        donor_fp = "source-fp"
        source_fp = "source-fp"
        donor_old = entity_hash("oldconcept", "CONCEPT", donor_tenant)
        source_old = entity_hash("oldconcept", "CONCEPT", source_tenant)
        donor_alice = entity_hash("alice", "PERSON", donor_tenant)
        source_alice = entity_hash("alice", "PERSON", source_tenant)
        case = make_concept_clone_case(
            donor_marker=donor_fp,
            source_marker=source_fp,
            donor_fp=donor_fp,
            source_fp=source_fp,
            extra_entities=[{
                "id": donor_old, "name": "oldconcept", "type": "CONCEPT", "types": ["CONCEPT"],
                "metadata": json.dumps({"source_documents": ["d1"], "confidence": 0.0}),
                "concept_gen": "old-gen", "concept_gen_active": False, "embedding": None,
            }],
            extra_relations=[{
                "source_id": donor_old, "source_name": "oldconcept", "source_type": "CONCEPT",
                "target_id": donor_alice, "target_name": "alice", "target_type": "PERSON",
                "rel_type": "DESCRIBES", "weight": 1.0, "text": "old",
                "concept_gen": "old-gen", "concept_gen_active": False,
            }],
        )
        result = await handler_mod.GraphRAGHandler.clone_source_graph.__wrapped__(
            case["source_handler"], "donor.pdf", "declarative", None, "new.pdf", "declarative", None,
            phases_mod.GRAPH_LLM_PHASE, "good", donor_handler=case["donor_handler"],
        )
        assert result == {"processed": 1}, result
        entity_writes = [
            params for q, params in case["source_session"].queries
            if "UNWIND $entities AS ent" in q
        ]
        assert entity_writes
        written_ids = {ent["id"] for ent in entity_writes[0]["entities"]}
        assert source_old not in written_ids, written_ids
        assert source_alice in written_ids, written_ids
        relation_writes = [
            params for q, params in case["source_session"].queries
            if "UNWIND $relations AS rel" in q
        ]
        assert relation_writes
        assert all(
            r["source_id"] != source_old and r["target_id"] != source_old
            for r in relation_writes[0]["relations"]
        ), relation_writes
        assert all(
            r["concept_gen"] == source_fp for r in relation_writes[0]["relations"]
        ), relation_writes

    async def test_cross_agent_concept_clone_does_not_copy_donor_concept_gen_active():
        case = make_concept_clone_case(
            donor_marker="source-fp",
            source_marker="source-fp",
            donor_concept_gen_active=False,
        )
        result = await handler_mod.GraphRAGHandler.clone_source_graph.__wrapped__(
            case["source_handler"], "donor.pdf", "declarative", None, "new.pdf", "declarative", None,
            phases_mod.GRAPH_LLM_PHASE, "good", donor_handler=case["donor_handler"],
        )
        assert result == {"processed": 1}, result
        entity_writes = [
            params for q, params in case["source_session"].queries
            if "UNWIND $entities AS ent" in q
        ]
        assert entity_writes
        assert all(
            ent["concept_gen_active"] is None for ent in entity_writes[0]["entities"]
        ), entity_writes

    async def test_different_llm_identities_change_reuse_key_and_fingerprint_no_copy():
        def handler_with_identity(identity):
            handler = gf.make_handler(handler_mod, "agent_test")

            async def _identity():
                return identity

            handler._resolve_agent_llm_identity = _identity
            return handler

        donor_handler = handler_with_identity("OpenRouterConfig:model-a")
        source_handler = handler_with_identity("OpenRouterConfig:model-b")
        donor_fp = await donor_handler._concept_fingerprint()
        source_fp = await source_handler._concept_fingerprint()
        assert donor_fp != source_fp, (donor_fp, source_fp)

        phase = phases_mod.GraphConceptPhase()
        phase.upstream_reuse_keys = {
            "parsing_chunking": "p", "embedding": "e", "graph_spacy_extraction": "s",
        }
        donor_cat = gf.FakeCat("agent_test", donor_handler, main)
        source_cat = gf.FakeCat("agent_test", source_handler, main)
        donor_key = await phase.reuse_key(IngestionSource("agent_test", None, "a.pdf"), donor_cat)
        source_key = await phase.reuse_key(IngestionSource("agent_test", None, "b.pdf"), source_cat)
        assert donor_key is not None and source_key is not None
        assert donor_key != source_key, (donor_key, source_key)
        # The engine looks the donor up under the source's reuse key: a different key means no copy (verified
        # end-to-end by test_different_llm_identities_do_not_copy_across_agents).

    async def test_different_llm_identities_do_not_copy_across_agents():
        from cat.db import models
        from cat.db.cruds import settings as crud_settings

        async with Env() as donor_env, Env() as source_env:
            await crud_settings.upsert_setting_by_category(
                donor_env.agent,
                models.Setting(name="OpenRouterConfig", value={"model": "model-a"}, category="llm"),
            )
            await crud_settings.upsert_setting_by_category(
                source_env.agent,
                models.Setting(name="OpenRouterConfig", value={"model": "model-b"}, category="llm"),
            )
            donor_fp = await handler_mod.GraphRAGHandler._concept_fingerprint(donor_env.handler)
            source_fp = await handler_mod.GraphRAGHandler._concept_fingerprint(source_env.handler)
            assert donor_fp != source_fp, (donor_fp, source_fp)

            row_a = await donor_env.upload("a.pdf", ["Alice met Bob"])
            assert row_a["status"] == "completed", row_a
            before_donor = snapshot_store(donor_env.store)
            source_env.cat.lizard = FakeLizard({donor_env.agent: donor_env.cat})

            row_b = await source_env.upload("b.pdf", ["Alice met Bob"])
            assert row_b["status"] == "completed", row_b
            assert source_env.concept_calls == ["b.pdf"], source_env.concept_calls
            source_ids = source_env.store.scoped_doc_ids("b.pdf", gf.DECLARATIVE, None)
            assert any(
                e == "C:Alice" for d, e in source_env.store.provenance if d in source_ids
            ), source_env.store.provenance
            assert snapshot_store(donor_env.store) == before_donor, "the donor graph was modified"

    async def test_cross_agent_clone_drops_unmapped_similar_and_unknown_relation_endpoint():
        donor_tenant = "donor_tenant"
        source_tenant = "source_tenant"
        donor_docs = [doc_record("d1", "donor.pdf", "Alice met Bob", "good")]
        new_docs = [doc_record("n1", "new.pdf", "Alice met Bob", "good")]
        donor_alice = entity_hash("alice", "PERSON", donor_tenant)
        donor_shared = entity_hash("shared", "ORG", donor_tenant)
        source_alice = entity_hash("alice", "PERSON", source_tenant)
        source_shared = entity_hash("shared", "ORG", source_tenant)

        artifacts = {
            "entities": [{
                "id": donor_alice, "name": "alice", "type": "PERSON", "types": ["PERSON"],
                "metadata": json.dumps({"source_documents": ["d1"], "confidence": 0.9}),
                "embedding": [0.1, 0.2],
            }],
            "mentions": [{"doc_id": "d1", "entity_id": donor_alice, "confidence": 0.9}],
            "provenance": [{"doc_id": "d1", "entity_id": donor_alice}],
            "relations": [
                {
                    "source_id": donor_alice, "source_name": "alice", "source_type": "PERSON",
                    "target_id": donor_shared, "target_name": "shared", "target_type": "ORG",
                    "rel_type": "WORKS_AT", "weight": 0.5,
                },
                {
                    "source_id": donor_alice, "source_name": "alice", "source_type": "PERSON",
                    "target_id": "unknown-endpoint", "target_name": None, "target_type": None,
                    "rel_type": "NEXT_TO", "weight": 1.0,
                },
            ],
            "similar": [{"doc_id": "d1", "other_id": "d-other", "score": 0.9}],
        }
        donor_session = TenantCloneSession(
            donor_tenant, "v2", {"donor.pdf": donor_docs}, artifacts,
        )
        source_session = TenantCloneSession(
            source_tenant, "v1", {"new.pdf": new_docs},
        )
        donor_handler = make_tenant_clone_handler(donor_tenant, donor_session)
        source_handler = make_tenant_clone_handler(source_tenant, source_session)

        result = await handler_mod.GraphRAGHandler.clone_source_graph.__wrapped__(
            source_handler, "donor.pdf", "declarative", None, "new.pdf", "declarative", None,
            phases_mod.GRAPH_SPACY_PHASE, "good", donor_handler=donor_handler,
        )
        assert result == {"processed": 2}, result
        assert donor_session.write_queries == [], donor_session.write_queries
        assert source_session.write_queries, "the clone wrote nothing"

        relation_writes = [
            params for q, params in source_session.queries if "UNWIND $relations AS rel" in q
        ]
        assert relation_writes, source_session.queries
        relations = relation_writes[0]["relations"]
        assert relations == [{
            "source_id": source_alice,
            "target_id": source_shared,
            "rel_type": "WORKS_AT",
            "weight": 0.5,
            "source_files": ["new.pdf"],
        }], relations
        assert not any(
            "UNWIND $similar AS sim" in q for q, _ in source_session.queries
        ), "an unmapped donor SIMILAR_TO endpoint leaked into the source graph"
        written = json.dumps([
            params for q, params in source_session.queries if WRITE_RE.search(q)
        ])
        assert "d-other" not in written, written
        assert "unknown-endpoint" not in written, written
        assert donor_tenant not in written, written

    async def test_cross_agent_spacy_clone_removes_stale_concept_generation():
        # A spaCy clone must clear any LLM-owned concept_gen markers on matched entities,
        # matching the spaCy batch write contract, so it never resurrects a stale generation.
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
            "relations": [],
            "similar": [],
        }
        donor_session = TenantCloneSession(
            "donor_tenant", "v2", {"donor.pdf": donor_docs}, artifacts,
        )
        source_alice = entity_hash("alice", "PERSON", "source_tenant")
        source_session = TenantCloneSession(
            "source_tenant", "v1", {"new.pdf": new_docs},
            existing_entities={
                source_alice: {"concept_gen": "stale-gen", "concept_gen_active": False},
            },
        )
        donor_handler = make_tenant_clone_handler("donor_tenant", donor_session)
        source_handler = make_tenant_clone_handler("source_tenant", source_session)
        result = await handler_mod.GraphRAGHandler.clone_source_graph.__wrapped__(
            source_handler, "donor.pdf", "declarative", None, "new.pdf", "declarative", None,
            phases_mod.GRAPH_SPACY_PHASE, "good", donor_handler=donor_handler,
        )
        assert result == {"processed": 1}, result
        entity_writes = [
            q for q, _ in source_session.queries if "UNWIND $entities AS ent" in q
        ]
        assert entity_writes, source_session.queries
        assert "REMOVE e.concept_gen, e.concept_gen_active" in entity_writes[0], entity_writes[0]
        assert source_session.entities[source_alice] == {}, source_session.entities

    async def test_cross_agent_spacy_clone_rejects_donor_with_different_spacy_settings():
        for attr, value in (
            ("_spacy_models", {"en": "en_core_web_lg"}),
            ("_enable_entity_extraction", True),
            ("_enable_concept_relations", False),
        ):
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
                "relations": [],
                "similar": [],
            }
            donor_session = TenantCloneSession(
                "donor_tenant", "v2", {"donor.pdf": donor_docs}, artifacts,
            )
            source_session = TenantCloneSession(
                "source_tenant", "v1", {"new.pdf": new_docs},
            )
            donor_handler = make_tenant_clone_handler("donor_tenant", donor_session)
            source_handler = make_tenant_clone_handler("source_tenant", source_session)
            setattr(donor_handler, attr, value)
            try:
                await handler_mod.GraphRAGHandler.clone_source_graph.__wrapped__(
                    source_handler, "donor.pdf", "declarative", None, "new.pdf", "declarative", None,
                    phases_mod.GRAPH_SPACY_PHASE, "good", donor_handler=donor_handler,
                )
            except ReuseStale:
                pass
            else:
                raise AssertionError(f"a donor with different {attr} did not raise ReuseStale")
            assert donor_session.write_queries == []
            assert source_session.write_queries == []
            assert not any(
                "RETURN DISTINCT e.id AS id" in q for q, _ in donor_session.queries
            ), "the stale donor artifacts were read"

    # ── cross-agent copy: donor handler resolution and read/write separation ─
    class FakeLizard:
        """The source agent's lizard: resolves the donor agent's CheshireCat by id."""

        def __init__(self, cats):
            self.cats = cats

        async def get_cheshire_cat(self, agent_id):
            return self.cats.get(agent_id)

    def snapshot_store(store):
        return {
            "docs": copy.deepcopy(store.docs),
            "mentions": set(store.mentions),
            "provenance": set(store.provenance),
            "entities": copy.deepcopy(store.entities),
            "related": {k: set(v) for k, v in store.related.items()},
            "similar": set(store.similar),
            "writes": list(store.writes),
            "purges": list(store.purges),
        }

    def donor_doc_and_hash(env, name):
        ids = env.store.scoped_doc_ids(name, gf.DECLARATIVE, None)
        assert ids, f"no documents for {name}"
        doc = env.store.docs[next(iter(ids))]
        return doc, doc["metadata"]["hash"]

    def add_source_doc(env, name, content, file_hash):
        env.store.docs[f"{name}-doc-0"] = {
            "collection": gf.DECLARATIVE,
            "content": content,
            "metadata": {"source": name, "chunk_index": 0, "hash": file_hash},
            "vector": [1.0, 1.0],
        }
        env.rh._pending_chunks = (
            name,
            [LangChainDocument(page_content=content, metadata={"hash": file_hash})],
            [],
            content.encode(),
        )

    async def test_cross_agent_spacy_clone_copies_donor_graph_and_leaves_donor_untouched():
        async with Env() as donor_env, Env() as source_env:
            row = await donor_env.upload("a.pdf", ["Alice met Bob and Carol"])
            assert row["status"] == "completed", row
            donor_doc, hash_a = donor_doc_and_hash(donor_env, "a.pdf")
            add_source_doc(source_env, "b.pdf", donor_doc["content"], hash_a)
            source_env.cat.lizard = FakeLizard({donor_env.agent: donor_env.cat})
            before = snapshot_store(donor_env.store)

            donor = ReuseDonor(donor_env.agent, None, "a.pdf")
            source = IngestionSource(source_env.agent, None, "b.pdf")
            result = await phases_mod.GraphSpacyPhase().copy(donor, source, source_env.cat)
            assert result is not None and result.status == "done", result
            assert snapshot_store(donor_env.store) == before, "the donor graph was modified"

            source_ids = source_env.store.scoped_doc_ids("b.pdf", gf.DECLARATIVE, None)
            assert source_ids == {"b.pdf-doc-0"}, source_ids
            assert source_env.store.actual_for(source_ids, "b.pdf") == source_env.store.expected_for(
                source_ids, False,
            )
            assert source_ids <= source_env.store.similar
            assert any(
                "clone source graph for 'b.pdf'" in w[0] for w in source_env.store.writes
            ), source_env.store.writes

    async def test_cross_agent_copy_returns_none_without_usable_donor_handler():
        async with Env() as donor_env, Env() as source_env:
            row = await donor_env.upload("a.pdf", ["Alice met Bob"])
            assert row["status"] == "completed", row
            donor_doc, hash_a = donor_doc_and_hash(donor_env, "a.pdf")
            add_source_doc(source_env, "b.pdf", donor_doc["content"], hash_a)
            donor = ReuseDonor(donor_env.agent, None, "a.pdf")
            source = IngestionSource(source_env.agent, None, "b.pdf")
            before_donor = snapshot_store(donor_env.store)

            for phase_class in (phases_mod.GraphSpacyPhase, phases_mod.GraphConceptPhase):
                phase = phase_class()

                # missing lizard
                source_env.cat.lizard = None
                assert await phase.copy(donor, source, source_env.cat) is None

                # missing donor cat (lizard returns None)
                source_env.cat.lizard = FakeLizard({})
                assert await phase.copy(donor, source, source_env.cat) is None

                # lizard failure (unknown agent)
                class RaisingLizard:
                    async def get_cheshire_cat(self, agent_id):
                        raise RuntimeError("unknown agent")

                source_env.cat.lizard = RaisingLizard()
                assert await phase.copy(donor, source, source_env.cat) is None

                # donor cat without a vector memory handler
                source_env.cat.lizard = FakeLizard({
                    donor_env.agent: types.SimpleNamespace(),
                })
                assert await phase.copy(donor, source, source_env.cat) is None

                # donor handler is not GraphRAG
                source_env.cat.lizard = FakeLizard({
                    donor_env.agent: types.SimpleNamespace(vector_memory_handler=object()),
                })
                assert await phase.copy(donor, source, source_env.cat) is None

            assert source_env.store.writes == [], source_env.store.writes
            assert snapshot_store(donor_env.store) == before_donor, "the donor graph was modified"

    async def test_cross_agent_stale_donor_hash_raises_and_writes_nothing():
        async with Env() as donor_env, Env() as source_env:
            row = await donor_env.upload("a.pdf", ["Alice met Bob"])
            assert row["status"] == "completed", row
            donor_doc, hash_a = donor_doc_and_hash(donor_env, "a.pdf")
            add_source_doc(source_env, "b.pdf", donor_doc["content"], hash_a)
            source_env.cat.lizard = FakeLizard({donor_env.agent: donor_env.cat})
            for doc_id in donor_env.store.scoped_doc_ids("a.pdf", gf.DECLARATIVE, None):
                donor_env.store.docs[doc_id]["metadata"]["hash"] = "stale"
            before_donor = snapshot_store(donor_env.store)

            donor = ReuseDonor(donor_env.agent, None, "a.pdf")
            source = IngestionSource(source_env.agent, None, "b.pdf")
            for phase_class in (phases_mod.GraphSpacyPhase, phases_mod.GraphConceptPhase):
                try:
                    await phase_class().copy(donor, source, source_env.cat)
                except ReuseStale:
                    pass
                else:
                    raise AssertionError(f"{phase_class.__name__}.copy did not raise ReuseStale")
            assert source_env.store.writes == [], source_env.store.writes
            assert snapshot_store(donor_env.store) == before_donor, "the donor graph was modified"

    async def test_cross_agent_missing_lizard_falls_through_to_process():
        async with Env() as donor_env, Env() as source_env:
            row_a = await donor_env.upload("a.pdf", ["Alice met Bob"])
            assert row_a["status"] == "completed", row_a
            before_donor = snapshot_store(donor_env.store)
            source_env.cat.lizard = None
            row_b = await source_env.upload("b.pdf", ["Alice met Bob"])
            assert row_b["status"] == "completed", row_b
            assert source_env.concept_calls == ["b.pdf"], source_env.concept_calls
            ids_b = source_env.store.scoped_doc_ids("b.pdf", gf.DECLARATIVE, None)
            assert ids_b
            assert source_env.store.actual_for(ids_b, "b.pdf") == source_env.store.expected_for(ids_b, True)
            assert snapshot_store(donor_env.store) == before_donor, "the donor graph was modified"

    async def test_cross_agent_copy_keeps_the_donor_cat_alive_while_cloning():
        async with Env() as donor_env, Env() as source_env:
            row = await donor_env.upload("a.pdf", ["Alice met Bob"])
            assert row["status"] == "completed", row
            donor_doc, hash_a = donor_doc_and_hash(donor_env, "a.pdf")
            add_source_doc(source_env, "b.pdf", donor_doc["content"], hash_a)

            donor_handler = donor_env.handler
            donor_handler.closed = False
            original_clone = source_env.handler.clone_source_graph

            async def guarded_clone(*args, **kwargs):
                if donor_handler.closed:
                    raise RuntimeError("Neo4j driver not initialized")
                return await original_clone(*args, **kwargs)

            source_env.handler.clone_source_graph = guarded_clone

            class FinalizingDonorCat:
                """A donor cat whose finalizer closes its handler, like CheshireCat.__del__ -> shutdown()."""

                def __init__(self, handler):
                    self.agent_key = donor_env.agent
                    self.vector_memory_handler = handler

                def __del__(self):
                    self.vector_memory_handler.closed = True

            class FinalizingLizard:
                async def get_cheshire_cat(self, agent_id):
                    assert agent_id == donor_env.agent
                    # The only reference to the donor cat: dropping it here triggers __del__ immediately.
                    return FinalizingDonorCat(donor_handler)

            source_env.cat.lizard = FinalizingLizard()
            before = snapshot_store(donor_env.store)

            donor = ReuseDonor(donor_env.agent, None, "a.pdf")
            source = IngestionSource(source_env.agent, None, "b.pdf")
            result = await phases_mod.GraphSpacyPhase().copy(donor, source, source_env.cat)

            assert result is not None and result.status == "done", result
            assert snapshot_store(donor_env.store) == before, "the donor graph was modified"
            source_ids = source_env.store.scoped_doc_ids("b.pdf", gf.DECLARATIVE, None)
            assert source_ids == {"b.pdf-doc-0"}, source_ids
            assert source_env.store.actual_for(source_ids, "b.pdf") == source_env.store.expected_for(
                source_ids, False,
            )

    async def manual_qa():
        async with Env() as env:
            phase = phases_mod.GraphSpacyPhase()
            source = IngestionSource(env.agent, None, "h.pdf")
            env.rh._pending_chunks = None
            reads = []
            original_get = env.handler.get_all_tenant_points

            async def spy_get(collection_name, limit=None, offset=None, metadata=None, with_vectors=True):
                reads.append((limit, offset, with_vectors))
                return await original_get(
                    collection_name, limit=limit, offset=offset, metadata=metadata,
                    with_vectors=with_vectors,
                )

            env.handler.get_all_tenant_points = spy_get
            payload_calls = []
            read_chunks_calls = []
            original_payload = chunks.read_chunks_payload
            original_read_chunks = chunks.read_chunks

            def spy_payload(*args, **kwargs):
                payload_calls.append(args)
                return original_payload(*args, **kwargs)

            def spy_read_chunks(*args, **kwargs):
                read_chunks_calls.append(args)
                return original_read_chunks(*args, **kwargs)

            chunks.read_chunks_payload = spy_payload
            chunks.read_chunks = spy_read_chunks
            old_batch = os.environ.get("CAT_INGESTION_POINT_BATCH_SIZE")
            os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = "1"
            try:
                docs = [LangChainDocument(page_content="hello", metadata={"hash": "hash-file"})]
                chunks.write_chunks(env.cat.file_manager, env.agent, None, "f.pdf", docs, [])
                file_source = IngestionSource(env.agent, None, "f.pdf")
                file_hash = await phase._source_hash(file_source, env.cat, env.handler)
                file_reads = list(reads)
                reads.clear()
                env.store.docs["h1"] = {
                    "collection": gf.DECLARATIVE,
                    "content": "first",
                    "metadata": {"source": "h.pdf", "chunk_index": 0},
                    "vector": [1.0, 1.0],
                }
                env.store.docs["h2"] = {
                    "collection": gf.DECLARATIVE,
                    "content": "second",
                    "metadata": {"source": "h.pdf", "chunk_index": 1, "hash": "hash-2"},
                    "vector": [1.0, 1.0],
                }
                env.store.docs["h3"] = {
                    "collection": gf.DECLARATIVE,
                    "content": "third",
                    "metadata": {"source": "h.pdf", "chunk_index": 2, "hash": "hash-3"},
                    "vector": [1.0, 1.0],
                }
                point_hash = await phase._source_hash(source, env.cat, env.handler)
                point_reads = list(reads)
            finally:
                chunks.read_chunks_payload = original_payload
                chunks.read_chunks = original_read_chunks
                if old_batch is None:
                    os.environ.pop("CAT_INGESTION_POINT_BATCH_SIZE", None)
                else:
                    os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = old_batch
            print("MANUAL QA _source_hash")
            print(f"  file_payload_hash={file_hash}")
            print(f"  file_payload_read_chunks_payload_calls={len(payload_calls)}")
            print(f"  file_payload_read_chunks_calls={len(read_chunks_calls)}")
            print(f"  file_payload_point_reads={file_reads}")
            print(f"  point_fallback_hash={point_hash}")
            print(f"  point_fallback_read_limits={point_reads}")
            print(f"  point_fallback_all_limits_finite={all(limit is not None for limit, _o, _v in point_reads)}")
            print(f"  point_fallback_all_no_vectors={all(v is False for _l, _o, v in point_reads)}")
            print(f"  point_fallback_read_chunks_calls={len(read_chunks_calls)}")

    async def adversarial():
        async with Env() as env:
            phase = phases_mod.GraphSpacyPhase()
            env.rh._pending_chunks = None
            reads = []
            original_get = env.handler.get_all_tenant_points

            async def spy_get(collection_name, limit=None, offset=None, metadata=None, with_vectors=True):
                reads.append((limit, offset, with_vectors))
                return await original_get(
                    collection_name, limit=limit, offset=offset, metadata=metadata,
                    with_vectors=with_vectors,
                )

            env.handler.get_all_tenant_points = spy_get
            old_batch = os.environ.get("CAT_INGESTION_POINT_BATCH_SIZE")
            os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = "1"
            try:
                print("ADVERSARIAL malformed input: missing chunks file")
                source = IngestionSource(env.agent, None, "missing.pdf")
                env.store.docs["m1"] = {
                    "collection": gf.DECLARATIVE,
                    "content": "first",
                    "metadata": {"source": "missing.pdf", "chunk_index": 0},
                    "vector": [1.0, 1.0],
                }
                env.store.docs["m2"] = {
                    "collection": gf.DECLARATIVE,
                    "content": "second",
                    "metadata": {"source": "missing.pdf", "chunk_index": 1, "hash": "hash-m2"},
                    "vector": [1.0, 1.0],
                }
                missing_hash = await phase._source_hash(source, env.cat, env.handler)
                print(f"  hash={missing_hash}")
                print(f"  point_read_limits={reads}")
                print(f"  all_limits_finite={all(limit is not None for limit, _o, _v in reads)}")
                print(f"  all_no_vectors={all(v is False for _l, _o, v in reads)}")

                print("ADVERSARIAL malformed input: no hash anywhere")
                reads.clear()
                source_none = IngestionSource(env.agent, None, "nohash.pdf")
                env.store.docs["n1"] = {
                    "collection": gf.DECLARATIVE,
                    "content": "first",
                    "metadata": {"source": "nohash.pdf", "chunk_index": 0},
                    "vector": [1.0, 1.0],
                }
                none_hash = await phase._source_hash(source_none, env.cat, env.handler)
                print(f"  hash={none_hash}")
                print(f"  point_read_limits={reads}")

                print("ADVERSARIAL stale state: stale donor hash raises ReuseStale")
                await env.upload("a.pdf", ["Alice met Bob"])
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
                source_b = IngestionSource(env.agent, None, "b.pdf")
                try:
                    await phases_mod.GraphSpacyPhase().copy(donor, source_b, env.cat)
                    print("  outcome=unexpected-success")
                except ReuseStale:
                    print("  outcome=ReuseStale")
                print(f"  writes={env.store.writes}")

                print("ADVERSARIAL misleading success output: actual outputs")
                print(f"  missing_chunks_hash_is_real={missing_hash == 'hash-m2'}")
                print(f"  no_hash_returns_none={none_hash is None}")
                print("ADVERSARIAL long-running: none (no long-running operation in this remediation)")
            finally:
                if old_batch is None:
                    os.environ.pop("CAT_INGESTION_POINT_BATCH_SIZE", None)
                else:
                    os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = old_batch

    if "--adversarial" in sys.argv:
        asyncio.run(adversarial())
        sys.exit(0)

    if "--manual-qa" in sys.argv:
        asyncio.run(manual_qa())
        sys.exit(0)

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
