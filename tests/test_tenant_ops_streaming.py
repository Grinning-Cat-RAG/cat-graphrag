"""Streamed GraphRAG tenant-wide settings-change operations and maintenance CLI reads (todo 9).

Standalone, import-safe harness (the host imports every ``.py`` under the plugin): the ENTIRE body lives inside
``if __name__ == "__main__":`` so importing this file executes nothing. It stubs the external services the plugin
imports (no real Cat/Neo4j/spaCy is loaded) and drives the REAL ``GraphRAGHandler`` tenant-wide methods and the REAL
``scripts/maintenance_agent.py`` helpers against an in-memory graph at the Neo4j session boundary.

What is verified:

- baseline characterization (passes on the previous all-at-once implementation):
  - ``recompute_concept_relations`` groups the tenant's documents by ``(source, chat_id)`` (documents without a
    source under ``unknown``, documents without a chat under ``None``), filters by ``source_group``, processes the
    sources in the same ``(source, chat_id or "")`` order and tags the writes with ``gen``;
  - ``refresh_technology_entities`` produces the pinned final graph (Technology entities, MENTIONS, PROVENANCE,
    metadata union/max, stale-mention removal, orphan pruning, provenance-guarded shared nodes, other tenant
    untouched);
  - ``_reembed_tenant_impl`` produces the pinned new-generation embeddings, indexes, similarity edges, epoch flip
    and old-generation GC, leaving another tenant untouched;
  - ``_gc_generation`` and ``_drop_tenant_data_in_session`` remove the same data (tenant-scoped);
  - ``maintenance_agent._sources_without_state`` returns the sources without a state (deduped, truthy source only,
    with-state excluded) through the point listing fallback.

- new behavior (fails before the implementation):
  - ``recompute_concept_relations`` enumerates the tenant's sources per collection with paged
    ``get_all_tenant_sources(limit=point_batch_size(), offset=...)`` (both DECLARATIVE and EPISODIC), processes one
    source at a time through ``select_source_text_prefix`` (settings-driven budget
    ``concept_extraction_batch_chars * concept_extraction_max_batches`` chars) and never loads all tenant documents'
    content; every page read has a finite limit;
  - ``refresh_technology_entities`` keyset-pages tenant documents (``d.id > $last_id ORDER BY d.id LIMIT $batch``,
    ``batch=point_batch_size()``), reconciles one page per transaction and runs the orphan cleanup once at the end;
    final graph identical to the baseline;
  - ``_reembed_tenant_impl`` keyset-pages tenant documents, embeds slices of at most ``embed_batch_size()`` texts
    OUTSIDE the tenant write lock, writes each slice under the lock (lock acquired/released per slice), creates
    similarity per written doc, flips + GC at the end; final state identical to the baseline;
  - ``_gc_generation`` and ``_drop_tenant_data_in_session`` use batched server-side transactions
    (``CALL (...) { ... } IN TRANSACTIONS OF 5000 ROWS``); the caller of ``_drop_tenant_data_in_session`` runs it in
    auto-commit (never nested in ``execute_write``);
  - ``_sources_without_state`` uses ``get_all_tenant_sources`` when present (no full point read) and falls back to
    paged points with ``limit=point_batch_size()`` and ``with_vectors=False`` when absent; no ``limit=None``;
  - a page failing mid-refresh/mid-reembed propagates and a retry converges to the same state; concept recompute
    non-done outcomes are logged and exceptions propagate; GC/drop failures propagate.

Run as a plain script:

    python tests/test_tenant_ops_streaming.py [--baseline] [--manual-qa] [--adversarial]
"""

if __name__ == "__main__":
    import argparse
    import asyncio
    import copy
    import importlib
    import importlib.util
    import json
    import os
    import re
    import sys
    import traceback
    import types
    from contextlib import asynccontextmanager, contextmanager

    TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
    REPO_ROOT = os.path.dirname(TESTS_DIR)

    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true", help="run only the baseline characterization tests")
    parser.add_argument("--manual-qa", action="store_true", help="print the manual QA metrics")
    parser.add_argument("--adversarial", action="store_true", help="run the adversarial probes")
    args = parser.parse_args()

    def _load_kg_harness():
        """Reuse the import-safe stub set from the sibling standalone test."""
        path = os.path.join(TESTS_DIR, "test_kg_master_switch.py")
        spec = importlib.util.spec_from_file_location("_kg_stub_harness_tenantops", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module._install_stubs()
        return module

    _load_kg_harness()

    # The shared stub pins embed_batch_size to 64; make it env-driven like the real core getter.
    _batching = sys.modules["cat.rabbit_hole.batching"]

    def _embed_batch_size():
        raw = os.environ.get("CAT_INGESTION_EMBED_BATCH_SIZE")
        try:
            value = int(raw) if raw is not None else 0
        except (TypeError, ValueError):
            value = 0
        return value if value > 0 else 64

    _batching.embed_batch_size = _embed_batch_size

    # The shared stub has no ingestion lane: run the callable inline (same context, so the lock ContextVar is
    # observable inside the embedder call).
    _rabbit = sys.modules["cat.rabbit_hole"]

    async def _run_in_ingestion_executor(func, *a, **k):
        return func(*a, **k)

    _rabbit.run_in_ingestion_executor = _run_in_ingestion_executor

    _pkg = types.ModuleType("catgraphrag_tenantopstest")
    _pkg.__path__ = [REPO_ROOT]
    sys.modules["catgraphrag_tenantopstest"] = _pkg
    graphrag_handler = importlib.import_module("catgraphrag_tenantopstest.graphrag_handler")
    tenant_write_lock = importlib.import_module("catgraphrag_tenantopstest.tenant_write_lock")
    from cat.services.memory.models import VectorMemoryType

    DECLARATIVE = str(VectorMemoryType.DECLARATIVE)
    EPISODIC = str(VectorMemoryType.EPISODIC)
    AGENT = "agent_tenantops"
    OTHER = "agent_other"

    # The maintenance CLI module (stdlib-only at import time).
    _cli_spec = importlib.util.spec_from_file_location(
        "maintenance_agent_tenantops", os.path.join(REPO_ROOT, "scripts", "maintenance_agent.py")
    )
    maintenance_agent = importlib.util.module_from_spec(_cli_spec)
    _cli_spec.loader.exec_module(maintenance_agent)

    # ── in-memory graph at the Neo4j session boundary ────────────────────────

    class _Result:
        def __init__(self, records=None):
            self._records = list(records or [])

        def __aiter__(self):
            return self._iter()

        async def _iter(self):
            for record in self._records:
                yield record

        async def single(self):
            return self._records[0] if self._records else None

        async def data(self):
            return list(self._records)

        async def consume(self):
            return None

    class TenantGraph:
        """In-memory graph reproducing the Cypher of the tenant-wide operations."""

        def __init__(self):
            self.epochs = {}  # tenant_id -> gen
            self.docs = {}  # id -> {"id", "tenant_id", "collection", "content", "metadata": dict, "embeddings": {}}
            self.entities = {}  # id -> {"id", "tenant_id", "name", "type", "types", "metadata": str, "embeddings": {}}
            self.mentions = {}  # (doc_id, entity_id) -> {"confidence"}
            self.provenance = set()  # (doc_id, entity_id)
            self.similar = set()  # (tenant_id, rel_name, a, b)
            self.indexes = set()
            self.index_dims = {}
            self.collections = set()  # (tenant_id, name)
            self.source_files = {}  # id -> {"tenant_id", "part_of": set(doc_ids)}
            self.queries = []  # (normalized query, params)
            self.statements = []  # {"query", "batched", "params"}
            self.execute_write_calls = 0
            self.tx_count = 0
            self.fail_on_tx = None  # 1-based execute_write index to fail
            self.fail_on_query = None  # callable(q, params) -> bool

        # ── seeding ──────────────────────────────────────────────────────────
        def add_doc(self, doc_id, tenant, collection, content, metadata=None, embeddings=None):
            self.docs[doc_id] = {
                "id": doc_id,
                "tenant_id": tenant,
                "collection": collection,
                "content": content,
                "metadata": dict(metadata or {}),
                "embeddings": dict(embeddings or {}),
            }
            self.collections.add((tenant, collection))

        def add_entity(self, entity_id, tenant, name, etype, metadata=None, embeddings=None):
            self.entities[entity_id] = {
                "id": entity_id,
                "tenant_id": tenant,
                "name": name,
                "type": etype,
                "types": [etype],
                "metadata": metadata,
                "embeddings": dict(embeddings or {}),
            }

        def add_mention(self, doc_id, entity_id, confidence=0.85):
            self.mentions[(doc_id, entity_id)] = {"confidence": confidence}

        def add_provenance(self, doc_id, entity_id):
            self.provenance.add((doc_id, entity_id))

        def add_similar(self, tenant, rel, a, b):
            self.similar.add((tenant, rel, a, b))

        def add_index(self, name, dims):
            self.indexes.add(name)
            self.index_dims[name] = dims

        def add_source_file(self, sf_id, tenant, part_of=()):
            self.source_files[sf_id] = {"tenant_id": tenant, "part_of": set(part_of)}

        # ── transactions ─────────────────────────────────────────────────────
        def snapshot(self):
            return (
                copy.deepcopy(self.epochs),
                copy.deepcopy(self.docs),
                copy.deepcopy(self.entities),
                copy.deepcopy(self.mentions),
                set(self.provenance),
                set(self.similar),
                set(self.indexes),
                dict(self.index_dims),
                set(self.collections),
                copy.deepcopy(self.source_files),
            )

        def restore(self, snap):
            (
                self.epochs, self.docs, self.entities, self.mentions, self.provenance,
                self.similar, self.indexes, self.index_dims, self.collections, self.source_files,
            ) = snap

        # ── helpers ──────────────────────────────────────────────────────────
        def _tenant_docs(self, tenant, collection=None):
            rows = [
                doc for doc in self.docs.values()
                if doc["tenant_id"] == tenant and (collection is None or doc["collection"] == collection)
            ]
            return sorted(rows, key=lambda d: d["id"])

        def _is_tech(self, entity):
            return bool(entity) and (
                entity.get("type") == "TECHNOLOGY" or "TECHNOLOGY" in (entity.get("types") or [])
            )

        def _delete_docs(self, tenant, doc_ids):
            for did in doc_ids:
                self.docs.pop(did, None)
            self.mentions = {k: v for k, v in self.mentions.items() if k[0] not in doc_ids}
            self.provenance = {p for p in self.provenance if p[0] not in doc_ids}
            self.similar = {e for e in self.similar if e[2] not in doc_ids and e[3] not in doc_ids}
            for sf in self.source_files.values():
                sf["part_of"] -= set(doc_ids)

        def _delete_orphan_entities(self, tenant, tech_only=False, provenance_guard=False):
            for eid, ent in list(self.entities.items()):
                if ent["tenant_id"] != tenant:
                    continue
                if tech_only and not self._is_tech(ent):
                    continue
                if any(e == eid for (_d, e) in self.mentions):
                    continue
                if provenance_guard and any(e == eid for (_d, e) in self.provenance):
                    continue
                del self.entities[eid]

        # ── query dispatcher ─────────────────────────────────────────────────
        def dispatch(self, query, params):
            q = " ".join(str(query).split())
            tenant = params.get("tenant_id")
            self.queries.append((q, params))
            if self.fail_on_query is not None and self.fail_on_query(q, params):
                raise RuntimeError("neo4j unavailable")

            # ── Epoch ────────────────────────────────────────────────────────
            if "RETURN e.generation AS gen" in q:
                gen = self.epochs.get(tenant)
                return _Result([] if gen is None else [{"gen": gen}])
            if "ON CREATE SET e.generation = 'v1'" in q:
                self.epochs.setdefault(tenant, "v1")
                return _Result([])
            if "SET e.generation = $gen" in q:
                self.epochs[tenant] = params["gen"]
                return _Result([])

            # ── indexes ──────────────────────────────────────────────────────
            if "SHOW INDEXES" in q:
                return _Result([
                    {"name": name, "type": "VECTOR", "options": {"indexConfig": {"vector.dimensions": dims}}}
                    for name, dims in self.index_dims.items()
                ])
            if "CREATE VECTOR INDEX" in q:
                name = re.search(r"CREATE VECTOR INDEX (\S+) IF NOT EXISTS", q).group(1)
                dims_match = re.search(r"`vector\.dimensions`:\s*(\d+)", q)
                if dims_match:
                    self.index_dims[name] = int(dims_match.group(1))
                self.indexes.add(name)
                return _Result([])
            if "DROP INDEX" in q:
                name = re.search(r"DROP INDEX (\S+) IF EXISTS", q).group(1)
                self.indexes.discard(name)
                self.index_dims.pop(name, None)
                return _Result([])

            # ── similarity ───────────────────────────────────────────────────
            if "db.index.vector.queryNodes" in q:
                index = re.search(r"queryNodes\('([^']+)'", q).group(1)
                if index not in self.indexes:
                    return _Result([])
                rows = [
                    {"id": doc["id"], "score": 0.9}
                    for doc in self._tenant_docs(tenant, params.get("collection_name"))
                    if doc["id"] != params.get("point_id")
                ]
                return _Result(rows)
            if "MERGE (a)-[r1:SIMILAR_TO" in q:
                rel = re.search(r"\[r1:(\w+)\]", q).group(1)
                point_doc = self.docs.get(params["point_id"])
                edge_tenant = point_doc["tenant_id"] if point_doc else tenant
                for sim in params.get("similar", []):
                    self.similar.add((edge_tenant, rel, params["point_id"], sim["id"]))
                    self.similar.add((edge_tenant, rel, sim["id"], params["point_id"]))
                return _Result([])

            # ── batched statements (GC / drop) ───────────────────────────────
            if "IN TRANSACTIONS OF 5000 ROWS" in q:
                self.statements.append({"query": q, "batched": True, "params": params})
                if "DELETE r" in q and "SIMILAR_TO" in q:
                    rel = re.search(r"\[r:(\w+)\]", q).group(1)
                    self.similar = {e for e in self.similar if not (e[0] == tenant and e[1] == rel)}
                elif "REMOVE d." in q:
                    prop = re.search(r"REMOVE d\.(\w+)", q).group(1)
                    for doc in self.docs.values():
                        if doc["tenant_id"] == tenant:
                            doc["embeddings"].pop(prop, None)
                elif "REMOVE e." in q:
                    prop = re.search(r"REMOVE e\.(\w+)", q).group(1)
                    for ent in self.entities.values():
                        if ent["tenant_id"] == tenant:
                            ent["embeddings"].pop(prop, None)
                elif "DETACH DELETE d" in q:
                    self._delete_docs(tenant, [d["id"] for d in self._tenant_docs(tenant)])
                elif "DETACH DELETE c" in q:
                    self.collections = {c for c in self.collections if c[0] != tenant}
                elif "DETACH DELETE e" in q:
                    self._delete_orphan_entities(tenant)
                elif "DETACH DELETE sf" in q:
                    for sf_id, sf in list(self.source_files.items()):
                        if sf["tenant_id"] == tenant and not sf["part_of"]:
                            del self.source_files[sf_id]
                else:
                    raise AssertionError(f"Unhandled batched statement:\n{q}")
                return _Result([])

            # ── old plain GC / drop statements ───────────────────────────────
            if "DELETE r" in q and "SIMILAR_TO" in q:
                self.statements.append({"query": q, "batched": False, "params": params})
                rel = re.search(r"\[r:(\w+)\]", q).group(1)
                self.similar = {e for e in self.similar if not (e[0] == tenant and e[1] == rel)}
                return _Result([])
            if "REMOVE d." in q:
                self.statements.append({"query": q, "batched": False, "params": params})
                prop = re.search(r"REMOVE d\.(\w+)", q).group(1)
                for doc in self.docs.values():
                    if doc["tenant_id"] == tenant:
                        doc["embeddings"].pop(prop, None)
                return _Result([])
            if "REMOVE e." in q:
                self.statements.append({"query": q, "batched": False, "params": params})
                prop = re.search(r"REMOVE e\.(\w+)", q).group(1)
                for ent in self.entities.values():
                    if ent["tenant_id"] == tenant:
                        ent["embeddings"].pop(prop, None)
                return _Result([])
            if "DETACH DELETE d" in q:
                self.statements.append({"query": q, "batched": False, "params": params})
                self._delete_docs(tenant, [d["id"] for d in self._tenant_docs(tenant)])
                return _Result([])
            if "DETACH DELETE c" in q:
                self.statements.append({"query": q, "batched": False, "params": params})
                self.collections = {c for c in self.collections if c[0] != tenant}
                return _Result([])
            if "DETACH DELETE e" in q and "TECHNOLOGY" not in q:
                self.statements.append({"query": q, "batched": False, "params": params})
                self._delete_orphan_entities(tenant)
                return _Result([])
            if "DETACH DELETE sf" in q:
                self.statements.append({"query": q, "batched": False, "params": params})
                for sf_id, sf in list(self.source_files.items()):
                    if sf["tenant_id"] == tenant and not sf["part_of"]:
                        del self.source_files[sf_id]
                return _Result([])

            # ── recompute_concept_relations (before the refresh branch: the old full-doc query
            #    also contains "RETURN d.id AS id, d.content AS content") ─────
            if "RETURN d.id AS id, d.metadata AS metadata" in q and "LIMIT $batch" in q:
                docs = [
                    d for d in self._tenant_docs(tenant, params.get("collection_name"))
                    if not d["metadata"].get("source")
                ]
                last_id = params.get("last_id")
                if last_id is not None:
                    docs = [d for d in docs if d["id"] > last_id]
                docs = docs[: params["batch"]]
                return _Result([{"id": d["id"], "metadata": json.dumps(d["metadata"])} for d in docs])
            if "RETURN d.id AS id, d.content AS content, d.metadata AS metadata" in q:
                docs = self._tenant_docs(tenant)
                if "LIMIT $batch" in q:
                    docs = [
                        d for d in self._tenant_docs(tenant, params.get("collection_name"))
                        if not d["metadata"].get("source")
                    ]
                    last_id = params.get("last_id")
                    if last_id is not None:
                        docs = [d for d in docs if d["id"] > last_id]
                    docs = docs[: params["batch"]]
                return _Result([
                    {"id": d["id"], "content": d["content"], "metadata": json.dumps(d["metadata"])}
                    for d in docs
                ])

            # ── refresh_technology_entities ──────────────────────────────────
            if "RETURN d.id AS id, d.content AS content" in q and "c.name AS collection_name" not in q:
                docs = self._tenant_docs(tenant)
                if "LIMIT $batch" in q:
                    last_id = params.get("last_id")
                    if last_id is not None:
                        docs = [d for d in docs if d["id"] > last_id]
                    docs = docs[: params["batch"]]
                return _Result([{"id": d["id"], "content": d["content"]} for d in docs])
            if "UNWIND $ids AS eid" in q and "RETURN e.id AS id, e.metadata AS metadata" in q:
                rows = []
                for eid in params.get("ids", []):
                    ent = self.entities.get(eid)
                    if ent is not None and ent["tenant_id"] == tenant:
                        rows.append({"id": eid, "metadata": ent.get("metadata")})
                return _Result(rows)
            if "MERGE (e:Entity {id: ent.id" in q:
                prop = re.search(r"e\.(\w+) = ent\.embedding", q).group(1)
                for ent in params.get("entities", []):
                    eid = ent["id"]
                    node = self.entities.get(eid)
                    if node is None:
                        self.entities[eid] = {
                            "id": eid,
                            "tenant_id": tenant,
                            "name": ent["name"],
                            "type": ent["type"],
                            "types": [ent["type"]],
                            "metadata": ent.get("metadata"),
                            "embeddings": {prop: ent.get("embedding")},
                        }
                    else:
                        node["name"] = ent["name"]
                        node["type"] = node.get("type") or ent["type"]
                        types = list(node.get("types") or [])
                        if ent["type"] not in types:
                            types.append(ent["type"])
                        node["types"] = types
                        node["metadata"] = ent.get("metadata")
                        if ent.get("embedding") is not None:
                            node["embeddings"][prop] = ent["embedding"]
                return _Result([])
            if "MERGE (d)-[r:MENTIONS]->(e)" in q:
                for m in params.get("mentions", []):
                    doc = self.docs.get(m["doc_id"])
                    ent = self.entities.get(m["entity_id"])
                    if doc is not None and doc["tenant_id"] == tenant and ent is not None and ent["tenant_id"] == tenant:
                        self.mentions[(m["doc_id"], m["entity_id"])] = {"confidence": m["confidence"]}
                return _Result([])
            if "MERGE (d)-[:PROVENANCE]->(e)" in q:
                for m in params.get("mentions", []):
                    doc = self.docs.get(m["doc_id"])
                    ent = self.entities.get(m["entity_id"])
                    if doc is not None and doc["tenant_id"] == tenant and ent is not None and ent["tenant_id"] == tenant:
                        self.provenance.add((m["doc_id"], m["entity_id"]))
                        ent["tracked_by_provenance"] = True
                return _Result([])
            if "DELETE r" in q and "doc_terms" in params:
                for d in params["doc_terms"]:
                    doc_id = d["doc_id"]
                    valid = set(d["entity_ids"])
                    for key in list(self.mentions):
                        if key[0] != doc_id:
                            continue
                        ent = self.entities.get(key[1])
                        if ent is not None and ent["tenant_id"] == tenant and self._is_tech(ent) and key[1] not in valid:
                            del self.mentions[key]
                return _Result([])
            if "DETACH DELETE e" in q and "TECHNOLOGY" in q:
                self._delete_orphan_entities(tenant, tech_only=True, provenance_guard=True)
                return _Result([])

            # ── _reembed_tenant_impl ─────────────────────────────────────────
            if "RETURN d.id AS id, d.content AS content, c.name AS collection_name" in q:
                docs = self._tenant_docs(tenant)
                if "LIMIT $batch" in q:
                    last_id = params.get("last_id")
                    if last_id is not None:
                        docs = [d for d in docs if d["id"] > last_id]
                    docs = docs[: params["batch"]]
                return _Result([
                    {"id": d["id"], "content": d["content"], "collection_name": d["collection"]}
                    for d in docs
                ])
            if "UNWIND $docs AS d" in q and "SET doc.embedding_" in q:
                prop = re.search(r"SET doc\.(\w+) = d\.vector", q).group(1)
                for row in params.get("docs", []):
                    doc = self.docs.get(row["id"])
                    if doc is not None and doc["tenant_id"] == tenant:
                        doc["embeddings"][prop] = row["vector"]
                return _Result([])
            if "MATCH (e:Entity" in q and "SET e.entity_embedding_" in q:
                match = re.search(r"SET e\.(\w+) = e\.(\w+)", q)
                new_prop, old_prop = match.group(1), match.group(2)
                for ent in self.entities.values():
                    if ent["tenant_id"] == tenant and old_prop in ent["embeddings"]:
                        ent["embeddings"][new_prop] = ent["embeddings"][old_prop]
                return _Result([])

            raise AssertionError(f"Unhandled query in fake session:\n{q}\nparams={params}")

    class _Tx:
        def __init__(self, session):
            self.session = session

        async def run(self, query, **params):
            return self.session.graph.dispatch(query, params)

    class _Session:
        def __init__(self, graph):
            self.graph = graph

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def run(self, query, **params):
            return self.graph.dispatch(query, params)

        async def execute_write(self, fn):
            self.graph.execute_write_calls += 1
            self.graph.tx_count += 1
            tx_index = self.graph.tx_count
            snap = self.graph.snapshot()
            try:
                if self.graph.fail_on_tx == tx_index:
                    raise RuntimeError(f"neo4j transaction {tx_index} failed")
                await fn(_Tx(self))
            except Exception:
                self.graph.restore(snap)
                raise

    class _Driver:
        def __init__(self, graph):
            self.graph = graph

        def session(self, database=None):
            return _Session(self.graph)

    # ── helpers ──────────────────────────────────────────────────────────────

    def make_handler(graph, **overrides):
        kwargs = dict(
            neo4j_uri="bolt://fake",
            neo4j_user="u",
            neo4j_password="p",
            enable_entity_extraction=True,
            enable_concept_relations=True,
            extra_technology_patterns=[r"\b(MyTool)\b"],
        )
        kwargs.update(overrides)
        handler = graphrag_handler.GraphRAGHandler(**kwargs)
        handler.agent_id = AGENT
        handler._generation = "v1"
        handler._names = handler._versioned_names("v1", AGENT)
        handler._driver = _Driver(graph)

        async def noop(*a, **k):
            return None

        handler._ensure_connected = noop
        return handler

    @contextmanager
    def env_batch(point=None, embed=None):
        saved = {k: os.environ.get(k) for k in ("CAT_INGESTION_POINT_BATCH_SIZE", "CAT_INGESTION_EMBED_BATCH_SIZE")}
        try:
            if point is not None:
                os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = str(point)
            if embed is not None:
                os.environ["CAT_INGESTION_EMBED_BATCH_SIZE"] = str(embed)
            yield
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def tech_id(name, tenant=AGENT):
        return graphrag_handler.EntityExtractor.get_entity_hash(
            name, graphrag_handler.EntityType.TECHNOLOGY, tenant
        )

    def person_id(name, tenant=AGENT):
        return graphrag_handler.EntityExtractor.get_entity_hash(
            name, graphrag_handler.EntityType.PERSON, tenant
        )

    def install_recompute_store(handler, graph):
        calls = {"sources": [], "points": []}

        async def get_all_tenant_sources(collection_name, limit=None, offset=None):
            calls["sources"].append((collection_name, limit, offset))
            pairs = []
            seen = set()
            for doc in graph._tenant_docs(AGENT, collection_name):
                source = doc["metadata"].get("source")
                if not source:
                    continue
                key = (source, doc["metadata"].get("chat_id"))
                if key not in seen:
                    seen.add(key)
                    pairs.append(key)
            skip = int(offset) if offset and str(offset).isdigit() else 0
            if limit is None:
                return pairs[skip:], None
            page = pairs[skip:skip + limit]
            nxt = str(skip + len(page)) if len(page) == limit else None
            return page, nxt

        async def get_all_tenant_points(collection_name, limit=None, offset=None, metadata=None, with_vectors=True):
            calls["points"].append((collection_name, limit, offset, with_vectors, dict(metadata or {})))
            matched = [
                doc["id"]
                for doc in graph._tenant_docs(AGENT, collection_name)
                if all(doc["metadata"].get(k) == v for k, v in (metadata or {}).items())
            ]
            skip = int(offset) if offset and str(offset).isdigit() else 0
            if limit is None:
                chosen = matched[skip:]
                nxt = None
            else:
                chosen = matched[skip:skip + limit]
                nxt = str(skip + len(chosen)) if len(chosen) == limit else None
            points = [
                types.SimpleNamespace(
                    id=did,
                    payload={
                        "id": did,
                        "page_content": graph.docs[did]["content"],
                        "metadata": dict(graph.docs[did]["metadata"]),
                    },
                    vector=None,
                )
                for did in chosen
            ]
            return points, nxt

        handler.get_all_tenant_sources = get_all_tenant_sources
        handler.get_all_tenant_points = get_all_tenant_points
        return calls

    def install_extract_spy(handler, outcome=None):
        calls = []

        async def extract(source, points, stray_cat=None, gen=None, llm=None, stored_count=None,
                          document_ids=None, collection_name=None, chat_id=None):
            calls.append({
                "source": source,
                "ids": [p.id for p in points],
                "chat_ids": sorted({(p.payload.get("metadata") or {}).get("chat_id") for p in points}, key=str),
                "gen": gen,
                "stored_count": stored_count,
                "document_ids": list(document_ids or []),
            })
            return outcome if outcome is not None else {"status": "done"}

        handler._extract_concept_relations = extract
        return calls

    def seed_recompute_fixture(graph):
        graph.add_doc("d1", AGENT, DECLARATIVE, "Alice one", {"source": "a.pdf", "chunk_index": 0})
        graph.add_doc("d2", AGENT, DECLARATIVE, "Alice two", {"source": "a.pdf", "chunk_index": 1})
        graph.add_doc("d3", AGENT, DECLARATIVE, "Alice three", {"source": "a.pdf", "chunk_index": 2})
        graph.add_doc("d4", AGENT, EPISODIC, "Bob one", {"source": "a.pdf", "chat_id": "c1", "chunk_index": 0})
        graph.add_doc("d5", AGENT, EPISODIC, "Bob two", {"source": "a.pdf", "chat_id": "c1", "chunk_index": 1})
        graph.add_doc("d6", AGENT, DECLARATIVE, "Carol one", {"source": "b.pdf", "chunk_index": 0})
        graph.add_doc("d7", AGENT, DECLARATIVE, "Sourceless KB", {"chunk_index": 0})
        graph.add_doc("d8", AGENT, EPISODIC, "Sourceless chat", {"chat_id": "c2", "chunk_index": 0})
        graph.add_doc("o1", OTHER, DECLARATIVE, "Other tenant", {"source": "a.pdf", "chunk_index": 0})

    def seed_refresh_fixture(graph):
        graph.add_doc("d1", AGENT, DECLARATIVE, "We use MyTool and Neo4j here.", {"source": "a.pdf"})
        graph.add_doc("d2", AGENT, DECLARATIVE, "OldTool is legacy.", {"source": "a.pdf"})
        graph.add_doc("d3", AGENT, DECLARATIVE, "MyTool again with Docker.", {"source": "b.pdf"})
        graph.add_doc("d4", AGENT, DECLARATIVE, "Alice uses MyTool.", {"source": "b.pdf"})
        graph.add_doc("d5", AGENT, DECLARATIVE, "Nothing technical here.", {"source": "c.pdf"})
        graph.add_doc("o1", OTHER, DECLARATIVE, "We use MyTool here too.", {"source": "a.pdf"})
        mytool = tech_id("mytool")
        oldtool = tech_id("oldtool")
        alice = person_id("alice")
        shared = tech_id("sharedtool")
        graph.add_entity(
            mytool, AGENT, "mytool", "TECHNOLOGY",
            metadata=json.dumps({"source_documents": ["d0"], "confidence": 0.5}),
        )
        graph.add_entity(oldtool, AGENT, "oldtool", "TECHNOLOGY")
        graph.add_entity(alice, AGENT, "alice", "PERSON")
        graph.add_entity(shared, AGENT, "sharedtool", "TECHNOLOGY")
        graph.add_mention("d2", oldtool, 0.85)
        graph.add_mention("d4", alice, 0.9)
        graph.add_provenance("d5", shared)
        other_mytool = tech_id("mytool", OTHER)
        graph.add_entity(other_mytool, OTHER, "mytool", "TECHNOLOGY")
        graph.add_mention("o1", other_mytool, 0.85)

    def refresh_dump(graph, tenant=AGENT):
        entities = {}
        for eid, ent in graph.entities.items():
            if ent["tenant_id"] != tenant:
                continue
            entities[eid] = {
                "name": ent["name"],
                "type": ent["type"],
                "types": list(ent["types"]),
                "metadata": ent["metadata"],
            }
        mentions = sorted((d, e) for (d, e) in graph.mentions if graph.docs.get(d, {}).get("tenant_id") == tenant)
        provenance = sorted((d, e) for (d, e) in graph.provenance if graph.docs.get(d, {}).get("tenant_id") == tenant)
        return {"entities": entities, "mentions": mentions, "provenance": provenance}

    def seed_reembed_fixture(graph):
        import hashlib
        token = hashlib.sha256(AGENT.encode("utf-8")).hexdigest()[:16]
        other_token = hashlib.sha256(OTHER.encode("utf-8")).hexdigest()[:16]
        v1_prop = f"embedding_{token}_v1"
        v1_entity_prop = f"entity_embedding_{token}_v1"
        v1_index = f"document_embeddings_{token}_v1"
        v1_entity_index = f"entity_embeddings_{token}_v1"
        v1_rel = f"SIMILAR_TO_{token}_v1"
        graph.epochs[AGENT] = "v1"
        graph.epochs[OTHER] = "v1"
        for i, (did, coll, content) in enumerate([
            ("d1", DECLARATIVE, "alpha"),
            ("d2", DECLARATIVE, "beta beta"),
            ("d3", EPISODIC, "gamma gamma gamma"),
            ("d4", DECLARATIVE, "delta"),
            ("d5", EPISODIC, "epsilon"),
        ]):
            graph.add_doc(did, AGENT, coll, content, {"source": "s.pdf"}, {v1_prop: [float(i + 1), 0.0, 0.0, 0.0]})
        graph.add_entity("e1", AGENT, "alice", "PERSON", embeddings={v1_entity_prop: [0.5, 0.5, 0.0, 0.0]})
        graph.add_index(v1_index, 4)
        graph.add_index(v1_entity_index, 4)
        graph.add_similar(AGENT, v1_rel, "d1", "d2")
        graph.add_similar(AGENT, v1_rel, "d2", "d3")
        # other tenant
        other_prop = f"embedding_{other_token}_v1"
        other_index = f"document_embeddings_{other_token}_v1"
        other_entity_index = f"entity_embeddings_{other_token}_v1"
        other_rel = f"SIMILAR_TO_{other_token}_v1"
        graph.add_doc("o1", OTHER, DECLARATIVE, "other one", {"source": "o.pdf"}, {other_prop: [9.0, 0.0, 0.0, 0.0]})
        graph.add_doc("o2", OTHER, DECLARATIVE, "other two", {"source": "o.pdf"}, {other_prop: [8.0, 0.0, 0.0, 0.0]})
        graph.add_index(other_index, 4)
        graph.add_index(other_entity_index, 4)
        graph.add_similar(OTHER, other_rel, "o1", "o2")
        return {
            "v1_prop": v1_prop, "v1_entity_prop": v1_entity_prop,
            "v1_index": v1_index, "v1_entity_index": v1_entity_index, "v1_rel": v1_rel,
            "other_prop": other_prop, "other_index": other_index,
            "other_entity_index": other_entity_index, "other_rel": other_rel,
        }

    def reembed_dump(graph, names):
        token = names["v1_prop"].split("_")[1]
        v2_prop = f"embedding_{token}_v2"
        v2_entity_prop = f"entity_embedding_{token}_v2"
        v2_rel = f"SIMILAR_TO_{token}_v2"
        return {
            "epoch": graph.epochs.get(AGENT),
            "docs": {
                did: {
                    "content": doc["content"],
                    "v2": doc["embeddings"].get(v2_prop),
                    "v1_present": names["v1_prop"] in doc["embeddings"],
                }
                for did, doc in sorted(graph.docs.items())
                if doc["tenant_id"] == AGENT
            },
            "entities": {
                eid: {
                    "v2": ent["embeddings"].get(v2_entity_prop),
                    "v1_present": names["v1_entity_prop"] in ent["embeddings"],
                }
                for eid, ent in sorted(graph.entities.items())
                if ent["tenant_id"] == AGENT
            },
            "indexes": sorted(graph.indexes),
            "similar": sorted(e for e in graph.similar if e[0] == AGENT and e[1] == v2_rel),
            "other": {
                "epoch": graph.epochs.get(OTHER),
                "docs": {
                    did: dict(doc["embeddings"])
                    for did, doc in sorted(graph.docs.items())
                    if doc["tenant_id"] == OTHER
                },
                "indexes": sorted(graph.indexes),
                "similar": sorted(e for e in graph.similar if e[0] == OTHER),
            },
        }

    class FakeEmbedder:
        def __init__(self, size=4):
            self.size = size
            self.calls = []
            self.lock_held_during_embed = []

        def embed_documents(self, texts):
            self.calls.append(list(texts))
            self.lock_held_during_embed.append(AGENT in tenant_write_lock.GRAPH_WRITE_LOCK_HELD.get())
            return [[float(len(t)), 1.0, 0.5, 0.25] for t in texts]

    # ── baseline characterization tests (pass on the previous implementation) ─

    def test_baseline_recompute_groups_sources_and_sorts():
        graph = TenantGraph()
        seed_recompute_fixture(graph)
        handler = make_handler(graph)
        install_recompute_store(handler, graph)
        calls = install_extract_spy(handler)
        result = asyncio.run(handler.recompute_concept_relations(types.SimpleNamespace(), gen="gen-1"))
        assert result is True
        assert [(c["source"], c["ids"], c["chat_ids"]) for c in calls] == [
            ("a.pdf", ["d1", "d2", "d3"], [None]),
            ("a.pdf", ["d4", "d5"], ["c1"]),
            ("b.pdf", ["d6"], [None]),
            ("unknown", ["d7"], [None]),
            ("unknown", ["d8"], ["c2"]),
        ], calls
        assert all(c["gen"] == "gen-1" for c in calls), calls

    def test_baseline_recompute_source_group_filter():
        graph = TenantGraph()
        seed_recompute_fixture(graph)
        handler = make_handler(graph)
        install_recompute_store(handler, graph)
        calls = install_extract_spy(handler)
        asyncio.run(handler.recompute_concept_relations(types.SimpleNamespace(), source_group="a.pdf", gen="g"))
        assert [(c["source"], c["ids"]) for c in calls] == [
            ("a.pdf", ["d1", "d2", "d3"]),
            ("a.pdf", ["d4", "d5"]),
        ], calls

    def test_baseline_refresh_final_graph():
        graph = TenantGraph()
        seed_refresh_fixture(graph)
        handler = make_handler(graph)
        asyncio.run(handler.refresh_technology_entities(AGENT))
        dump = refresh_dump(graph)
        mytool = tech_id("mytool")
        neo4j = tech_id("neo4j")
        docker = tech_id("docker")
        alice = person_id("alice")
        shared = tech_id("sharedtool")
        oldtool = tech_id("oldtool")
        assert set(dump["entities"]) == {mytool, neo4j, docker, alice, shared}, dump["entities"]
        assert oldtool not in dump["entities"], "orphaned OldTool must be pruned"
        assert dump["entities"][mytool]["metadata"] == json.dumps(
            {"source_documents": ["d0", "d1"], "confidence": 0.85}
        ), dump["entities"][mytool]
        assert dump["entities"][alice]["type"] == "PERSON"
        assert dump["mentions"] == sorted([
            ("d1", mytool), ("d1", neo4j),
            ("d3", mytool), ("d3", docker),
            ("d4", mytool), ("d4", alice),
        ]), dump["mentions"]
        assert dump["provenance"] == sorted([
            ("d1", mytool), ("d1", neo4j),
            ("d3", mytool), ("d3", docker),
            ("d4", mytool),
            ("d5", shared),
        ]), dump["provenance"]
        # other tenant untouched
        other_mytool = tech_id("mytool", OTHER)
        assert graph.entities[other_mytool]["tenant_id"] == OTHER
        assert ("o1", other_mytool) in graph.mentions

    def test_baseline_reembed_final_state():
        graph = TenantGraph()
        names = seed_reembed_fixture(graph)
        handler = make_handler(graph)
        embedder = FakeEmbedder()
        asyncio.run(handler.reembed_tenant(AGENT, embedder))
        dump = reembed_dump(graph, names)
        assert dump["epoch"] == "v2", dump
        assert all(d["v2"] is not None and not d["v1_present"] for d in dump["docs"].values()), dump["docs"]
        assert dump["entities"]["e1"]["v2"] == [0.5, 0.5, 0.0, 0.0], dump["entities"]
        assert not dump["entities"]["e1"]["v1_present"]
        assert names["v1_index"] not in dump["indexes"] and names["v1_entity_index"] not in dump["indexes"]
        assert any("_v2" in i for i in dump["indexes"]), dump["indexes"]
        assert dump["similar"], "v2 similarity edges must exist"
        assert dump["other"]["epoch"] == "v1"
        assert dump["other"]["docs"]["o1"][names["other_prop"]] == [9.0, 0.0, 0.0, 0.0]
        assert names["other_index"] in dump["other"]["indexes"]
        assert dump["other"]["similar"]

    def test_baseline_gc_generation_removes_same_data():
        graph = TenantGraph()
        names = seed_reembed_fixture(graph)
        handler = make_handler(graph)
        asyncio.run(handler._gc_generation(AGENT, "v1"))
        assert names["v1_index"] not in graph.indexes
        assert names["v1_entity_index"] not in graph.indexes
        assert all(names["v1_prop"] not in d["embeddings"] for d in graph.docs.values() if d["tenant_id"] == AGENT)
        assert all(
            names["v1_entity_prop"] not in e["embeddings"]
            for e in graph.entities.values() if e["tenant_id"] == AGENT
        )
        assert not any(e[0] == AGENT and e[1] == names["v1_rel"] for e in graph.similar)
        # other tenant untouched
        assert names["other_index"] in graph.indexes
        assert graph.docs["o1"]["embeddings"][names["other_prop"]] == [9.0, 0.0, 0.0, 0.0]
        assert any(e[0] == OTHER for e in graph.similar)

    def test_baseline_drop_tenant_data_removes_same_data():
        graph = TenantGraph()
        graph.add_doc("d1", AGENT, DECLARATIVE, "a", {"source": "a.pdf"})
        graph.add_doc("d2", AGENT, EPISODIC, "b", {"source": "b.pdf", "chat_id": "c1"})
        graph.add_doc("o1", OTHER, DECLARATIVE, "o", {"source": "o.pdf"})
        graph.collections.add((AGENT, DECLARATIVE))
        graph.collections.add((AGENT, EPISODIC))
        graph.collections.add((OTHER, DECLARATIVE))
        graph.add_entity("e-mentioned", AGENT, "m", "PERSON")
        graph.add_entity("e-orphan", AGENT, "o", "PERSON")
        graph.add_entity("e-other", OTHER, "x", "PERSON")
        graph.add_mention("d1", "e-mentioned")
        graph.add_source_file("sf-kept", AGENT, part_of=["d1"])
        graph.add_source_file("sf-orphan", AGENT)
        graph.add_source_file("sf-other", OTHER, part_of=["o1"])
        handler = make_handler(graph)
        asyncio.run(handler._drop_tenant_data_in_session(_Session(graph)))
        assert not any(d["tenant_id"] == AGENT for d in graph.docs.values())
        assert not any(c[0] == AGENT for c in graph.collections)
        # every tenant Document is gone, so every tenant Entity/SourceFile lost its edges and is pruned
        assert not any(e["tenant_id"] == AGENT for e in graph.entities.values())
        assert not any(sf["tenant_id"] == AGENT for sf in graph.source_files.values())
        # other tenant untouched
        assert "o1" in graph.docs and "e-other" in graph.entities and "sf-other" in graph.source_files

    def test_baseline_sources_without_state_fallback():
        statuses = [{"source": "with-state.pdf", "chat_id": None}]
        ingestions = sys.modules["cat.db.cruds.ingestions"]

        async def list_statuses(agent_id):
            return list(statuses)

        ingestions.list_statuses = list_statuses
        points = {
            "declarative": [
                types.SimpleNamespace(payload={"metadata": {"source": "with-state.pdf"}}),
                types.SimpleNamespace(payload={"metadata": {"source": "legacy.pdf"}}),
                types.SimpleNamespace(payload={"metadata": {"source": "legacy.pdf"}}),
                types.SimpleNamespace(payload={"metadata": {"source": "chat.pdf", "chat_id": "c1"}}),
                types.SimpleNamespace(payload={"metadata": {}}),
            ],
            "episodic": [],
        }

        class Handler:
            async def get_all_tenant_points(self, collection_name, limit=None, offset=None, metadata=None, with_vectors=True):
                return list(points.get(collection_name, [])), None

        ccat = types.SimpleNamespace(agent_key=AGENT, vector_memory_handler=Handler())
        found = asyncio.run(maintenance_agent._sources_without_state(ccat, ["declarative", "episodic"]))
        assert found == [("legacy.pdf", None), ("chat.pdf", "c1")], found

    # ── new behavior tests (fail before the implementation) ──────────────────

    def test_recompute_streams_sources_and_prefix():
        graph = TenantGraph()
        for i in range(5):
            graph.add_doc(f"big-{i}", AGENT, DECLARATIVE, f"{i}" + "x" * 3999, {"source": "big.pdf", "chunk_index": i})
        handler = make_handler(graph)
        calls = install_recompute_store(handler, graph)
        extract_calls = install_extract_spy(handler)
        with env_batch(point=2):
            asyncio.run(handler.recompute_concept_relations(types.SimpleNamespace(), gen="gen-1"))
        assert calls["sources"], "get_all_tenant_sources must be used"
        assert all(limit == 2 for _, limit, _ in calls["sources"]), calls["sources"]
        assert {c for c, _, _ in calls["sources"]} == {DECLARATIVE, EPISODIC}, calls["sources"]
        assert calls["points"], "select_source_text_prefix must page the points"
        assert all(limit == 2 and with_vectors is False for _, limit, _, with_vectors, _ in calls["points"]), calls["points"]
        assert len(extract_calls) == 1
        assert extract_calls[0]["ids"] == ["big-0", "big-1", "big-2", "big-3"], extract_calls[0]["ids"]

        # Settings-driven selector budget: batch_chars * max_batches = 2000 * 2 = 4000
        # selects only the first two 4000-char chunks (crossing chunk included).
        custom_handler = make_handler(
            graph, concept_extraction_batch_chars=2000, concept_extraction_max_batches=2
        )
        custom_calls = install_recompute_store(custom_handler, graph)
        custom_extract = install_extract_spy(custom_handler)
        with env_batch(point=2):
            asyncio.run(custom_handler.recompute_concept_relations(types.SimpleNamespace(), gen="gen-1"))
        assert custom_calls["points"], "select_source_text_prefix must page the points"
        assert len(custom_extract) == 1
        assert custom_extract[0]["ids"] == ["big-0", "big-1"], custom_extract[0]["ids"]

    def test_recompute_sourceless_selector_logs_budget_cap_warning():
        graph = TenantGraph()
        for i in range(10):
            graph.add_doc(
                f"s{i}", AGENT, DECLARATIVE, f"{i:02d}" + "x" * 98, {"chunk_index": i}
            )
        handler = make_handler(
            graph,
            concept_extraction_batch_chars=250,
            concept_extraction_max_batches=2,
            concept_extraction_batch_overlap_chars=0,
        )
        install_recompute_store(handler, graph)
        install_extract_spy(handler)
        logged = []
        real_log = graphrag_handler.log

        class SpyLog:
            def __getattr__(self, name):
                def _record(*a, **k):
                    logged.append((name, " ".join(str(x) for x in a)))
                return _record

        graphrag_handler.log = SpyLog()
        try:
            result = asyncio.run(
                handler.recompute_concept_relations(types.SimpleNamespace(), gen="g")
            )
        finally:
            graphrag_handler.log = real_log
        assert result is True
        assert any(
            "Extraction text selection for 'unknown' capped at 500 char(s): "
            "selected 6/10 point(s), 600/1000 char(s)" in msg
            for name, msg in logged
            if name == "warning"
        ), logged

    def test_recompute_provenance_document_ids_include_all_source_points():
        graph = TenantGraph()
        graph.add_doc("d1", AGENT, DECLARATIVE, "Alice one", {"source": "a.pdf", "chunk_index": 0})
        graph.add_doc("d2", AGENT, DECLARATIVE, "Alice two", {"source": "a.pdf", "chunk_index": 1})
        graph.add_doc("d3", AGENT, DECLARATIVE, "Alice three", {"source": "a.pdf", "chunk_index": 2})
        graph.add_doc("d4", AGENT, DECLARATIVE, "%PDF-1.5\n\x00 binary", {"source": "a.pdf", "chunk_index": 3})
        graph.add_doc("d5", AGENT, DECLARATIVE, "# CATALOGUE CARD\n## Initial page\nCARD BODY",
                      {"source": "a.pdf", "chunk_index": 4})
        graph.add_doc("d6", AGENT, DECLARATIVE, "Sourceless prose", {"chunk_index": 0})
        graph.add_doc("d7", AGENT, DECLARATIVE, "%PDF-1.5\n\x00 binary", {"chunk_index": 1})
        handler = make_handler(graph)
        install_recompute_store(handler, graph)
        calls = install_extract_spy(handler)
        with env_batch(point=2):
            asyncio.run(handler.recompute_concept_relations(types.SimpleNamespace(), gen="gen-1"))
        by_source = {(c["source"], tuple(c["chat_ids"])): c for c in calls}
        known = by_source[("a.pdf", (None,))]
        assert known["ids"] == ["d1", "d2", "d3"], known["ids"]
        assert known["document_ids"] == ["d1", "d2", "d3", "d4", "d5"], known["document_ids"]
        unknown = by_source[("unknown", (None,))]
        assert unknown["ids"] == ["d6"], unknown["ids"]
        assert unknown["document_ids"] == ["d6", "d7"], unknown["document_ids"]

    def test_recompute_never_loads_all_documents_content():
        graph = TenantGraph()
        for i in range(5):
            graph.add_doc(f"big-{i}", AGENT, DECLARATIVE, f"{i}" + "x" * 3999, {"source": "big.pdf", "chunk_index": i})
        handler = make_handler(graph)
        install_recompute_store(handler, graph)
        install_extract_spy(handler)
        with env_batch(point=2):
            asyncio.run(handler.recompute_concept_relations(types.SimpleNamespace(), gen="gen-1"))
        full_doc_queries = [
            q for q, _ in graph.queries
            if "RETURN d.id AS id, d.content AS content, d.metadata AS metadata" in q and "LIMIT $batch" not in q
        ]
        assert not full_doc_queries, f"recompute loaded all tenant documents: {full_doc_queries}"

    def test_refresh_pages_documents_and_reconciles_per_page():
        graph = TenantGraph()
        seed_refresh_fixture(graph)
        handler = make_handler(graph)
        with env_batch(point=2):
            asyncio.run(handler.refresh_technology_entities(AGENT))
        doc_queries = [
            (q, p) for q, p in graph.queries
            if "RETURN d.id AS id, d.content AS content" in q and "c.name AS collection_name" not in q
        ]
        assert doc_queries, "document pages must be read"
        assert all("LIMIT $batch" in q and p.get("batch") == 2 for q, p in doc_queries), doc_queries
        assert all("d.id > $last_id" in q for q, _ in doc_queries), doc_queries
        assert len(doc_queries) == 3, f"5 docs at batch 2 must be 3 pages: {len(doc_queries)}"
        assert graph.execute_write_calls == 4, (
            f"expected 3 page transactions + 1 final orphan cleanup, got {graph.execute_write_calls}"
        )
        prune_queries = [q for q, _ in graph.queries if "DETACH DELETE e" in q and "TECHNOLOGY" in q]
        assert len(prune_queries) == 1, f"orphan cleanup must run once: {len(prune_queries)}"
        # final graph identical to the baseline
        dump = refresh_dump(graph)
        mytool = tech_id("mytool")
        assert dump["entities"][mytool]["metadata"] == json.dumps(
            {"source_documents": ["d0", "d1"], "confidence": 0.85}
        ), dump["entities"][mytool]
        assert ("d3", mytool) in dump["mentions"] and ("d4", mytool) in dump["mentions"]
        assert tech_id("oldtool") not in dump["entities"]

    def test_reembed_pages_embeds_slices_outside_lock_and_writes_per_slice():
        graph = TenantGraph()
        names = seed_reembed_fixture(graph)
        handler = make_handler(graph)
        embedder = FakeEmbedder()
        lock_events = []
        real_acquire = tenant_write_lock.acquire_tenant_write_lock

        @asynccontextmanager
        async def spy_acquire(h, tenant_id, operation):
            resolved = tenant_id or getattr(h, "agent_id", None)
            reentrant = resolved in tenant_write_lock.GRAPH_WRITE_LOCK_HELD.get()
            lock_events.append({"operation": operation, "tenant": resolved, "reentrant": reentrant})
            async with real_acquire(h, tenant_id, operation):
                yield

        graphrag_handler.acquire_tenant_write_lock = spy_acquire
        tenant_write_lock.acquire_tenant_write_lock = spy_acquire
        try:
            with env_batch(point=2, embed=2):
                asyncio.run(handler.reembed_tenant(AGENT, embedder))
        finally:
            graphrag_handler.acquire_tenant_write_lock = real_acquire
            tenant_write_lock.acquire_tenant_write_lock = real_acquire

        assert embedder.calls, "embedder must be called"
        assert all(len(call) <= 2 for call in embedder.calls), embedder.calls
        assert len(embedder.calls) == 3, f"5 docs at embed batch 2 must be 3 calls: {embedder.calls}"
        assert not any(embedder.lock_held_during_embed), "embedder called while the tenant write lock was held"
        doc_queries = [
            (q, p) for q, p in graph.queries
            if "RETURN d.id AS id, d.content AS content, c.name AS collection_name" in q
        ]
        assert doc_queries and all("LIMIT $batch" in q and p.get("batch") == 2 for q, p in doc_queries), doc_queries
        assert all("d.id > $last_id" in q for q, _ in doc_queries), doc_queries
        assert len(doc_queries) == 3, f"5 docs at batch 2 must be 3 pages: {len(doc_queries)}"
        set_queries = [q for q, _ in graph.queries if "UNWIND $docs AS d" in q and "SET doc.embedding_" in q]
        assert len(set_queries) == 3, f"one write per embed slice: {len(set_queries)}"
        outer = [
            e for e in lock_events
            if e["operation"] == "_reembed_tenant_impl" and not e["reentrant"]
        ]
        assert len(outer) == 4, f"3 slice locks + 1 flip/GC lock: {outer}"
        dump = reembed_dump(graph, names)
        assert dump["epoch"] == "v2"
        assert all(d["v2"] is not None and not d["v1_present"] for d in dump["docs"].values()), dump["docs"]
        assert dump["similar"], "v2 similarity edges must exist"

    def test_gc_generation_uses_batched_statements():
        graph = TenantGraph()
        names = seed_reembed_fixture(graph)
        handler = make_handler(graph)
        asyncio.run(handler._gc_generation(AGENT, "v1"))
        assert graph.statements, "GC statements must be recorded"
        assert all(s["batched"] for s in graph.statements), graph.statements
        assert all("IN TRANSACTIONS OF 5000 ROWS" in s["query"] for s in graph.statements)
        assert all("CALL (" in s["query"] for s in graph.statements)
        assert names["v1_index"] not in graph.indexes
        assert not any(e[0] == AGENT and e[1] == names["v1_rel"] for e in graph.similar)
        assert all(names["v1_prop"] not in d["embeddings"] for d in graph.docs.values() if d["tenant_id"] == AGENT)

    def test_drop_tenant_data_uses_batched_statements():
        graph = TenantGraph()
        graph.add_doc("d1", AGENT, DECLARATIVE, "a", {"source": "a.pdf"})
        graph.add_doc("o1", OTHER, DECLARATIVE, "o", {"source": "o.pdf"})
        graph.collections.add((AGENT, DECLARATIVE))
        graph.collections.add((OTHER, DECLARATIVE))
        graph.add_entity("e-orphan", AGENT, "o", "PERSON")
        graph.add_source_file("sf-orphan", AGENT)
        handler = make_handler(graph)
        asyncio.run(handler._drop_tenant_data_in_session(_Session(graph)))
        assert len(graph.statements) == 4, graph.statements
        assert all(s["batched"] for s in graph.statements), graph.statements
        assert all("IN TRANSACTIONS OF 5000 ROWS" in s["query"] for s in graph.statements)
        assert all("CALL (" in s["query"] for s in graph.statements)
        assert "d1" not in graph.docs and "o1" in graph.docs
        assert "e-orphan" not in graph.entities and "sf-orphan" not in graph.source_files

    def test_drop_tenant_data_caller_runs_in_auto_commit():
        graph = TenantGraph()
        graph.add_doc("d1", AGENT, DECLARATIVE, "a", {"source": "a.pdf"})
        graph.collections.add((AGENT, DECLARATIVE))
        handler = make_handler(graph)

        class AutoCommitSession(_Session):
            async def execute_write(self, fn):
                raise AssertionError("IN TRANSACTIONS must never be nested inside execute_write")

        handler._get_session = lambda: AutoCommitSession(graph)
        graphrag_handler._last_graphrag_config[AGENT] = {
            "neo4j_uri": "bolt://fake", "neo4j_user": "u", "neo4j_password": "p",
            "neo4j_database": "neo4j", "neo4j_kwargs": {},
        }
        real_cls = graphrag_handler.GraphRAGHandler

        class FakeHandler(real_cls):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.agent_id = AGENT
                self._driver = _Driver(graph)

            async def _ensure_connected(self):
                return None

            async def close(self):
                return None

        graphrag_handler.GraphRAGHandler = FakeHandler
        try:
            asyncio.run(graphrag_handler.wipe_tenant_graph_data(AGENT))
        finally:
            graphrag_handler.GraphRAGHandler = real_cls
            graphrag_handler._last_graphrag_config.pop(AGENT, None)
        assert "d1" not in graph.docs
        assert graph.statements and all(s["batched"] for s in graph.statements)

    def test_sources_without_state_uses_lightweight_listing_when_available():
        statuses = [{"source": "with-state.pdf", "chat_id": None}]
        ingestions = sys.modules["cat.db.cruds.ingestions"]

        async def list_statuses(agent_id):
            return list(statuses)

        ingestions.list_statuses = list_statuses
        source_calls = []

        class Handler:
            async def get_all_tenant_sources(self, collection_name, limit=None, offset=None):
                source_calls.append((collection_name, limit, offset))
                pairs = {
                    "declarative": [("with-state.pdf", None), ("legacy.pdf", None), ("legacy.pdf", None)],
                    "episodic": [("chat.pdf", "c1")],
                }[collection_name]
                skip = int(offset) if offset and str(offset).isdigit() else 0
                page = pairs[skip:skip + limit] if limit else pairs[skip:]
                nxt = str(skip + len(page)) if limit and len(page) == limit else None
                return page, nxt

            async def get_all_tenant_points(self, *a, **k):
                raise AssertionError("get_all_tenant_points must not be called when get_all_tenant_sources exists")

        ccat = types.SimpleNamespace(agent_key=AGENT, vector_memory_handler=Handler())
        with env_batch(point=2):
            found = asyncio.run(maintenance_agent._sources_without_state(ccat, ["declarative", "episodic"]))
        assert found == [("legacy.pdf", None), ("chat.pdf", "c1")], found
        assert source_calls, "get_all_tenant_sources must be used"
        assert all(limit == 2 for _, limit, _ in source_calls), source_calls
        assert {c for c, _, _ in source_calls} == {"declarative", "episodic"}, source_calls

    def test_sources_without_state_fallback_pages_points_with_finite_limit():
        statuses = [{"source": "with-state.pdf", "chat_id": None}]
        ingestions = sys.modules["cat.db.cruds.ingestions"]

        async def list_statuses(agent_id):
            return list(statuses)

        ingestions.list_statuses = list_statuses
        point_calls = []
        rows = {
            "declarative": [
                types.SimpleNamespace(payload={"metadata": {"source": "with-state.pdf"}}),
                types.SimpleNamespace(payload={"metadata": {"source": "legacy.pdf"}}),
                types.SimpleNamespace(payload={"metadata": {"source": "legacy.pdf"}}),
                types.SimpleNamespace(payload={"metadata": {"source": "chat.pdf", "chat_id": "c1"}}),
                types.SimpleNamespace(payload={"metadata": {}}),
            ],
            "episodic": [],
        }

        class Handler:
            async def get_all_tenant_points(self, collection_name, limit=None, offset=None, metadata=None, with_vectors=True):
                point_calls.append((collection_name, limit, offset, with_vectors))
                items = rows[collection_name]
                skip = int(offset) if offset and str(offset).isdigit() else 0
                page = items[skip:skip + limit] if limit else items[skip:]
                nxt = str(skip + len(page)) if limit and len(page) == limit else None
                return page, nxt

        ccat = types.SimpleNamespace(agent_key=AGENT, vector_memory_handler=Handler())
        with env_batch(point=2):
            found = asyncio.run(maintenance_agent._sources_without_state(ccat, ["declarative", "episodic"]))
        assert found == [("legacy.pdf", None), ("chat.pdf", "c1")], found
        assert point_calls, "fallback must page points"
        assert all(limit == 2 and with_vectors is False for _, limit, _, with_vectors in point_calls), point_calls

    # ── failure / retry tests ────────────────────────────────────────────────

    def test_refresh_page_failure_propagates_and_retry_converges():
        graph = TenantGraph()
        seed_refresh_fixture(graph)
        handler = make_handler(graph)
        with env_batch(point=2):
            graph.fail_on_tx = 2
            try:
                asyncio.run(handler.refresh_technology_entities(AGENT))
                raise AssertionError("a failing page transaction must propagate")
            except RuntimeError as exc:
                assert "transaction 2 failed" in str(exc), exc
            graph.fail_on_tx = None
            asyncio.run(handler.refresh_technology_entities(AGENT))
        dump = refresh_dump(graph)
        mytool = tech_id("mytool")
        assert dump["entities"][mytool]["metadata"] == json.dumps(
            {"source_documents": ["d0", "d1"], "confidence": 0.85}
        ), dump["entities"][mytool]
        assert ("d3", mytool) in dump["mentions"] and ("d4", mytool) in dump["mentions"]
        assert tech_id("oldtool") not in dump["entities"]

    def test_reembed_slice_failure_propagates_and_retry_converges():
        graph = TenantGraph()
        names = seed_reembed_fixture(graph)
        handler = make_handler(graph)
        embedder = FakeEmbedder()
        with env_batch(point=2, embed=2):
            graph.fail_on_query = lambda q, p: "UNWIND $docs AS d" in q and p.get("docs", [{}])[0].get("id") == "d3"
            try:
                asyncio.run(handler.reembed_tenant(AGENT, embedder))
                raise AssertionError("a failing slice write must propagate")
            except RuntimeError as exc:
                assert "neo4j unavailable" in str(exc), exc
            assert graph.epochs[AGENT] == "v1", "the epoch must not flip on a failed shadow build"
            assert names["v1_index"] in graph.indexes, "the old generation must stay intact"
            graph.fail_on_query = None
            asyncio.run(handler.reembed_tenant(AGENT, embedder))
        dump = reembed_dump(graph, names)
        assert dump["epoch"] == "v2"
        assert all(d["v2"] is not None and not d["v1_present"] for d in dump["docs"].values()), dump["docs"]
        assert dump["similar"]

    def test_recompute_non_done_outcome_is_logged_and_exception_propagates():
        graph = TenantGraph()
        seed_recompute_fixture(graph)
        handler = make_handler(graph)
        install_recompute_store(handler, graph)
        calls = install_extract_spy(handler, outcome={"status": "error", "reason": "llm refused"})
        logged = []
        real_log = graphrag_handler.log

        class SpyLog:
            def __getattr__(self, name):
                def _record(*a, **k):
                    logged.append((name, " ".join(str(x) for x in a)))
                return _record

        graphrag_handler.log = SpyLog()
        try:
            result = asyncio.run(handler.recompute_concept_relations(types.SimpleNamespace(), gen="g"))
        finally:
            graphrag_handler.log = real_log
        assert result is False
        assert len(calls) == 5, calls  # every source still processed after a non-done outcome
        assert any("Concept recompute for 'a.pdf' did not complete" in msg for _, msg in logged), logged

        async def boom(*a, **k):
            raise RuntimeError("llm down")

        handler._extract_concept_relations = boom
        try:
            asyncio.run(handler.recompute_concept_relations(types.SimpleNamespace(), gen="g"))
            raise AssertionError("a recompute exception must propagate")
        except RuntimeError as exc:
            assert "llm down" in str(exc), exc

    def test_gc_and_drop_failures_propagate():
        graph = TenantGraph()
        seed_reembed_fixture(graph)
        handler = make_handler(graph)
        graph.fail_on_query = lambda q, p: "IN TRANSACTIONS OF 5000 ROWS" in q
        try:
            asyncio.run(handler._gc_generation(AGENT, "v1"))
            raise AssertionError("a failing GC statement must propagate")
        except RuntimeError as exc:
            assert "neo4j unavailable" in str(exc), exc
        graph.fail_on_query = None
        graph.fail_on_query = lambda q, p: "DETACH DELETE d" in q
        try:
            asyncio.run(handler._drop_tenant_data_in_session(_Session(graph)))
            raise AssertionError("a failing drop statement must propagate")
        except RuntimeError as exc:
            assert "neo4j unavailable" in str(exc), exc

    # ── manual QA ────────────────────────────────────────────────────────────

    def manual_qa():
        print("== manual QA: tenant-wide operations streaming ==")
        # recompute
        graph = TenantGraph()
        for i in range(5):
            graph.add_doc(f"big-{i}", AGENT, DECLARATIVE, f"{i}" + "x" * 3999, {"source": "big.pdf", "chunk_index": i})
        handler = make_handler(graph)
        calls = install_recompute_store(handler, graph)
        extract_calls = install_extract_spy(handler)
        with env_batch(point=2):
            asyncio.run(handler.recompute_concept_relations(types.SimpleNamespace(), gen="gen-1"))
        print("recompute source page limits:", [(c, limit) for c, limit, _ in calls["sources"]])
        print("recompute point page limits:", [(limit, wv) for _, limit, _, wv, _ in calls["points"]])
        print("recompute selected prefix ids:", extract_calls[0]["ids"])

        # refresh
        graph = TenantGraph()
        seed_refresh_fixture(graph)
        handler = make_handler(graph)
        with env_batch(point=2):
            asyncio.run(handler.refresh_technology_entities(AGENT))
        doc_queries = [
            (q, p) for q, p in graph.queries
            if "RETURN d.id AS id, d.content AS content" in q and "c.name AS collection_name" not in q
        ]
        print("refresh document page limits:", [p.get("batch") for _, p in doc_queries])
        print("refresh transactions:", graph.execute_write_calls)
        print("refresh orphan cleanups:", len([q for q, _ in graph.queries if "DETACH DELETE e" in q and "TECHNOLOGY" in q]))
        print("refresh final graph:", json.dumps(refresh_dump(graph), sort_keys=True))

        # reembed
        graph = TenantGraph()
        names = seed_reembed_fixture(graph)
        handler = make_handler(graph)
        embedder = FakeEmbedder()
        lock_events = []
        real_acquire = tenant_write_lock.acquire_tenant_write_lock

        @asynccontextmanager
        async def spy_acquire(h, tenant_id, operation):
            resolved = tenant_id or getattr(h, "agent_id", None)
            reentrant = resolved in tenant_write_lock.GRAPH_WRITE_LOCK_HELD.get()
            lock_events.append({"operation": operation, "reentrant": reentrant})
            async with real_acquire(h, tenant_id, operation):
                yield

        graphrag_handler.acquire_tenant_write_lock = spy_acquire
        tenant_write_lock.acquire_tenant_write_lock = spy_acquire
        try:
            with env_batch(point=2, embed=2):
                asyncio.run(handler.reembed_tenant(AGENT, embedder))
        finally:
            graphrag_handler.acquire_tenant_write_lock = real_acquire
            tenant_write_lock.acquire_tenant_write_lock = real_acquire
        doc_queries = [
            (q, p) for q, p in graph.queries
            if "RETURN d.id AS id, d.content AS content, c.name AS collection_name" in q
        ]
        print("reembed document page limits:", [p.get("batch") for _, p in doc_queries])
        print("reembed embed batch sizes:", [len(c) for c in embedder.calls])
        print("reembed lock-held-during-embed flags:", embedder.lock_held_during_embed)
        print("reembed outer lock acquisitions:", len([
            e for e in lock_events if e["operation"] == "_reembed_tenant_impl" and not e["reentrant"]
        ]))
        print("reembed final state:", json.dumps(reembed_dump(graph, names), sort_keys=True))

        # GC / drop batching
        graph = TenantGraph()
        seed_reembed_fixture(graph)
        handler = make_handler(graph)
        asyncio.run(handler._gc_generation(AGENT, "v1"))
        print("gc statements batched:", [s["batched"] for s in graph.statements])
        print("gc statements:", [s["query"] for s in graph.statements])
        graph = TenantGraph()
        graph.add_doc("d1", AGENT, DECLARATIVE, "a", {"source": "a.pdf"})
        graph.collections.add((AGENT, DECLARATIVE))
        handler = make_handler(graph)
        asyncio.run(handler._drop_tenant_data_in_session(_Session(graph)))
        print("drop statements batched:", [s["batched"] for s in graph.statements])
        print("drop statements:", [s["query"] for s in graph.statements])

        # maintenance CLI source listing
        statuses = [{"source": "with-state.pdf", "chat_id": None}]
        ingestions = sys.modules["cat.db.cruds.ingestions"]

        async def list_statuses(agent_id):
            return list(statuses)

        ingestions.list_statuses = list_statuses
        source_calls = []

        class Handler:
            async def get_all_tenant_sources(self, collection_name, limit=None, offset=None):
                source_calls.append((collection_name, limit, offset))
                pairs = [("legacy.pdf", None)] if collection_name == "declarative" else []
                skip = int(offset) if offset and str(offset).isdigit() else 0
                page = pairs[skip:skip + limit] if limit else pairs[skip:]
                nxt = str(skip + len(page)) if limit and len(page) == limit else None
                return page, nxt

            async def get_all_tenant_points(self, *a, **k):
                raise AssertionError("full point read")

        ccat = types.SimpleNamespace(agent_key=AGENT, vector_memory_handler=Handler())
        with env_batch(point=2):
            found = asyncio.run(maintenance_agent._sources_without_state(ccat, ["declarative", "episodic"]))
        print("maintenance source listing calls:", source_calls)
        print("maintenance sources without state:", found)

    # ── adversarial probes ───────────────────────────────────────────────────

    def adversarial():
        print("== adversarial probes ==")
        # malformed input: missing collections / agents
        graph = TenantGraph()
        handler = make_handler(graph)
        install_recompute_store(handler, graph)
        calls = install_extract_spy(handler)
        asyncio.run(handler.recompute_concept_relations(types.SimpleNamespace(), gen="g"))
        print("malformed recompute empty tenant calls:", calls)
        asyncio.run(handler.refresh_technology_entities(AGENT))
        print("malformed refresh empty tenant transactions:", graph.execute_write_calls)
        embedder = FakeEmbedder()
        asyncio.run(handler.reembed_tenant(AGENT, embedder))
        print("malformed reembed empty tenant epoch:", graph.epochs.get(AGENT), "embed calls:", embedder.calls)

        statuses = []
        ingestions = sys.modules["cat.db.cruds.ingestions"]

        async def list_statuses(agent_id):
            return list(statuses)

        ingestions.list_statuses = list_statuses

        class EmptyHandler:
            async def get_all_tenant_sources(self, collection_name, limit=None, offset=None):
                return [], None

        ccat = types.SimpleNamespace(agent_key=AGENT, vector_memory_handler=EmptyHandler())
        print("malformed maintenance empty collections:", asyncio.run(
            maintenance_agent._sources_without_state(ccat, ["declarative", "episodic"])
        ))

        # stale state: retry after page failure + idempotent rerun
        graph = TenantGraph()
        seed_refresh_fixture(graph)
        handler = make_handler(graph)
        with env_batch(point=2):
            graph.fail_on_tx = 2
            try:
                asyncio.run(handler.refresh_technology_entities(AGENT))
            except RuntimeError as exc:
                print("stale refresh first run failed:", exc)
            graph.fail_on_tx = None
            asyncio.run(handler.refresh_technology_entities(AGENT))
            first = refresh_dump(graph)
            asyncio.run(handler.refresh_technology_entities(AGENT))
            second = refresh_dump(graph)
        print("stale refresh retry converged:", first == second)

        graph = TenantGraph()
        names = seed_reembed_fixture(graph)
        handler = make_handler(graph)
        embedder = FakeEmbedder()
        with env_batch(point=2, embed=2):
            graph.fail_on_query = lambda q, p: "UNWIND $docs AS d" in q and p.get("docs", [{}])[0].get("id") == "d3"
            try:
                asyncio.run(handler.reembed_tenant(AGENT, embedder))
            except RuntimeError as exc:
                print("stale reembed first run failed:", exc)
            print("stale reembed epoch after failure:", graph.epochs.get(AGENT))
            graph.fail_on_query = None
            asyncio.run(handler.reembed_tenant(AGENT, embedder))
            retried = reembed_dump(graph, names)
        clean_graph = TenantGraph()
        clean_names = seed_reembed_fixture(clean_graph)
        asyncio.run(make_handler(clean_graph).reembed_tenant(AGENT, FakeEmbedder()))
        clean = reembed_dump(clean_graph, clean_names)
        print("stale reembed retry converged:", retried == clean)

        # misleading success output: actual outputs
        graph = TenantGraph()
        seed_recompute_fixture(graph)
        handler = make_handler(graph)
        install_recompute_store(handler, graph)
        install_extract_spy(handler, outcome={"status": "not_ready", "reason": "llm busy"})
        logged = []
        real_log = graphrag_handler.log

        class SpyLog:
            def __getattr__(self, name):
                def _record(*a, **k):
                    logged.append((name, " ".join(str(x) for x in a)))
                return _record

        graphrag_handler.log = SpyLog()
        try:
            asyncio.run(handler.recompute_concept_relations(types.SimpleNamespace(), gen="g"))
        finally:
            graphrag_handler.log = real_log
        print("misleading recompute logged errors:", [m for n, m in logged if n == "error"])

        # long-running: none in scope (no long-running behavior is changed by this todo)
        print("long-running: none (no long-running behavior in scope)")

    # ── runner ───────────────────────────────────────────────────────────────

    if args.manual_qa:
        manual_qa()
        sys.exit(0)
    if args.adversarial:
        adversarial()
        sys.exit(0)

    TESTS = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    if args.baseline:
        TESTS = [t for t in TESTS if t.__name__.startswith("test_baseline_")]

    failed = 0
    for test in TESTS:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception:  # noqa: BLE001 - report every failure
            failed += 1
            print(f"FAIL {test.__name__}")
            traceback.print_exc()
    print(f"\ntest_tenant_ops_streaming: {len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
