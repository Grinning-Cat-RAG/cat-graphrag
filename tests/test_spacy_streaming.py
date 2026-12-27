"""Streaming spaCy graph phase and batch-safe point writes (todo 6).

Standalone, import-safe harness (the host imports every ``.py`` under the plugin): the ENTIRE body lives inside
``if __name__ == "__main__":`` so importing this file executes nothing. It stubs the external services the plugin
imports (no real Cat/Neo4j/spaCy is loaded) and drives the REAL ``GraphRAGHandler`` orchestration against an
in-memory graph at the Neo4j session boundary.

What is verified:

- baseline characterization (passes on the previous all-at-once implementation):
  - a single ``add_points_to_tenant`` call stores the Documents/embeddings and builds the whole derived structure
    (SourceFile / PART_OF / NEXT / Section / Paragraph / FormulaChunk / CHILD_OF / HAS_SUMMARY);
  - multi-batch ``add_points_to_tenant`` stores the same Documents/embeddings as one call;
  - the all-at-once spaCy phase produces the canonical graph dump of a multi-page fixture;
  - zero-vector and collection-missing writes keep their semantics;
  - similarity edges cover every point with a valid vector;
- new behavior (fails before the implementation):
  - the ingestion route (``_ROUTE_PHASE``) starts no extraction/similarity task in ``_pending_source_tasks`` while
    the outside-ingestion routes keep their behavior (``_ROUTE_SIMILARITY`` similarity task, outside writes
    scheduled);
  - ``iter_source_points`` pages with a finite limit <= ``CAT_INGESTION_POINT_BATCH_SIZE`` until ``next_offset`` is
    None (never ``limit=None``);
  - extraction runs in sub-batches of at most ``_EXTRACTION_BATCH_SIZE`` (32);
  - multi-batch ``add_points_to_tenant`` produces the same Documents/embeddings/derived graph as one call;
  - the per-page spaCy phase writes the graph per page and its canonical dump equals the all-at-once result;
  - resume with no tasks rebuilds every page; a failing chunk raises and a retry purges/rebuilds; empty extraction
    returns the same ``empty-extraction`` warning; a per-batch write failure propagates and a retry replaces the
    points without duplicate derived edges; leftover tasks are awaited/discarded.

Run as a plain script:

    python tests/test_spacy_streaming.py [--baseline] [--manual-qa] [--adversarial]
"""

if __name__ == "__main__":
    import argparse
    import asyncio
    import importlib
    import importlib.util
    import json
    import os
    import sys
    import types

    TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
    REPO_ROOT = os.path.dirname(TESTS_DIR)

    def _load_kg_harness():
        """Reuse the import-safe stub set from the sibling standalone test."""
        path = os.path.join(TESTS_DIR, "test_kg_master_switch.py")
        spec = importlib.util.spec_from_file_location("_kg_stub_harness_stream", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module._install_stubs()
        return module

    _load_kg_harness()

    _pkg = types.ModuleType("catgraphrag_streamtest")
    _pkg.__path__ = [REPO_ROOT]
    sys.modules["catgraphrag_streamtest"] = _pkg
    graphrag_handler = importlib.import_module("catgraphrag_streamtest.graphrag_handler")
    source_graph_writer = importlib.import_module("catgraphrag_streamtest.source_graph_writer")
    from cat.db.cruds import ingestions as crud_ingestions
    from cat.services.memory.models import PointStruct, VectorMemoryType

    DECLARATIVE = str(VectorMemoryType.DECLARATIVE)
    EPISODIC = str(VectorMemoryType.EPISODIC)
    PROCEDURAL = str(VectorMemoryType.PROCEDURAL)
    AGENT = "agent_stream"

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
            self.entities = {}  # id -> {"name", "type", "metadata": {...}, "embedding"}
            self.mentions = {}  # (doc_id, entity_id) -> confidence
            self.relations = {}  # (s, t, type) -> {"weight", "source_files"}
            self.similarity = set()  # (point_id, tuple(vector), collection)
            self.purges = []  # (source, collection, chat_id, phase)
            self.write_calls = []  # (n_entities, n_mentions, n_relations)
            self.extraction_calls = []  # doc ids
            self.extraction_groups = []  # sizes of the concurrent extraction groups
            self.active_extractions = 0
            self.max_active_extractions = 0
            self.extract_delay = 0.0
            self.fail_extraction_on = set()
            self.page_reads = []  # (limit, skip)
            self.document_writes = []  # rows per Document CREATE call (old or UNWIND)
            self.embedding_writes = []  # rows per embedding SET call
            self.fail_document_write_on_call: int | None = None
            self.after_outside_routes = []  # (collection, routes)
            self.queries = []  # (query, params)

        def scoped_doc_ids(self, source, collection, chat_id=None):
            wanted = {"source": source} | ({"chat_id": chat_id} if chat_id else {})
            return {
                d for d, doc in self.docs.items()
                if doc["collection"] == collection
                and all(doc["metadata"].get(k) == v for k, v in wanted.items())
            }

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

        async def execute_write(self, fn):
            raise AssertionError("execute_write not expected: _write_source_graph is replaced")

        def _dispatch(self, query, params):
            g = self.graph
            g.queries.append((query, params))
            q = query
            tenant = params.get("tenant_id")

            if "RETURN e.generation AS gen" in q:
                return _Result([{"gen": "v1"}])
            if "MERGE (e:Epoch" in q:
                return _Result()

            # ── Document CREATE (UNWIND batch or legacy per-point) ───────────
            if "CREATE (d:Document" in q:
                if "UNWIND $rows AS row" in q:
                    rows = params["rows"]
                    g.document_writes.append(len(rows))
                    if g.fail_document_write_on_call == len(g.document_writes):
                        raise RuntimeError("neo4j unavailable")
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
                if g.fail_document_write_on_call == len(g.document_writes):
                    raise RuntimeError("neo4j unavailable")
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

            # ── get_all_tenant_points (paged) ────────────────────────────────
            if (
                "SKIP $skip" in q
                and "LIMIT $limit" in q
                and "RETURN d.id AS id, d.content AS content, d.metadata AS metadata" in q
            ):
                g.page_reads.append((params.get("limit"), params.get("skip")))
                rows = g.matching_docs(tenant, params.get("collection_name"), params)
                rows.sort(key=lambda d: d["id"])
                skip = int(params.get("skip") or 0)
                limit = params.get("limit")
                chosen = rows[skip:skip + limit] if limit is not None else rows[skip:]
                out = []
                for doc in chosen:
                    record = {
                        "id": doc["id"],
                        "content": doc["content"],
                        "metadata": json.dumps(doc["metadata"]),
                    }
                    if "AS embedding" in q:
                        record["embedding"] = doc["vector"]
                    out.append(record)
                return _Result(out)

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

    def _merge_source_files(left, right):
        if right is None:
            return list(left) if left is not None else None
        if left is None:
            return list(right)
        return [x for x in left if x not in right] + list(right)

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

        async def ensure_connected(*args, **kwargs):
            return None

        async def read_generation(*args, **kwargs):
            return "v1"

        async def after_outside(collection_name, routes):
            graph.after_outside_routes.append((collection_name, dict(routes)))

        async def write_source_graph(entities, mentions, relations, operation="write source graph"):
            graph.write_calls.append((len(entities), len(mentions), len(relations)))
            ents, mens, rels = source_graph_writer.prepare_source_graph(entities, mentions, relations)
            for ent in ents:
                meta = json.loads(ent["metadata"])
                existing = graph.entities.get(ent["id"])
                if existing is None:
                    graph.entities[ent["id"]] = {
                        "name": ent.get("name"),
                        "type": ent.get("type"),
                        "metadata": {
                            "source_documents": list(meta.get("source_documents") or []),
                            "confidence": meta.get("confidence"),
                        },
                        "embedding": ent.get("embedding"),
                    }
                else:
                    docs = existing["metadata"]["source_documents"]
                    for doc_id in meta.get("source_documents") or []:
                        if doc_id not in docs:
                            docs.append(doc_id)
                    conf = meta.get("confidence")
                    if isinstance(conf, (int, float)) and not isinstance(conf, bool):
                        current = existing["metadata"].get("confidence")
                        existing["metadata"]["confidence"] = (
                            float(conf) if current is None else max(current, float(conf))
                        )
                    if existing.get("embedding") is None and ent.get("embedding") is not None:
                        existing["embedding"] = ent["embedding"]
            for mention in mens:
                graph.mentions[(mention["doc_id"], mention["entity_id"])] = float(
                    mention.get("confidence") or 0.0
                )
            for relation in rels:
                key = (relation["source_id"], relation["target_id"], relation["rel_type"])
                new_files = relation.get("source_files")
                if key in graph.relations:
                    current = graph.relations[key]
                    current["weight"] = (
                        current["weight"] + float(relation.get("weight") or 0.0)
                    ) / 2.0
                    current["source_files"] = _merge_source_files(
                        current.get("source_files"), new_files
                    )
                else:
                    graph.relations[key] = {
                        "weight": float(relation.get("weight") or 0.0),
                        "source_files": list(new_files) if new_files is not None else None,
                    }
            return 1

        async def create_similarity(point_id, vector, collection_name):
            graph.similarity.add((point_id, tuple(vector), collection_name))

        async def extract(document_id, content, metadata):
            graph.extraction_calls.append(document_id)
            if graph.active_extractions == 0:
                graph.extraction_groups.append(0)
            graph.active_extractions += 1
            graph.extraction_groups[-1] += 1
            graph.max_active_extractions = max(
                graph.max_active_extractions, graph.active_extractions
            )
            try:
                if graph.extract_delay:
                    await asyncio.sleep(graph.extract_delay)
                if document_id in graph.fail_extraction_on:
                    raise RuntimeError(f"spaCy crashed on {document_id}")
                names = [word.strip(".,") for word in content.split() if word[:1].isupper()]
                if not names:
                    return None
                source = (metadata or {}).get("source")
                source_files = (
                    [graphrag_handler.provenance_key(source, (metadata or {}).get("chat_id"))]
                    if source else None
                )
                entities = [
                    {
                        "id": f"E:{name}",
                        "name": name,
                        "type": "CONCEPT",
                        "metadata": json.dumps(
                            {"source_documents": [document_id], "confidence": 0.9}
                        ),
                        "embedding": None,
                    }
                    for name in names
                ]
                mentions = [
                    {"doc_id": document_id, "entity_id": f"E:{name}", "confidence": 0.9}
                    for name in names
                ]
                relations = [
                    {
                        "source_id": f"E:{a}",
                        "target_id": f"E:{b}",
                        "rel_type": "NEXT_TO",
                        "weight": 1.0,
                        "source_files": source_files,
                    }
                    for a, b in zip(names, names[1:])
                ]
                return {"entities": entities, "mentions": mentions, "relations": relations}
            finally:
                graph.active_extractions -= 1

        async def purge(source, collection_name, chat_id=None, phase=None):
            handler._drop_source_tasks(source, chat_id)
            graph.purges.append((source, collection_name, chat_id, phase))
            ids = graph.scoped_doc_ids(source, collection_name, chat_id)
            key = graphrag_handler.provenance_key(source, chat_id)
            for doc_id in ids:
                graph.mentions = {
                    k: v for k, v in graph.mentions.items() if k[0] != doc_id
                }
                graph.similarity = {s for s in graph.similarity if s[0] != doc_id}
            for rel_key in list(graph.relations):
                files = graph.relations[rel_key].get("source_files")
                if files is not None and key in files:
                    remaining = [f for f in files if f != key]
                    if remaining:
                        graph.relations[rel_key]["source_files"] = remaining
                    else:
                        del graph.relations[rel_key]
            linked = {entity for _, entity in graph.mentions}
            for entity in list(graph.entities):
                if entity not in linked:
                    del graph.entities[entity]
            return len(ids)

        handler._ensure_connected = ensure_connected
        handler._read_generation = read_generation
        handler._rebuild_for_generation = lambda gen, tenant_id=None: None
        handler._ensure_current_embedder = ensure_connected
        handler._after_outside_writes = after_outside
        handler._write_source_graph = write_source_graph
        handler._create_similarity_relationships = create_similarity
        handler._extract_document_graph = extract
        handler.purge_source_graph_artifacts = purge
        return handler

    # ── fixtures / helpers ───────────────────────────────────────────────────

    def set_status(row):
        async def get_status(agent_id, chat_id, source):
            return row

        crud_ingestions.get_status = get_status

    INGESTION_ROW = {"status": "processing", "phase": "embedding"}
    COMPLETED_ROW = {"status": "completed", "phase": None}

    def make_points(source, texts, chat_id=None, card=True, start_index=True, chunk_levels=None,
                    parent_ids=None, formulas=None):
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
            points.append(PointStruct(
                id=f"{source}-{chat_id or 'kb'}-{i}",
                payload={"page_content": text, "metadata": meta},
                vector=[1.0, float(i + 1)],
            ))
        if card:
            card_meta = dict(meta_base) | {"is_catalogue_card": True, "chunk_index": len(texts)}
            points.append(PointStruct(
                id=f"{source}-{chat_id or 'kb'}-card",
                payload={"page_content": "# CATALOGUE CARD\nTitle: x", "metadata": card_meta},
                vector=[1.0, 99.0],
            ))
        return points

    def seed_docs(graph, points, collection=DECLARATIVE, tenant=AGENT):
        graph.collections.add((tenant, collection))
        for point in points:
            meta = (point.payload or {}).get("metadata", {}) or {}
            graph.docs[str(point.id)] = {
                "id": str(point.id),
                "tenant_id": tenant,
                "collection": collection,
                "content": (point.payload or {}).get("page_content", ""),
                "metadata": dict(meta),
                "vector": list(point.vector) if point.vector is not None else None,
            }

    def canonical_dump(graph, source, collection, chat_id=None, tenant=AGENT):
        ids = graph.scoped_doc_ids(source, collection, chat_id)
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
            "entities": {
                e: {
                    **graph.entities[e],
                    "metadata": {
                        **graph.entities[e]["metadata"],
                        "source_documents": sorted(
                            graph.entities[e]["metadata"].get("source_documents") or []
                        ),
                    },
                }
                for e in sorted(graph.entities)
            },
            "mentions": sorted((d, e) for (d, e) in graph.mentions if d in ids),
            "relations": {
                f"{s}|{t}|{typ}": {
                    **graph.relations[(s, t, typ)],
                    "source_files": (
                        sorted(graph.relations[(s, t, typ)]["source_files"])
                        if graph.relations[(s, t, typ)].get("source_files") is not None
                        else None
                    ),
                }
                for (s, t, typ) in sorted(graph.relations)
                if key in (graph.relations[(s, t, typ)].get("source_files") or [])
            },
            "similarity": sorted((p, v, c) for p, v, c in graph.similarity if p in ids),
        }

    def expected_dump(points, source, collection, chat_id=None):
        """The canonical graph the all-at-once implementation produces for the fixture (pure, no handler)."""
        key = graphrag_handler.provenance_key(source, chat_id)
        docs = {}
        regular = []
        catalogue_id = None
        for point in points:
            meta = (point.payload or {}).get("metadata", {}) or {}
            content = (point.payload or {}).get("page_content", "")
            docs[str(point.id)] = {
                "content": content,
                "metadata": dict(meta),
                "vector": list(point.vector) if point.vector is not None else None,
            }
            if meta.get("is_catalogue_card"):
                catalogue_id = str(point.id)
                continue
            regular.append({
                "id": str(point.id),
                "chunk_index": meta.get("chunk_index"),
                "start_index": meta.get("start_index"),
                "chunk_level": meta.get("chunk_level"),
                "parent_id": meta.get("parent_id"),
                "has_formula": meta.get("has_formula", False),
                "content": content,
                "metadata": meta,
            })
        regular.sort(
            key=lambda r: r["start_index"] if r.get("start_index") is not None else r["chunk_index"]
        )
        ids = [r["id"] for r in regular]
        next_edges = sorted((ids[i], ids[i + 1]) for i in range(len(ids) - 1))
        labels = {}
        for r in regular:
            if r.get("chunk_level") == "section":
                labels.setdefault(r["id"], set()).add("Section")
            if r.get("chunk_level") == "paragraph":
                labels.setdefault(r["id"], set()).add("Paragraph")
            if r.get("has_formula"):
                labels.setdefault(r["id"], set()).add("FormulaChunk")
        child_of = sorted(
            (r["id"], r["parent_id"]) for r in regular if r.get("parent_id")
        )
        has_summary = sorted([(key, catalogue_id)]) if catalogue_id else []

        entities = {}
        mentions = {}
        relations = {}
        for r in regular:
            content = r["content"]
            meta = r["metadata"]
            if not content.strip():
                continue
            if meta.get("image") is True or meta.get("image_file") or meta.get("image_mime_type"):
                continue
            if graphrag_handler.GraphRAGHandler._looks_binary_content(content):
                continue
            if graphrag_handler.GraphRAGHandler._looks_like_catalogue_card_content(content):
                continue
            if not any(ch.isalnum() for ch in content):
                continue
            names = [word.strip(".,") for word in content.split() if word[:1].isupper()]
            if not names:
                continue
            for name in names:
                entity_id = f"E:{name}"
                existing = entities.get(entity_id)
                if existing is None:
                    entities[entity_id] = {
                        "name": name,
                        "type": "CONCEPT",
                        "metadata": {"source_documents": [r["id"]], "confidence": 0.9},
                        "embedding": None,
                    }
                else:
                    if r["id"] not in existing["metadata"]["source_documents"]:
                        existing["metadata"]["source_documents"].append(r["id"])
                    existing["metadata"]["confidence"] = max(
                        existing["metadata"]["confidence"], 0.9
                    )
                mentions[(r["id"], entity_id)] = 0.9
            for a, b in zip(names, names[1:]):
                rel_key = (f"E:{a}", f"E:{b}", "NEXT_TO")
                if rel_key in relations:
                    current = relations[rel_key]
                    current["weight"] = (current["weight"] + 1.0) / 2.0
                    current["source_files"] = _merge_source_files(
                        current.get("source_files"), [key]
                    )
                else:
                    relations[rel_key] = {"weight": 1.0, "source_files": [key]}
        similarity = sorted(
            (str(p.id), tuple(p.vector), collection)
            for p in points
            if p.vector and _valid_vector(p.vector)
        )
        return {
            "docs": docs,
            "sourcefiles": [key],
            "part_of": sorted((d, key) for d in ids),
            "next": next_edges,
            "labels": {d: sorted(v) for d, v in sorted(labels.items())},
            "child_of": child_of,
            "has_summary": has_summary,
            "entities": {
                e: {
                    **entities[e],
                    "metadata": {
                        **entities[e]["metadata"],
                        "source_documents": sorted(
                            entities[e]["metadata"].get("source_documents") or []
                        ),
                    },
                }
                for e in sorted(entities)
            },
            "mentions": sorted(mentions),
            "relations": {
                f"{s}|{t}|{typ}": {
                    **relations[(s, t, typ)],
                    "source_files": (
                        sorted(relations[(s, t, typ)]["source_files"])
                        if relations[(s, t, typ)].get("source_files") is not None
                        else None
                    ),
                }
                for (s, t, typ) in sorted(relations)
            },
            "similarity": similarity,
        }

    def _valid_vector(vector):
        return graphrag_handler.GraphRAGHandler._is_valid_vector(
            graphrag_handler.GraphRAGHandler.__new__(graphrag_handler.GraphRAGHandler),
            list(vector),
        )

    async def _drain(handler):
        tasks = list(handler._pending_entity_tasks)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        handler._pending_entity_tasks = [t for t in handler._pending_entity_tasks if not t.done()]

    async def seed_source(graph, points, collection=DECLARATIVE):
        """Write the points through ``add_points_to_tenant`` (Documents + derived graph) and drain any tasks."""
        graph.collections.add((AGENT, collection))
        seeder = make_handler(graph)
        set_status(INGESTION_ROW)
        await seeder.add_points_to_tenant(collection, points)
        meta = (points[0].payload or {}).get("metadata", {}) or {}
        await seeder.finalize_source_graph(collection, meta.get("source"), meta.get("chat_id"))
        await _drain(seeder)
        graph.extraction_calls.clear()
        graph.extraction_groups.clear()
        graph.max_active_extractions = 0

    # ── baseline characterization tests (pass on the previous implementation) ─

    async def test_baseline_single_call_add_points_documents_embeddings_derived_graph():
        graph = FakeGraph()
        graph.collections.add((AGENT, DECLARATIVE))
        handler = make_handler(graph)
        set_status(INGESTION_ROW)
        points = make_points(
            "a.pdf",
            ["Alice met Bob", "Carol saw Dave", "Erin met Frank"],
            chunk_levels=["section", "paragraph", None],
            parent_ids=[None, "a.pdf-kb-0", None],
            formulas=[False, False, True],
        )
        await handler.add_points_to_tenant(DECLARATIVE, points)
        await handler.finalize_source_graph(DECLARATIVE, "a.pdf")
        await _drain(handler)
        expected = expected_dump(points, "a.pdf", DECLARATIVE)
        dump = canonical_dump(graph, "a.pdf", DECLARATIVE)
        assert dump["docs"] == expected["docs"], dump["docs"]
        assert dump["sourcefiles"] == expected["sourcefiles"], dump["sourcefiles"]
        assert dump["part_of"] == expected["part_of"], dump["part_of"]
        assert dump["next"] == expected["next"], dump["next"]
        assert dump["labels"] == expected["labels"], dump["labels"]
        assert dump["child_of"] == expected["child_of"], dump["child_of"]
        assert dump["has_summary"] == expected["has_summary"], dump["has_summary"]
        print("PASS test_baseline_single_call_add_points_documents_embeddings_derived_graph")

    async def test_baseline_multi_batch_documents_and_embeddings_equal_one_call():
        points = make_points("a.pdf", ["Alice met Bob", "Carol saw Dave", "Erin met Frank"])
        graph_one = FakeGraph()
        graph_one.collections.add((AGENT, DECLARATIVE))
        handler_one = make_handler(graph_one)
        set_status(INGESTION_ROW)
        await handler_one.add_points_to_tenant(DECLARATIVE, points)
        await _drain(handler_one)

        graph_two = FakeGraph()
        graph_two.collections.add((AGENT, DECLARATIVE))
        handler_two = make_handler(graph_two)
        set_status(INGESTION_ROW)
        await handler_two.add_points_to_tenant(DECLARATIVE, points[:2])
        await handler_two.add_points_to_tenant(DECLARATIVE, points[2:])
        await _drain(handler_two)

        assert graph_one.docs == graph_two.docs, (graph_one.docs, graph_two.docs)
        print("PASS test_baseline_multi_batch_documents_and_embeddings_equal_one_call")

    async def test_baseline_all_at_once_spacy_phase_canonical_graph_dump():
        points = make_points(
            "a.pdf",
            ["Alice met Bob", "Carol saw Dave", "Erin met Frank", "Grace met Heidi", "Ivan met Judy"],
            chunk_levels=["section", "paragraph", None, None, None],
            parent_ids=[None, "a.pdf-kb-0", None, None, None],
            formulas=[False, False, True, False, False],
        )
        graph = FakeGraph()
        await seed_source(graph, points)
        handler = make_handler(graph)
        set_status(INGESTION_ROW)
        result = await handler.run_spacy_extraction_phase("a.pdf", DECLARATIVE)
        expected = expected_dump(points, "a.pdf", DECLARATIVE)
        dump = canonical_dump(graph, "a.pdf", DECLARATIVE)
        assert result["status"] == "done", result
        assert result["processed"] == sum(
            len([w for w in p.payload["page_content"].split() if w[:1].isupper()])
            + max(0, len([w for w in p.payload["page_content"].split() if w[:1].isupper()]) - 1)
            for p in points if not p.payload["metadata"].get("is_catalogue_card")
        ), result
        assert dump == expected, f"canonical dump differs:\n{dump}\n!=\n{expected}"
        print("PASS test_baseline_all_at_once_spacy_phase_canonical_graph_dump")

    async def test_baseline_zero_vector_and_collection_missing_unchanged():
        # zero vector: stored without embedding, counter incremented, valid point keeps its vector
        graph = FakeGraph()
        graph.collections.add((AGENT, DECLARATIVE))
        handler = make_handler(graph)
        set_status(INGESTION_ROW)
        points = [
            PointStruct(
                id="zero-0",
                payload={"page_content": "Alice met Bob", "metadata": {"source": "z.pdf", "chunk_index": 0}},
                vector=[0.0, 0.0],
            ),
            PointStruct(
                id="valid-1",
                payload={"page_content": "Carol saw Dave", "metadata": {"source": "z.pdf", "chunk_index": 1}},
                vector=[1.0, 2.0],
            ),
        ]
        await handler.add_points_to_tenant(DECLARATIVE, points)
        await handler.finalize_source_graph(DECLARATIVE, "z.pdf")
        await _drain(handler)
        assert graph.docs["zero-0"]["vector"] is None, graph.docs["zero-0"]
        assert graph.docs["valid-1"]["vector"] == [1.0, 2.0], graph.docs["valid-1"]
        assert getattr(handler, "_zero_norm_dropped", 0) == 1, getattr(handler, "_zero_norm_dropped", 0)
        assert ("zero-0", "z.pdf") in graph.part_of and ("valid-1", "z.pdf") in graph.part_of

        # collection missing: no Document, no embedding, no derived edges
        missing = FakeGraph()
        handler_missing = make_handler(missing)
        set_status(INGESTION_ROW)
        await handler_missing.add_points_to_tenant(DECLARATIVE, points)
        await handler_missing.finalize_source_graph(DECLARATIVE, "z.pdf")
        await _drain(handler_missing)
        assert missing.docs == {}, missing.docs
        assert missing.part_of == set() and missing.next_edges == set(), (missing.part_of, missing.next_edges)
        assert missing.has_summary == set(), missing.has_summary
        print("PASS test_baseline_zero_vector_and_collection_missing_unchanged")

    async def test_baseline_similarity_edges_unchanged():
        points = make_points("a.pdf", ["Alice met Bob", "Carol saw Dave"])
        graph = FakeGraph()
        await seed_source(graph, points)
        handler = make_handler(graph)
        set_status(INGESTION_ROW)
        await handler.run_spacy_extraction_phase("a.pdf", DECLARATIVE)
        expected = expected_dump(points, "a.pdf", DECLARATIVE)["similarity"]
        assert sorted(graph.similarity) == expected, (sorted(graph.similarity), expected)
        print("PASS test_baseline_similarity_edges_unchanged")

    async def test_route_phase_spawns_no_tasks():
        """The ingestion route starts no per-point extraction/similarity task: the spaCy phase owns both."""
        graph = FakeGraph()
        graph.collections.add((AGENT, DECLARATIVE))
        handler = make_handler(graph)
        set_status(INGESTION_ROW)
        await handler.add_point_to_tenant(
            DECLARATIVE, "Alice met Bob", [1.0, 2.0],
            {"source": "a.pdf", "chunk_index": 0}, "p1",
        )
        tracked = handler._pending_source_tasks.get(("a.pdf", None), [])
        assert tracked == [], f"the ingestion route started tasks: {tracked}"
        assert handler._pending_entity_tasks == [], handler._pending_entity_tasks
        await _drain(handler)
        print("PASS test_route_phase_spawns_no_tasks")

    async def test_multi_batch_derived_graph_links_across_batches():
        """The derived graph is rebuilt from the whole source index: the cross-batch NEXT edge is present."""
        points = make_points("a.pdf", ["Alice met Bob", "Carol saw Dave", "Erin met Frank"])
        graph = FakeGraph()
        graph.collections.add((AGENT, DECLARATIVE))
        handler = make_handler(graph)
        set_status(INGESTION_ROW)
        await handler.add_points_to_tenant(DECLARATIVE, points[:2])
        await handler.add_points_to_tenant(DECLARATIVE, points[2:])
        await handler.finalize_source_graph(DECLARATIVE, "a.pdf")
        await _drain(handler)
        assert ("a.pdf-kb-1", "a.pdf-kb-2") in graph.next_edges, graph.next_edges
        print("PASS test_multi_batch_derived_graph_links_across_batches")

    # ── new behavior tests (fail before the implementation) ──────────────────

    async def test_route_phase_add_point_creates_no_tasks_while_outside_routes_still_spawn():
        graph = FakeGraph()
        graph.collections.add((AGENT, DECLARATIVE))
        handler = make_handler(graph)

        # ingestion route: no extraction task, no similarity task
        set_status(INGESTION_ROW)
        await handler.add_point_to_tenant(
            DECLARATIVE, "Alice met Bob", [1.0, 2.0],
            {"source": "a.pdf", "chunk_index": 0}, "p1",
        )
        assert handler._pending_source_tasks == {}, handler._pending_source_tasks
        assert handler._pending_entity_tasks == [], handler._pending_entity_tasks

        # _ROUTE_SIMILARITY (no source): the similarity task is still spawned
        set_status(None)
        await handler.add_point_to_tenant(
            DECLARATIVE, "Carol saw Dave", [1.0, 2.0], {}, "p2",
        )
        assert handler._pending_source_tasks == {}, handler._pending_source_tasks
        await _drain(handler)
        assert ("p2", (1.0, 2.0), DECLARATIVE) in graph.similarity, graph.similarity

        # outside writes: no tasks, the outside work is scheduled
        graph.after_outside_routes.clear()
        set_status(None)
        await handler.add_point_to_tenant(
            DECLARATIVE, "Erin met Frank", [1.0, 2.0],
            {"source": "b.pdf", "chunk_index": 0}, "p3",
        )
        assert handler._pending_source_tasks == {}, handler._pending_source_tasks
        assert graph.after_outside_routes[-1][1] == {("b.pdf", None): graphrag_handler._ROUTE_JOB}, (
            graph.after_outside_routes
        )

        set_status(COMPLETED_ROW)
        await handler.add_point_to_tenant(
            DECLARATIVE, "Grace met Heidi", [1.0, 2.0],
            {"source": "c.pdf", "chunk_index": 0}, "p4",
        )
        assert handler._pending_source_tasks == {}, handler._pending_source_tasks
        assert graph.after_outside_routes[-1][1] == {("c.pdf", None): graphrag_handler._ROUTE_RESUME}, (
            graph.after_outside_routes
        )

        # procedures: nothing
        graph.collections.add((AGENT, PROCEDURAL))
        graph.after_outside_routes.clear()
        await handler.add_point_to_tenant(
            PROCEDURAL, "Ivan met Judy", [1.0, 2.0],
            {"source": "tool", "chunk_index": 0}, "p5",
        )
        assert handler._pending_source_tasks == {}, handler._pending_source_tasks
        assert graph.after_outside_routes[-1][1] == {("tool", None): graphrag_handler._ROUTE_NONE}, (
            graph.after_outside_routes
        )
        print("PASS test_route_phase_add_point_creates_no_tasks_while_outside_routes_still_spawn")

    async def test_iter_source_points_pages_with_finite_limit_until_next_offset_none():
        points = make_points("a.pdf", ["Alice met Bob", "Carol saw Dave", "Erin met Frank",
                                        "Grace met Heidi", "Ivan met Judy"], card=False)
        graph = FakeGraph()
        seed_docs(graph, points)
        handler = make_handler(graph)
        old = os.environ.get("CAT_INGESTION_POINT_BATCH_SIZE")
        os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = "2"
        try:
            pages = []
            async for page in handler.iter_source_points(DECLARATIVE, "a.pdf", with_vectors=True):
                pages.append(page)
            assert [len(p) for p in pages] == [2, 2, 1], [len(p) for p in pages]
            assert all(p.vector is not None for page in pages for p in page)
            assert graph.page_reads == [(2, 0), (2, 2), (2, 4)], graph.page_reads
            assert all(limit is not None and limit <= 2 for limit, _ in graph.page_reads)

            graph.page_reads.clear()
            pages = []
            async for page in handler.iter_source_points(
                DECLARATIVE, "a.pdf", with_vectors=False, page_size=3
            ):
                pages.append(page)
            assert [len(p) for p in pages] == [3, 2], [len(p) for p in pages]
            assert all(p.vector is None for page in pages for p in page)
            assert graph.page_reads == [(3, 0), (3, 3)], graph.page_reads
        finally:
            if old is None:
                os.environ.pop("CAT_INGESTION_POINT_BATCH_SIZE", None)
            else:
                os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = old
        print("PASS test_iter_source_points_pages_with_finite_limit_until_next_offset_none")

    async def test_source_pages_read_with_finite_limit_at_most_point_batch_size():
        points = make_points("a.pdf", ["Alice met Bob", "Carol saw Dave", "Erin met Frank",
                                        "Grace met Heidi", "Ivan met Judy"], card=False)
        graph = FakeGraph()
        seed_docs(graph, points)
        handler = make_handler(graph)
        old = os.environ.get("CAT_INGESTION_POINT_BATCH_SIZE")
        os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = "2"
        try:
            result = await handler.run_spacy_extraction_phase("a.pdf", DECLARATIVE)
            assert result["status"] == "done", result
            assert graph.page_reads == [(2, 0), (2, 2), (2, 4)], graph.page_reads
            assert all(limit is not None and limit <= 2 for limit, _ in graph.page_reads)
            assert sorted(graph.extraction_calls) == sorted(str(p.id) for p in points)
        finally:
            if old is None:
                os.environ.pop("CAT_INGESTION_POINT_BATCH_SIZE", None)
            else:
                os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = old
        print("PASS test_source_pages_read_with_finite_limit_at_most_point_batch_size")

    async def test_extraction_sub_batches_at_most_32():
        texts = [f"Alice met Bob {i}" for i in range(40)]
        points = make_points("a.pdf", texts, card=False)
        graph = FakeGraph()
        seed_docs(graph, points)
        handler = make_handler(graph)
        graph.extract_delay = 0.01
        old = os.environ.get("CAT_INGESTION_POINT_BATCH_SIZE")
        os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = "100"
        try:
            result = await handler.run_spacy_extraction_phase("a.pdf", DECLARATIVE)
            assert result["status"] == "done", result
            assert graph.max_active_extractions <= 32, graph.max_active_extractions
            assert graph.max_active_extractions > 1, graph.max_active_extractions
            assert len(graph.extraction_calls) == 40, len(graph.extraction_calls)
            assert graph.extraction_groups == [32, 8], graph.extraction_groups
        finally:
            if old is None:
                os.environ.pop("CAT_INGESTION_POINT_BATCH_SIZE", None)
            else:
                os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = old
        print("PASS test_extraction_sub_batches_at_most_32")

    async def entity_embedding_probe(batch_size=2, fail_on_call=None):
        names = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"]
        graph = FakeGraph()
        handler = make_handler(graph)
        handler._enable_entity_embeddings = True

        class FakeEntity:
            def __init__(self, name):
                self.name = name
                self.type = graphrag_handler.EntityType.CONCEPT
                self.confidence = 0.9

        class FakeExtraction:
            def __init__(self, entities):
                self.entities = entities
                self.relations = []

        class FakeEntityExtractor:
            async def extract(self, content, document_id, metadata):
                return FakeExtraction([FakeEntity(name) for name in names])

            @staticmethod
            def get_entity_hash(name, entity_type, tenant_id):
                return f"E:{name}"

        class SpyEmbedder:
            def __init__(self):
                self.calls = []

            def embed_documents(self, texts):
                self.calls.append(list(texts))
                if fail_on_call is not None and len(self.calls) == fail_on_call:
                    raise RuntimeError("embedder unavailable")
                return [[float(len(text)), 1.0] for text in texts]

        embedder = SpyEmbedder()
        handler._entity_extractor = FakeEntityExtractor()
        handler._embedder = embedder

        rabbit = sys.modules["cat.rabbit_hole"]
        batching = sys.modules["cat.rabbit_hole.batching"]
        old_runner = getattr(rabbit, "run_in_ingestion_executor", None)
        old_embed_batch = batching.embed_batch_size

        async def run_inline(func, *args, **kwargs):
            return func(*args, **kwargs)

        rabbit.run_in_ingestion_executor = run_inline
        batching.embed_batch_size = lambda: batch_size
        try:
            result = await graphrag_handler.GraphRAGHandler._extract_document_graph(
                handler, "doc-1", "Alpha Beta Gamma Delta Epsilon", {"source": "a.pdf"}
            )
        finally:
            if old_runner is None:
                delattr(rabbit, "run_in_ingestion_executor")
            else:
                rabbit.run_in_ingestion_executor = old_runner
            batching.embed_batch_size = old_embed_batch
        return result, embedder.calls, names

    async def test_extract_document_graph_embeds_entity_names_in_batches():
        result, calls, names = await entity_embedding_probe(batch_size=2)
        lowered = [name.lower() for name in names]
        assert result is not None, "no extraction result"
        assert [len(call) for call in calls] == [2, 2, 1], calls
        assert all(len(call) <= 2 for call in calls), calls
        assert [name for call in calls for name in call] == lowered, calls
        entities = result["entities"]
        assert [ent["name"] for ent in entities] == lowered, entities
        for ent, name in zip(entities, lowered):
            assert ent["embedding"] == [float(len(name)), 1.0], (ent["name"], ent["embedding"])
        print("PASS _extract_document_graph embeds entity names in embed_batch_size slices")

    async def test_multi_batch_add_points_derived_graph_equals_one_call():
        points = make_points("a.pdf", ["Alice met Bob", "Carol saw Dave", "Erin met Frank",
                                        "Grace met Heidi", "Ivan met Judy"])
        graph_one = FakeGraph()
        graph_one.collections.add((AGENT, DECLARATIVE))
        handler_one = make_handler(graph_one)
        set_status(INGESTION_ROW)
        await handler_one.add_points_to_tenant(DECLARATIVE, points)
        await handler_one.finalize_source_graph(DECLARATIVE, "a.pdf")
        await _drain(handler_one)

        graph_two = FakeGraph()
        graph_two.collections.add((AGENT, DECLARATIVE))
        handler_two = make_handler(graph_two)
        set_status(INGESTION_ROW)
        await handler_two.add_points_to_tenant(DECLARATIVE, points[:3])
        await handler_two.add_points_to_tenant(DECLARATIVE, points[3:])
        await handler_two.finalize_source_graph(DECLARATIVE, "a.pdf")
        await _drain(handler_two)

        dump_one = canonical_dump(graph_one, "a.pdf", DECLARATIVE)
        dump_two = canonical_dump(graph_two, "a.pdf", DECLARATIVE)
        assert dump_one == dump_two, f"multi-batch derived graph differs:\n{dump_two}\n!=\n{dump_one}"
        assert ("a.pdf-kb-2", "a.pdf-kb-3") in graph_two.next_edges, graph_two.next_edges
        print("PASS test_multi_batch_add_points_derived_graph_equals_one_call")

    async def test_add_points_to_tenant_unwind_slices_at_most_point_batch_size():
        points = make_points("a.pdf", ["Alice met Bob", "Carol saw Dave", "Erin met Frank",
                                        "Grace met Heidi", "Ivan met Judy"], card=False)
        graph = FakeGraph()
        graph.collections.add((AGENT, DECLARATIVE))
        handler = make_handler(graph)
        set_status(INGESTION_ROW)
        old = os.environ.get("CAT_INGESTION_POINT_BATCH_SIZE")
        os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = "2"
        try:
            result = await handler.add_points_to_tenant(DECLARATIVE, points)
            await _drain(handler)
            assert getattr(result, "status", None) == "completed", result
            assert graph.document_writes == [2, 2, 1], graph.document_writes
            assert graph.embedding_writes == [2, 2, 1], graph.embedding_writes
            assert len(graph.docs) == 5, graph.docs
        finally:
            if old is None:
                os.environ.pop("CAT_INGESTION_POINT_BATCH_SIZE", None)
            else:
                os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = old
        print("PASS test_add_points_to_tenant_unwind_slices_at_most_point_batch_size")

    async def test_per_page_spacy_phase_canonical_graph_dump_equals_all_at_once():
        points = make_points(
            "a.pdf",
            ["Alice met Bob", "Carol saw Dave", "Erin met Frank", "Grace met Heidi", "Ivan met Judy"],
            chunk_levels=["section", "paragraph", None, None, None],
            parent_ids=[None, "a.pdf-kb-0", None, None, None],
            formulas=[False, False, True, False, False],
        )
        graph = FakeGraph()
        await seed_source(graph, points)
        handler = make_handler(graph)
        old = os.environ.get("CAT_INGESTION_POINT_BATCH_SIZE")
        os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = "2"
        try:
            result = await handler.run_spacy_extraction_phase("a.pdf", DECLARATIVE)
            assert result["status"] == "done", result
            expected = expected_dump(points, "a.pdf", DECLARATIVE)
            dump = canonical_dump(graph, "a.pdf", DECLARATIVE)
            assert dump == expected, f"per-page canonical dump differs:\n{dump}\n!=\n{expected}"
            assert len(graph.write_calls) == 3, graph.write_calls
            assert [n for n, _, _ in graph.write_calls] == [4, 4, 2], graph.write_calls
        finally:
            if old is None:
                os.environ.pop("CAT_INGESTION_POINT_BATCH_SIZE", None)
            else:
                os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = old
        print("PASS test_per_page_spacy_phase_canonical_graph_dump_equals_all_at_once")

    async def test_resume_with_no_tasks_rebuilds_every_page():
        points = make_points("a.pdf", ["Alice met Bob", "Carol saw Dave", "Erin met Frank",
                                        "Grace met Heidi", "Ivan met Judy"], card=False)
        graph = FakeGraph()
        await seed_source(graph, points)
        handler = make_handler(graph)
        old = os.environ.get("CAT_INGESTION_POINT_BATCH_SIZE")
        os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = "2"
        try:
            result = await handler.run_spacy_extraction_phase("a.pdf", DECLARATIVE)
            assert result["status"] == "done", result
            assert sorted(graph.extraction_calls) == sorted(str(p.id) for p in points)
            assert canonical_dump(graph, "a.pdf", DECLARATIVE) == expected_dump(
                points, "a.pdf", DECLARATIVE
            )
        finally:
            if old is None:
                os.environ.pop("CAT_INGESTION_POINT_BATCH_SIZE", None)
            else:
                os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = old
        print("PASS test_resume_with_no_tasks_rebuilds_every_page")

    async def test_one_chunk_extraction_raises_phase_error_and_retry_rebuilds():
        points = make_points("a.pdf", ["Alice met Bob", "Carol saw Dave", "Erin met Frank",
                                        "Grace met Heidi", "Ivan met Judy"], card=False)
        graph = FakeGraph()
        await seed_source(graph, points)
        handler = make_handler(graph)
        graph.fail_extraction_on = {"a.pdf-kb-2"}
        old = os.environ.get("CAT_INGESTION_POINT_BATCH_SIZE")
        os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = "2"
        try:
            try:
                await handler.run_spacy_extraction_phase("a.pdf", DECLARATIVE)
                raise AssertionError("the extraction failure did not propagate")
            except RuntimeError as exc:
                assert "spaCy crashed" in str(exc), exc
            assert graph.purges, "the phase must purge before extracting"
            graph.fail_extraction_on = set()
            result = await handler.run_spacy_extraction_phase("a.pdf", DECLARATIVE)
            assert result["status"] == "done", result
            assert canonical_dump(graph, "a.pdf", DECLARATIVE) == expected_dump(
                points, "a.pdf", DECLARATIVE
            )
        finally:
            if old is None:
                os.environ.pop("CAT_INGESTION_POINT_BATCH_SIZE", None)
            else:
                os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = old
        print("PASS test_one_chunk_extraction_raises_phase_error_and_retry_rebuilds")

    async def test_empty_extraction_returns_same_warning_on_done():
        points = make_points("a.pdf", ["nothing here", "still nothing"], card=False)
        graph = FakeGraph()
        seed_docs(graph, points)
        handler = make_handler(graph)
        old = os.environ.get("CAT_INGESTION_POINT_BATCH_SIZE")
        os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = "1"
        try:
            result = await handler.run_spacy_extraction_phase("a.pdf", DECLARATIVE)
            assert result["status"] == "done", result
            assert result["processed"] == 0, result
            warnings = result.get("warnings") or []
            assert len(warnings) == 1 and warnings[0]["code"] == "empty-extraction", result
            char_count = sum(len(p.payload["page_content"]) for p in points)
            assert warnings[0]["message"] == (
                f"no entities found in {char_count} chars of {len(points)} chunks for 'a.pdf'"
            ), warnings[0]["message"]
        finally:
            if old is None:
                os.environ.pop("CAT_INGESTION_POINT_BATCH_SIZE", None)
            else:
                os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = old
        print("PASS test_empty_extraction_returns_same_warning_on_done")

    async def test_per_batch_add_points_failure_propagates_and_retry_replaces_without_duplicate_edges():
        points = make_points("a.pdf", ["Alice met Bob", "Carol saw Dave", "Erin met Frank",
                                        "Grace met Heidi", "Ivan met Judy"])
        graph = FakeGraph()
        graph.collections.add((AGENT, DECLARATIVE))
        handler = make_handler(graph)
        set_status(INGESTION_ROW)
        old = os.environ.get("CAT_INGESTION_POINT_BATCH_SIZE")
        os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = "2"
        try:
            graph.fail_document_write_on_call = 2
            try:
                await handler.add_points_to_tenant(DECLARATIVE, points)
                raise AssertionError("the per-batch write failure did not propagate")
            except RuntimeError as exc:
                assert "neo4j unavailable" in str(exc), exc
            assert 0 < len(graph.docs) < len(points), graph.docs
            assert graph.sourcefiles == set(), "the derived graph must not be built after a failed batch"
            graph.fail_document_write_on_call = None
            await handler.add_points_to_tenant(DECLARATIVE, points)
            await handler.finalize_source_graph(DECLARATIVE, "a.pdf")
            await _drain(handler)
            expected = expected_dump(points, "a.pdf", DECLARATIVE)
            dump = canonical_dump(graph, "a.pdf", DECLARATIVE)
            for key in ("docs", "sourcefiles", "part_of", "next", "labels", "child_of", "has_summary"):
                assert dump[key] == expected[key], (key, dump[key], expected[key])
            assert len(graph.next_edges) == len(expected["next"]), graph.next_edges
            assert len(graph.has_summary) == 1, graph.has_summary
        finally:
            if old is None:
                os.environ.pop("CAT_INGESTION_POINT_BATCH_SIZE", None)
            else:
                os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = old
        print("PASS test_per_batch_add_points_failure_propagates_and_retry_replaces_without_duplicate_edges")

    async def test_leftover_tasks_are_awaited_and_discarded():
        points = make_points("a.pdf", ["Alice met Bob", "Carol saw Dave"], card=False)
        graph = FakeGraph()
        await seed_source(graph, points)
        handler = make_handler(graph)
        metadata = {"source": "a.pdf"}
        stale = asyncio.create_task(
            handler._extract_document_graph("stale-0", "Ghost met Phantom", metadata),
            name=f"{graphrag_handler._EXTRACTION_TASK_PREFIX}stale-0",
        )
        handler._pending_entity_tasks.append(stale)
        handler._track_source_task(metadata, stale)
        result = await handler.run_spacy_extraction_phase("a.pdf", DECLARATIVE)
        assert result["status"] == "done", result
        assert stale.done(), "the leftover task was not awaited"
        assert ("a.pdf", None) not in handler._pending_source_tasks
        assert canonical_dump(graph, "a.pdf", DECLARATIVE) == expected_dump(
            points, "a.pdf", DECLARATIVE
        )
        print("PASS test_leftover_tasks_are_awaited_and_discarded")

    async def test_add_point_to_tenant_returns_same_point_struct():
        graph = FakeGraph()
        graph.collections.add((AGENT, DECLARATIVE))
        handler = make_handler(graph)
        set_status(INGESTION_ROW)
        result = await handler.add_point_to_tenant(
            DECLARATIVE, "Alice met Bob", [1.0, 2.0],
            {"source": "a.pdf", "chunk_index": 0}, "p1",
        )
        assert result is not None, result
        assert result.id == "p1", result.id
        assert result.payload == {
            "id": "p1",
            "page_content": "Alice met Bob",
            "metadata": {"source": "a.pdf", "chunk_index": 0},
            "tenant_id": AGENT,
        }, result.payload
        assert result.vector == [1.0, 2.0], result.vector
        await _drain(handler)
        print("PASS test_add_point_to_tenant_returns_same_point_struct")

    BASELINE_TESTS = [
        test_baseline_single_call_add_points_documents_embeddings_derived_graph,
        test_baseline_multi_batch_documents_and_embeddings_equal_one_call,
        test_baseline_all_at_once_spacy_phase_canonical_graph_dump,
        test_baseline_zero_vector_and_collection_missing_unchanged,
        test_baseline_similarity_edges_unchanged,
        test_route_phase_spawns_no_tasks,
        test_multi_batch_derived_graph_links_across_batches,
    ]
    NEW_BEHAVIOR_TESTS = [
        test_route_phase_add_point_creates_no_tasks_while_outside_routes_still_spawn,
        test_iter_source_points_pages_with_finite_limit_until_next_offset_none,
        test_source_pages_read_with_finite_limit_at_most_point_batch_size,
        test_extraction_sub_batches_at_most_32,
        test_extract_document_graph_embeds_entity_names_in_batches,
        test_multi_batch_add_points_derived_graph_equals_one_call,
        test_add_points_to_tenant_unwind_slices_at_most_point_batch_size,
        test_per_page_spacy_phase_canonical_graph_dump_equals_all_at_once,
        test_resume_with_no_tasks_rebuilds_every_page,
        test_one_chunk_extraction_raises_phase_error_and_retry_rebuilds,
        test_empty_extraction_returns_same_warning_on_done,
        test_per_batch_add_points_failure_propagates_and_retry_replaces_without_duplicate_edges,
        test_leftover_tasks_are_awaited_and_discarded,
        test_add_point_to_tenant_returns_same_point_struct,
    ]

    async def run_tests(tests):
        failed = 0
        for test in tests:
            try:
                await test()
            except Exception as exc:  # noqa: BLE001 - report every failure
                failed += 1
                import traceback
                traceback.print_exc()
                print(f"FAIL {test.__name__}: {exc}")
        print(f"\ntest_spacy_streaming: {len(tests) - failed}/{len(tests)} passed")
        return failed

    async def manual_qa():
        """Print the bounded-call counters and the canonical dump equality on the fake graph."""
        old = os.environ.get("CAT_INGESTION_POINT_BATCH_SIZE")
        try:
            # Scenario A: 5 chunks + card, page size 2 -> 3 pages, one write per page
            points = make_points(
                "a.pdf",
                ["Alice met Bob", "Carol saw Dave", "Erin met Frank", "Grace met Heidi", "Ivan met Judy"],
                chunk_levels=["section", "paragraph", None, None, None],
                parent_ids=[None, "a.pdf-kb-0", None, None, None],
                formulas=[False, False, True, False, False],
            )
            graph = FakeGraph()
            await seed_source(graph, points)
            handler = make_handler(graph)
            graph.extract_delay = 0.01
            os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = "2"
            result = await handler.run_spacy_extraction_phase("a.pdf", DECLARATIVE)
            expected = expected_dump(points, "a.pdf", DECLARATIVE)
            dump = canonical_dump(graph, "a.pdf", DECLARATIVE)
            print("MANUAL QA scenario A (5 chunks + card, CAT_INGESTION_POINT_BATCH_SIZE=2)")
            print(f"  page_read_limits={graph.page_reads}")
            print(f"  extraction_sub_batch_sizes={graph.extraction_groups}")
            print(f"  graph_write_calls={graph.write_calls}")
            print(f"  result={result}")
            print(f"  canonical_graph_dump_equal={dump == expected}")

            # Scenario B: 40 chunks in one page -> extraction sub-batches [32, 8]
            texts = [f"Alice met Bob {i}" for i in range(40)]
            points_b = make_points("b.pdf", texts, card=False)
            graph_b = FakeGraph()
            await seed_source(graph_b, points_b)
            handler_b = make_handler(graph_b)
            graph_b.extract_delay = 0.01
            os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = "100"
            result_b = await handler_b.run_spacy_extraction_phase("b.pdf", DECLARATIVE)
            expected_b = expected_dump(points_b, "b.pdf", DECLARATIVE)
            dump_b = canonical_dump(graph_b, "b.pdf", DECLARATIVE)
            print("MANUAL QA scenario B (40 chunks, CAT_INGESTION_POINT_BATCH_SIZE=100)")
            print(f"  page_read_limits={graph_b.page_reads}")
            print(f"  extraction_sub_batch_sizes={graph_b.extraction_groups}")
            print(f"  max_concurrent_extractions={graph_b.max_active_extractions}")
            print(f"  graph_write_calls={graph_b.write_calls}")
            print(f"  result={result_b}")
            print(f"  canonical_graph_dump_equal={dump_b == expected_b}")
            if dump_b != expected_b:
                for key in dump_b:
                    if dump_b[key] != expected_b[key]:
                        print(f"  DIFF {key}: actual={dump_b[key]!r} expected={expected_b[key]!r}")

            # Scenario C: route-phase task counts
            graph_c = FakeGraph()
            graph_c.collections.add((AGENT, DECLARATIVE))
            handler_c = make_handler(graph_c)
            set_status(INGESTION_ROW)
            await handler_c.add_point_to_tenant(
                DECLARATIVE, "Alice met Bob", [1.0, 2.0],
                {"source": "c.pdf", "chunk_index": 0}, "c1",
            )
            route_tasks = len(handler_c._pending_source_tasks.get(("c.pdf", None), []))
            set_status(None)
            await handler_c.add_point_to_tenant(
                DECLARATIVE, "Carol saw Dave", [1.0, 2.0], {}, "c2",
            )
            await _drain(handler_c)
            print("MANUAL QA scenario C (route-phase task counts)")
            print(f"  ingestion_route_pending_source_tasks={route_tasks}")
            print(f"  similarity_route_similarity_edges={sorted(graph_c.similarity)}")
            print(f"  outside_routes={graph_c.after_outside_routes}")

            result_d, calls_d, names_d = await entity_embedding_probe(batch_size=2)
            print("MANUAL QA scenario D (entity embeddings, CAT_INGESTION_EMBED_BATCH_SIZE=2)")
            print(f"  entity_names={[n.lower() for n in names_d]}")
            print(f"  embed_call_sizes={[len(c) for c in calls_d]}")
            print(f"  embed_calls={calls_d}")
            print(f"  all_calls_at_most_batch_size={all(len(c) <= 2 for c in calls_d)}")
            print(f"  embeddings_assigned={sum(1 for e in result_d['entities'] if e.get('embedding'))}")
        finally:
            if old is None:
                os.environ.pop("CAT_INGESTION_POINT_BATCH_SIZE", None)
            else:
                os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = old

    async def adversarial():
        """Probe malformed input, stale state and misleading success output."""
        old = os.environ.get("CAT_INGESTION_POINT_BATCH_SIZE")
        try:
            print("ADVERSARIAL malformed input: zero-vector")
            graph = FakeGraph()
            graph.collections.add((AGENT, DECLARATIVE))
            handler = make_handler(graph)
            set_status(INGESTION_ROW)
            await handler.add_points_to_tenant(DECLARATIVE, [
                PointStruct(id="zero", payload={"page_content": "Alice met Bob",
                                                "metadata": {"source": "z.pdf", "chunk_index": 0}},
                            vector=[0.0, 0.0]),
                PointStruct(id="ok", payload={"page_content": "Carol saw Dave",
                                              "metadata": {"source": "z.pdf", "chunk_index": 1}},
                            vector=[1.0, 2.0]),
            ])
            await handler.finalize_source_graph(DECLARATIVE, "z.pdf")
            await _drain(handler)
            print(f"  zero_vector_stored_without_embedding={graph.docs['zero']['vector'] is None}")
            print(f"  zero_norm_dropped={getattr(handler, '_zero_norm_dropped', 0)}")
            print(f"  valid_vector_kept={graph.docs['ok']['vector'] == [1.0, 2.0]}")

            print("ADVERSARIAL malformed input: collection missing")
            missing = FakeGraph()
            handler_missing = make_handler(missing)
            set_status(INGESTION_ROW)
            await handler_missing.add_points_to_tenant(DECLARATIVE, [
                PointStruct(id="m1", payload={"page_content": "Alice met Bob",
                                              "metadata": {"source": "m.pdf", "chunk_index": 0}},
                            vector=[1.0, 2.0]),
            ])
            await handler_missing.finalize_source_graph(DECLARATIVE, "m.pdf")
            await _drain(handler_missing)
            print(f"  documents_created={len(missing.docs)}")
            print(f"  derived_edges={len(missing.part_of) + len(missing.next_edges) + len(missing.has_summary)}")

            print("ADVERSARIAL stale state: resume with no tasks")
            points = make_points("r.pdf", ["Alice met Bob", "Carol saw Dave", "Erin met Frank"], card=False)
            graph_r = FakeGraph()
            await seed_source(graph_r, points)
            handler_r = make_handler(graph_r)
            os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = "2"
            result_r = await handler_r.run_spacy_extraction_phase("r.pdf", DECLARATIVE)
            print(f"  status={result_r['status']} extracted={sorted(graph_r.extraction_calls)}")
            print(f"  canonical_dump_equal={canonical_dump(graph_r, 'r.pdf', DECLARATIVE) == expected_dump(points, 'r.pdf', DECLARATIVE)}")

            print("ADVERSARIAL stale state: retry after failure")
            graph_f = FakeGraph()
            await seed_source(graph_f, points)
            handler_f = make_handler(graph_f)
            graph_f.fail_extraction_on = {"r.pdf-kb-1"}
            try:
                await handler_f.run_spacy_extraction_phase("r.pdf", DECLARATIVE)
                print("  first_attempt=unexpected-success")
            except RuntimeError as exc:
                print(f"  first_attempt=error:{exc}")
            graph_f.fail_extraction_on = set()
            result_f = await handler_f.run_spacy_extraction_phase("r.pdf", DECLARATIVE)
            print(f"  retry_status={result_f['status']} purges={len(graph_f.purges)}")
            print(f"  retry_canonical_dump_equal={canonical_dump(graph_f, 'r.pdf', DECLARATIVE) == expected_dump(points, 'r.pdf', DECLARATIVE)}")

            print("ADVERSARIAL stale state: leftover tasks")
            graph_l = FakeGraph()
            seed_docs(graph_l, points)
            handler_l = make_handler(graph_l)
            stale = asyncio.create_task(
                handler_l._extract_document_graph("stale", "Ghost met Phantom", {"source": "r.pdf"}),
                name=f"{graphrag_handler._EXTRACTION_TASK_PREFIX}stale",
            )
            handler_l._pending_entity_tasks.append(stale)
            handler_l._track_source_task({"source": "r.pdf"}, stale)
            result_l = await handler_l.run_spacy_extraction_phase("r.pdf", DECLARATIVE)
            print(f"  status={result_l['status']} leftover_done={stale.done()}")
            print(f"  pending_source_tasks={handler_l._pending_source_tasks}")

            print("ADVERSARIAL malformed input: entity embedding slice failure")
            result_e, calls_e, _names_e = await entity_embedding_probe(batch_size=2, fail_on_call=2)
            print(f"  embed_call_sizes={[len(c) for c in calls_e]}")
            print(f"  embeddings_assigned={sum(1 for e in result_e['entities'] if e.get('embedding'))}")
            print(f"  entities_returned={len(result_e['entities'])}")

            print("ADVERSARIAL stale state: entity embedding retry after failure")
            result_r, calls_r, _names_r = await entity_embedding_probe(batch_size=2)
            print(f"  retry_embed_call_sizes={[len(c) for c in calls_r]}")
            print(f"  retry_embeddings_assigned={sum(1 for e in result_r['entities'] if e.get('embedding'))}")

            print("ADVERSARIAL misleading success output: actual outputs")
            print(f"  empty_extraction_result={await _empty_result()}")
            print("ADVERSARIAL long-running: none (no long-running operation in this todo)")
        finally:
            if old is None:
                os.environ.pop("CAT_INGESTION_POINT_BATCH_SIZE", None)
            else:
                os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = old

    async def _empty_result():
        points = make_points("e.pdf", ["nothing here"], card=False)
        graph = FakeGraph()
        seed_docs(graph, points)
        handler = make_handler(graph)
        return await handler.run_spacy_extraction_phase("e.pdf", DECLARATIVE)

    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true", help="run only the baseline characterization tests")
    parser.add_argument("--manual-qa", action="store_true", help="print the manual QA counters")
    parser.add_argument("--adversarial", action="store_true", help="run the adversarial probes")
    args = parser.parse_args()

    if args.manual_qa:
        asyncio.run(manual_qa())
    elif args.adversarial:
        asyncio.run(adversarial())
    elif args.baseline:
        sys.exit(1 if asyncio.run(run_tests(BASELINE_TESTS)) else 0)
    else:
        sys.exit(1 if asyncio.run(run_tests(BASELINE_TESTS + NEW_BEHAVIOR_TESTS)) else 0)
