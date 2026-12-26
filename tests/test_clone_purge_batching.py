"""Batched GraphRAG clone writes and bounded purge/strip candidate reads (todo 8).

Standalone, import-safe harness (the host imports every ``.py`` under the plugin): the ENTIRE body lives inside
``if __name__ == "__main__":`` so importing this file executes nothing. It stubs the external services the plugin
imports (no real Cat/Neo4j/spaCy is loaded) and drives the REAL ``GraphRAGHandler`` clone/purge/strip methods against
an in-memory graph at the Neo4j session boundary (every query re-implements the Cypher semantics it exercises,
including transaction rollback inside ``execute_write``).

What is verified:

- baseline characterization (passes on the previous all-at-once / full-list implementation):
  - ``clone_source_graph`` for the spaCy and concept phases produces the pinned canonical graph dump
    (entities, metadata merge, concept_gen ownership, mentions/provenance/relations/similar) and counts;
  - a multi-batch purge source (205 documents/entities/similar/related, older than ``DELETE_BATCH_MAX_ITEMS``)
    yields the pinned remaining nodes/edges/counts, keeps entities shared with another source, never prunes
    entities untouched by the source and returns the document count;
  - phase-scoped purge (spaCy vs LLM) keeps each phase's own product and strips only its own RELATED_TO ownership;
  - direct ``_strip_provenance`` on a multi-batch relation set strips/deletes the matching edges;
  - missing donor / stale hash / mismatched documents raise ``ReuseStale`` without writes;
  - ``wipe_tenant_graph`` executes its four batched statements unchanged;
  - a failing purge statement propagates and a retry converges (deletes are idempotent).

- new behavior (fails before the implementation):
  - ``_write_spacy_clone`` / ``_write_concept_clone`` split entities, mentions, provenance, relations and similar
    into independent slices of at most ``GRAPH_WRITE_BATCH_MAX_ITEMS`` items, one ``session.execute_write`` per
    slice, accumulating the processed count; final graph identical to the pinned baseline;
  - ``_strip_provenance`` fetches at most ``DELETE_BATCH_MAX_ITEMS`` edge ids per query
    (``RETURN elementId(r) AS rid LIMIT $batch``) and strips/deletes that batch, repeating until empty;
  - ``purge_source_graph_artifacts`` never materialises a full id list: every query receives at most
    ``DELETE_BATCH_MAX_ITEMS`` ids and every id-selecting query returns at most that many rows (keyset document
    pages ordered by id, fresh bounded candidate/similar loops), final result identical to the baseline;
  - a mid-transaction clone failure propagates leaving partial MERGE writes that a retry overwrites idempotently
    (same final graph, no duplicate entities/edges).

Run as a plain script:

    python tests/test_clone_purge_batching.py [--baseline] [--manual-qa] [--adversarial]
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
    from contextlib import contextmanager

    TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
    REPO_ROOT = os.path.dirname(TESTS_DIR)

    def _load_kg_harness():
        """Reuse the import-safe stub set from the sibling standalone test."""
        path = os.path.join(TESTS_DIR, "test_kg_master_switch.py")
        spec = importlib.util.spec_from_file_location("_kg_stub_harness_clonepurge", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module._install_stubs()
        return module

    _load_kg_harness()

    class ReuseStale(Exception):
        """The core's ``cat.rabbit_hole.phases.ReuseStale`` (the shared stub is a bare type, not an exception)."""

    sys.modules["cat.rabbit_hole.phases"].ReuseStale = ReuseStale

    _pkg = types.ModuleType("catgraphrag_clonepurgetest")
    _pkg.__path__ = [REPO_ROOT]
    sys.modules["catgraphrag_clonepurgetest"] = _pkg
    graphrag_handler = importlib.import_module("catgraphrag_clonepurgetest.graphrag_handler")
    from cat.services.memory.models import VectorMemoryType

    DECLARATIVE = str(VectorMemoryType.DECLARATIVE)
    SOURCE_AGENT = "source_tenant"
    DONOR_AGENT = "donor_tenant"
    CONCEPT_FP = "fp-test"

    def src_hash(name, entity_type="PERSON", tenant=SOURCE_AGENT):
        return graphrag_handler.EntityExtractor.get_entity_hash(name, entity_type, tenant)

    def donor_hash(name, entity_type="PERSON", tenant=DONOR_AGENT):
        return graphrag_handler.EntityExtractor.get_entity_hash(name, entity_type, tenant)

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

    SIMILAR_RE = re.compile(r"MERGE \(a\)-\[r:([^\]]+)\]->\(b\)")

    def rel_rid(key):
        s, t, typ = key
        return f"rel::{s}::{t}::{typ}"

    def _removed(key, params):
        """The provenance keys the strip removes (same predicate as ``GraphRAGHandler._strip_provenance``)."""
        return bool(
            (params.get("key") is not None and key == params["key"])
            or (params.get("prefix") is not None and key.startswith(params["prefix"]))
            or (params.get("kb") and not key.startswith(params["chat_prefix"]))
        )

    def _merge_source_files(left, right):
        if left is None:
            return list(right) if right is not None else None
        if right is None:
            return list(left)
        return [x for x in left if x not in right] + list(right)

    class Neo4jGraph:
        """In-memory graph reproducing the Cypher of clone/purge/strip/wipe.

        Entity embedding properties are stored under a canonical ``embedding`` key (the versioned property name is
        exercised by ``test_graph_reuse.py`` / ``test_graph_purge_live.py``); everything else mirrors Neo4j.
        """

        def __init__(self):
            self.docs = {}       # id -> {"tenant_id", "collection", "content", "metadata": dict}
            self.entities = {}   # id -> {"id", "tenant_id", "name", "type", "types", "metadata": str,
            #                      "embedding", "concept_gen"?, "concept_gen_active"?, "tracked_by_provenance"?}
            self.mentions = {}   # (doc_id, entity_id) -> {"confidence"}
            self.provenance = set()  # (doc_id, entity_id)
            self.relations = {}  # (s, t, type) -> {"weight", "text", "concept_gen", "source_files"}
            self.similar = {}    # rid -> {"tenant_id", "a", "b", "type", "score"}
            self._similar_seq = 0
            self.markers = {}    # tenant_id -> concept_gen_active marker
            self.generation = "v1"
            self.tx_count = 0
            self.tx_details = []
            self.query_log = []
            self.wipe_statements = []
            self.fail_on_tx: int | None = None
            self.fail_on_query = None  # callable(q, params) -> bool

        # ── transactions ─────────────────────────────────────────────────────
        def snapshot(self):
            return (
                copy.deepcopy(self.entities),
                copy.deepcopy(self.mentions),
                set(self.provenance),
                copy.deepcopy(self.relations),
                copy.deepcopy(self.similar),
                self._similar_seq,
            )

        def restore(self, snap):
            (
                self.entities, self.mentions, self.provenance,
                self.relations, self.similar, self._similar_seq,
            ) = snap

        def record(self, kind, query, params):
            q = " ".join(str(query).split())
            entry = {"kind": kind, "query": q, "params": params, "result_len": 0}
            self.query_log.append(entry)
            return entry

        # ── helpers ──────────────────────────────────────────────────────────
        def _scoped_doc_ids(self, params):
            tenant = params["tenant_id"]
            collection = params.get("collection_name")
            meta_frag = params.get("meta")
            chat_frag = params.get("chat_meta")
            ids = []
            for did, doc in self.docs.items():
                if doc["tenant_id"] != tenant:
                    continue
                if collection is not None and doc["collection"] != collection:
                    continue
                dumped = json.dumps(doc["metadata"])
                if meta_frag is not None and meta_frag not in dumped:
                    continue
                if chat_frag is not None and chat_frag not in dumped:
                    continue
                ids.append(did)
            return sorted(ids)

        def _read_source_documents(self, params):
            tenant = params["tenant_id"]
            collection = params.get("collection_name")
            source_frag = params.get("source_frag")
            chat_frag = params.get("chat_frag")
            rows = []
            for did, doc in self.docs.items():
                if doc["tenant_id"] != tenant:
                    continue
                if collection is not None and doc["collection"] != collection:
                    continue
                dumped = json.dumps(doc["metadata"])
                if source_frag is not None and source_frag not in dumped:
                    continue
                if chat_frag is not None and chat_frag not in dumped:
                    continue
                rows.append({"id": did, "content": doc["content"], "metadata": dumped})
            return sorted(rows, key=lambda r: r["id"])

        def _owned_predicate(self, q):
            if "e.concept_gen IS NOT NULL" in q:
                return lambda ent: ent.get("concept_gen") is not None
            if "e.concept_gen IS NULL" in q:
                return lambda ent: ent.get("concept_gen") is None
            return lambda ent: True

        def _candidate_entities(self, tenant, doc_ids, owned):
            linked = set()
            for (d, e) in self.mentions:
                if d in doc_ids:
                    linked.add(e)
            for (d, e) in self.provenance:
                if d in doc_ids:
                    linked.add(e)
            out = set()
            for eid in linked:
                ent = self.entities.get(eid)
                if ent is None or ent["tenant_id"] != tenant:
                    continue
                if owned(ent):
                    out.add(eid)
            return out

        def _delete_source_edges(self, tenant, doc_ids, entity_filter, owned):
            for key in list(self.mentions):
                d, e = key
                if d not in doc_ids:
                    continue
                if entity_filter is not None and e not in entity_filter:
                    continue
                ent = self.entities.get(e)
                if ent is None or ent["tenant_id"] != tenant or not owned(ent):
                    continue
                del self.mentions[key]
            for pair in list(self.provenance):
                d, e = pair
                if d not in doc_ids:
                    continue
                if entity_filter is not None and e not in entity_filter:
                    continue
                ent = self.entities.get(e)
                if ent is None or ent["tenant_id"] != tenant or not owned(ent):
                    continue
                self.provenance.discard(pair)

        def _prune_entity(self, tenant, eid, tracked_only=False):
            ent = self.entities.get(eid)
            if ent is None or ent["tenant_id"] != tenant:
                return
            if tracked_only and not ent.get("tracked_by_provenance"):
                return
            if any(e == eid for (_d, e) in self.mentions):
                return
            if any(e == eid for (_d, e) in self.provenance):
                return
            del self.entities[eid]
            for key in [k for k in self.relations if eid in (k[0], k[1])]:
                del self.relations[key]

        def _stale_donor_hit(self, params):
            tenant = params["tenant_id"]
            donor_gen = params.get("donor_gen")
            donor_key = params.get("donor_key")
            doc_ids = set(params.get("doc_ids") or [])
            for d, e in self.provenance:
                if d not in doc_ids:
                    continue
                ent = self.entities.get(e)
                if ent is None or ent["tenant_id"] != tenant:
                    continue
                if ent.get("concept_gen") is None or ent.get("concept_gen") == donor_gen:
                    continue
                if ent.get("concept_gen_active", True) is not False:
                    return True
            for rel in self.relations.values():
                if donor_key not in (rel.get("source_files") or []):
                    continue
                cg = rel.get("concept_gen")
                if cg is None or cg == donor_gen:
                    continue
                if rel.get("concept_gen_active", True) is not False:
                    return True
            return False

        # ── query dispatcher ─────────────────────────────────────────────────
        def dispatch(self, query, params):
            q = " ".join(str(query).split())
            tenant = params.get("tenant_id")

            # tenant wipe statements (must be matched before the per-edge DELETE branches)
            if "IN TRANSACTIONS OF 5000 ROWS" in q:
                self.wipe_statements.append(q)
                if "RELATED_TO" in q:
                    for key in [k for k in self.relations
                                if self.entities.get(k[0], {}).get("tenant_id") == tenant]:
                        del self.relations[key]
                elif "MENTIONS|PROVENANCE" in q:
                    for key in [k for k in self.mentions
                                if self.docs.get(k[0], {}).get("tenant_id") == tenant]:
                        del self.mentions[key]
                    self.provenance = {
                        p for p in self.provenance
                        if self.docs.get(p[0], {}).get("tenant_id") != tenant
                    }
                elif "STARTS WITH 'SIMILAR_TO_'" in q:
                    self.similar = {
                        rid: edge for rid, edge in self.similar.items()
                        if edge["tenant_id"] != tenant
                    }
                elif "NOT (e)--()" in q:
                    for eid, ent in list(self.entities.items()):
                        if ent["tenant_id"] != tenant:
                            continue
                        has_edge = (
                            any(e == eid for (_d, e) in self.mentions)
                            or any(e == eid for (_d, e) in self.provenance)
                            or any(eid in (k[0], k[1]) for k in self.relations)
                        )
                        if not has_edge:
                            del self.entities[eid]
                return _Result()

            # generation / active marker / stale-donor probes
            if "RETURN e.generation AS gen" in q:
                return _Result([{"gen": self.generation}])
            if "RETURN c.concept_gen_active AS gen LIMIT 1" in q:
                marker = self.markers.get(tenant)
                return _Result([] if marker is None else [{"gen": marker}])
            if "RETURN 1 AS hit LIMIT 1" in q:
                return _Result([{"hit": 1}] if self._stale_donor_hit(params) else [])

            # clone: read source documents
            if "RETURN d.id AS id, d.content AS content, d.metadata AS metadata" in q:
                return _Result(self._read_source_documents(params))

            # clone: read entities
            if "RETURN DISTINCT e.id AS id, e.name AS name" in q:
                doc_ids = set(params.get("doc_ids") or [])
                rows = []
                if "e.concept_gen = $donor_gen" in q:
                    linked = {e for (d, e) in self.provenance if d in doc_ids}
                    for eid, ent in self.entities.items():
                        if eid not in linked or ent["tenant_id"] != tenant:
                            continue
                        if ent.get("concept_gen") != params.get("donor_gen"):
                            continue
                        rows.append(ent)
                else:
                    linked = ({e for (d, e) in self.provenance if d in doc_ids}
                              | {e for (d, e) in self.mentions if d in doc_ids})
                    for eid, ent in self.entities.items():
                        if eid not in linked or ent["tenant_id"] != tenant:
                            continue
                        if ent.get("concept_gen") is not None:
                            continue
                        rows.append(ent)
                return _Result([
                    {
                        "id": ent["id"], "name": ent.get("name"), "type": ent.get("type"),
                        "types": ent.get("types"), "metadata": ent.get("metadata"),
                        "embedding": ent.get("embedding"),
                    }
                    for ent in rows
                ])

            # clone: read mentions
            if "RETURN d.id AS doc_id, e.id AS entity_id, r.confidence AS confidence" in q:
                doc_ids = set(params.get("doc_ids") or [])
                rows = []
                for (d, e), props in self.mentions.items():
                    if d not in doc_ids:
                        continue
                    ent = self.entities.get(e)
                    if ent is None or ent["tenant_id"] != tenant or ent.get("concept_gen") is not None:
                        continue
                    rows.append({"doc_id": d, "entity_id": e, "confidence": props.get("confidence")})
                return _Result(rows)

            # clone: read provenance
            if "RETURN d.id AS doc_id, e.id AS entity_id" in q:
                doc_ids = set(params.get("doc_ids") or [])
                rows = []
                for (d, e) in self.provenance:
                    if d not in doc_ids:
                        continue
                    ent = self.entities.get(e)
                    if ent is None or ent["tenant_id"] != tenant:
                        continue
                    if "donor_gen" in params:
                        if ent.get("concept_gen") != params.get("donor_gen"):
                            continue
                    else:
                        if ent.get("concept_gen") is not None:
                            continue
                    rows.append({"doc_id": d, "entity_id": e})
                return _Result(rows)

            # clone: read relations
            if "RETURN s.id AS source_id, s.name AS source_name" in q:
                donor_key = params.get("donor_key")
                concept = "donor_gen" in params
                rows = []
                for (s, t, typ), rel in self.relations.items():
                    es, et = self.entities.get(s), self.entities.get(t)
                    if es is None or et is None:
                        continue
                    if es["tenant_id"] != tenant or et["tenant_id"] != tenant:
                        continue
                    if donor_key not in (rel.get("source_files") or []):
                        continue
                    if concept:
                        if rel.get("concept_gen") != params.get("donor_gen"):
                            continue
                    else:
                        if rel.get("concept_gen") is not None:
                            continue
                    row = {
                        "source_id": s, "source_name": es.get("name"), "source_type": es.get("type"),
                        "target_id": t, "target_name": et.get("name"), "target_type": et.get("type"),
                        "rel_type": typ, "weight": rel.get("weight"),
                    }
                    if "r.text AS text" in q:
                        row["text"] = rel.get("text")
                    rows.append(row)
                return _Result(rows)

            # clone: read similar edges
            if "RETURN a.id AS doc_id, b.id AS other_id, r.score AS score" in q:
                doc_ids = set(params.get("doc_ids") or [])
                match = re.search(r"-\[r:([^\]]+)\]->", q)
                rel_name = match.group(1) if match else None
                rows = []
                for edge in self.similar.values():
                    if edge["tenant_id"] != tenant:
                        continue
                    if rel_name is not None and edge["type"] != rel_name:
                        continue
                    if edge["a"] in doc_ids or edge["b"] in doc_ids:
                        rows.append({"doc_id": edge["a"], "other_id": edge["b"], "score": edge["score"]})
                return _Result(rows)

            # clone: merge existing entity metadata (read)
            if "RETURN id AS id, e.metadata AS metadata" in q:
                rows = []
                for eid in params.get("ids", []):
                    ent = self.entities.get(eid)
                    if ent is None or ent["tenant_id"] != tenant:
                        continue
                    rows.append({"id": eid, "metadata": ent.get("metadata")})
                return _Result(rows)

            # clone: entity MERGE
            if "UNWIND $entities AS ent" in q:
                if "REMOVE e.concept_gen, e.concept_gen_active" in q:
                    for ent in params.get("entities", []):
                        eid = ent["id"]
                        node = self.entities.get(eid)
                        if node is None:
                            node = {
                                "id": eid, "tenant_id": tenant,
                                "name": ent.get("name"), "type": ent.get("type"),
                                "types": ent.get("types"), "metadata": ent.get("metadata"),
                                "embedding": ent.get("embedding"),
                            }
                            self.entities[eid] = node
                        else:
                            node["metadata"] = ent.get("metadata")
                            if node.get("embedding") is None and ent.get("embedding") is not None:
                                node["embedding"] = ent.get("embedding")
                        node.pop("concept_gen", None)
                        node.pop("concept_gen_active", None)
                else:
                    for ent in params.get("entities", []):
                        eid = ent["id"]
                        node = self.entities.get(eid)
                        if node is None:
                            self.entities[eid] = {
                                "id": eid, "tenant_id": tenant,
                                "name": ent.get("name"), "type": ent.get("type"),
                                "types": ent.get("types"), "metadata": ent.get("metadata"),
                                "concept_gen": ent.get("concept_gen"),
                                "concept_gen_active": ent.get("concept_gen_active"),
                                "embedding": ent.get("embedding"),
                            }
                        else:
                            had_gen = node.get("concept_gen") is not None
                            node["metadata"] = ent.get("metadata")
                            if had_gen:
                                node["concept_gen"] = ent.get("concept_gen")
                                node["concept_gen_active"] = ent.get("concept_gen_active")
                            if node.get("embedding") is None and ent.get("embedding") is not None:
                                node["embedding"] = ent.get("embedding")
                return _Result()

            # clone: mentions write
            if "UNWIND $mentions AS m" in q:
                for m in params.get("mentions", []):
                    d, eid = m["doc_id"], m["entity_id"]
                    doc, ent = self.docs.get(d), self.entities.get(eid)
                    if doc is None or ent is None:
                        continue
                    if doc["tenant_id"] != tenant or ent["tenant_id"] != tenant:
                        continue
                    self.mentions[(d, eid)] = {"confidence": m.get("confidence")}
                return _Result()

            # clone: provenance write
            if "UNWIND $provenance AS p" in q:
                for p in params.get("provenance", []):
                    d, eid = p["doc_id"], p["entity_id"]
                    doc, ent = self.docs.get(d), self.entities.get(eid)
                    if doc is None or ent is None:
                        continue
                    if doc["tenant_id"] != tenant or ent["tenant_id"] != tenant:
                        continue
                    self.provenance.add((d, eid))
                    ent["tracked_by_provenance"] = True
                return _Result()

            # clone: relations write
            if "UNWIND $relations AS rel" in q:
                concept = "SET r.concept_gen = rel.concept_gen" in q
                for rel in params.get("relations", []):
                    s, t = rel["source_id"], rel["target_id"]
                    es, et = self.entities.get(s), self.entities.get(t)
                    if es is None or et is None:
                        continue
                    if es["tenant_id"] != tenant or et["tenant_id"] != tenant:
                        continue
                    key = (s, t, rel["rel_type"])
                    existing = self.relations.get(key)
                    if existing is None:
                        existing = {
                            "weight": rel.get("weight"),
                            "text": rel.get("text") if concept else None,
                            "concept_gen": rel.get("concept_gen") if concept else None,
                            "source_files": (
                                list(rel["source_files"]) if rel.get("source_files") is not None else None
                            ),
                        }
                        self.relations[key] = existing
                    else:
                        if concept:
                            existing["concept_gen"] = rel.get("concept_gen")
                            if existing.get("weight") is None:
                                existing["weight"] = rel.get("weight")
                            existing["text"] = rel.get("text")
                        existing["source_files"] = _merge_source_files(
                            existing.get("source_files"), rel.get("source_files")
                        )
                return _Result()

            # clone: similar write
            if "UNWIND $similar AS sim" in q:
                match = SIMILAR_RE.search(q)
                rel_name = match.group(1) if match else None
                for sim in params.get("similar", []):
                    a, b = sim["doc_id"], sim["other_id"]
                    doc_a, doc_b = self.docs.get(a), self.docs.get(b)
                    if doc_a is None or doc_b is None:
                        continue
                    if doc_a["tenant_id"] != tenant or doc_b["tenant_id"] != tenant:
                        continue
                    existing_rid = next(
                        (
                            rid for rid, edge in self.similar.items()
                            if edge["tenant_id"] == tenant and edge["a"] == a
                            and edge["b"] == b and edge["type"] == rel_name
                        ),
                        None,
                    )
                    if existing_rid is None:
                        self._similar_seq += 1
                        rid = f"sim-{self._similar_seq}"
                        self.similar[rid] = {
                            "tenant_id": tenant, "a": a, "b": b, "type": rel_name,
                            "score": sim.get("score"),
                        }
                    else:
                        self.similar[existing_rid]["score"] = sim.get("score")
                return _Result()

            # purge: document keyset page (new) or full document resolve (old)
            if "RETURN d.id AS id" in q and "d.metadata CONTAINS $meta" in q:
                ids = self._scoped_doc_ids(params)
                if "ORDER BY d.id" in q or "LIMIT $batch" in q:
                    last = params.get("last_id")
                    if last is not None:
                        ids = [i for i in ids if i > last]
                    ids.sort()
                    batch = params.get("batch")
                    if batch is not None:
                        ids = ids[:int(batch)]
                return _Result([{"id": did} for did in ids])

            # purge: resolve candidate entity ids (old full or new bounded loop)
            if "RETURN DISTINCT e.id AS id" in q and "type(r) IN ['PROVENANCE', 'MENTIONS']" in q:
                doc_ids = set(params.get("doc_ids") or [])
                if "d.metadata CONTAINS $meta" in q:
                    doc_ids = set(self._scoped_doc_ids(params))
                owned = self._owned_predicate(q)
                ids = sorted(self._candidate_entities(tenant, doc_ids, owned))
                if "LIMIT $batch" in q:
                    ids = ids[:int(params["batch"])]
                elif "LIMIT $limit" in q:
                    ids = ids[:int(params["limit"])]
                return _Result([{"id": eid} for eid in ids])

            # purge: delete source PROVENANCE/MENTIONS edges (doc batch and/or entity page)
            if "type(r) IN ['PROVENANCE', 'MENTIONS']" in q and "DELETE r" in q:
                doc_ids = set(params.get("doc_ids") or [])
                if "d.metadata CONTAINS $meta" in q:
                    doc_ids = set(self._scoped_doc_ids(params))
                entity_filter = set(params["ids"]) if "e.id IN $ids" in q else None
                owned = self._owned_predicate(q)
                self._delete_source_edges(tenant, doc_ids, entity_filter, owned)
                return _Result()

            # purge: prune orphan candidate entities
            if "DETACH DELETE e" in q:
                tracked_only = "tracked_by_provenance" in q
                for eid in params.get("ids", []):
                    self._prune_entity(tenant, eid, tracked_only=tracked_only)
                return _Result()

            # purge: select similar edge ids (old full or new bounded loop)
            if "RETURN DISTINCT elementId(r) AS rid" in q and "SIMILAR_TO" in q:
                doc_ids = set(params.get("doc_ids") or [])
                if "d.metadata CONTAINS $meta" in q:
                    doc_ids = set(self._scoped_doc_ids(params))
                rids = sorted(
                    rid for rid, edge in self.similar.items()
                    if edge["tenant_id"] == tenant and edge["type"].startswith("SIMILAR_TO")
                    and (edge["a"] in doc_ids or edge["b"] in doc_ids)
                )
                if "LIMIT $batch" in q:
                    rids = rids[:int(params["batch"])]
                return _Result([{"rid": rid} for rid in rids])

            # purge/delete: delete similar edges
            if "SIMILAR_TO" in q and "DELETE r" in q:
                for rid in params.get("rids", []):
                    edge = self.similar.get(rid)
                    if edge is not None and edge["type"].startswith("SIMILAR_TO"):
                        del self.similar[rid]
                return _Result()

            # strip: select RELATED_TO provenance candidates (old full or new bounded loop)
            if "r:RELATED_TO" in q and "RETURN elementId(r) AS rid" in q:
                owned_cg = params.get("concept_gen")
                rids = []
                for key, rel in self.relations.items():
                    s, t, _typ = key
                    es, et = self.entities.get(s), self.entities.get(t)
                    if es is None or et is None:
                        continue
                    if es["tenant_id"] != tenant or et["tenant_id"] != tenant:
                        continue
                    files = rel.get("source_files")
                    if files is None:
                        continue
                    if not any(_removed(k, params) for k in files):
                        continue
                    if owned_cg is not None and (rel.get("concept_gen") is not None) != owned_cg:
                        continue
                    rids.append(rel_rid(key))
                rids.sort()
                if "LIMIT $batch" in q:
                    rids = rids[:int(params["batch"])]
                return _Result([{"rid": rid} for rid in rids])

            # strip: strip/delete the resolved batch
            if "SET r.source_files" in q and "rids" in params:
                owned_cg = params.get("concept_gen")
                for rid in params.get("rids", []):
                    key = next((k for k in self.relations if rel_rid(k) == rid), None)
                    if key is None:
                        continue
                    rel = self.relations[key]
                    if owned_cg is not None and (rel.get("concept_gen") is not None) != owned_cg:
                        continue
                    files = [k for k in (rel.get("source_files") or []) if not _removed(k, params)]
                    if files:
                        rel["source_files"] = files
                    else:
                        del self.relations[key]
                return _Result()

            raise AssertionError(f"Unhandled query:\n{q}\nparams={params}")

    class _Tx:
        def __init__(self, session, index):
            self.session = session
            self.index = index
            self.items = 0
            self.queries = []
            self.list_sizes = []
            self.categories = []

        async def run(self, query, params=None, **params_kw):
            params = dict(params or {})
            params.update(params_kw)
            graph = self.session.graph
            record = graph.record("tx", query, params)
            if graph.fail_on_query is not None:
                hit = graph.fail_on_query(record["query"], params)
                if hit:
                    raise RuntimeError(f"neo4j query failed: {record['query'][:60]}")
            result = graph.dispatch(query, params)
            record["result_len"] = len(result._records)
            self.queries.append(record)
            q = record["query"]
            for k, v in params.items():
                if isinstance(v, (list, tuple)):
                    self.list_sizes.append((k, len(v)))
                    self.items = max(self.items, len(v))
            for cat in ("entities", "mentions", "provenance", "relations", "similar"):
                if f"${cat} AS" in q:
                    self.categories.append(cat)
            if "UNWIND $ids AS id" in q and "RETURN id AS id" in q:
                self.categories.append("metadata-ids")
            return result

    class _Session:
        def __init__(self, graph):
            self.graph = graph

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def run(self, query, **params):
            graph = self.graph
            record = graph.record("run", query, params)
            if graph.fail_on_query is not None:
                hit = graph.fail_on_query(record["query"], params)
                if hit:
                    raise RuntimeError(f"neo4j query failed: {record['query'][:60]}")
            result = graph.dispatch(query, params)
            record["result_len"] = len(result._records)
            return result

        async def execute_write(self, fn):
            graph = self.graph
            graph.tx_count += 1
            tx_index = graph.tx_count
            snapshot = graph.snapshot()
            tx = _Tx(self, tx_index)
            try:
                if graph.fail_on_tx == tx_index:
                    raise RuntimeError(f"neo4j batch {tx_index} failed")
                result = await fn(tx)
            except Exception:
                graph.restore(snapshot)
                graph.tx_details.append({
                    "index": tx_index, "failed": True, "items": tx.items,
                    "categories": tx.categories, "lists": tx.list_sizes,
                    "queries": tx.queries, "result": None,
                })
                raise
            graph.tx_details.append({
                "index": tx_index, "failed": False, "items": tx.items,
                "categories": tx.categories, "lists": tx.list_sizes,
                "queries": tx.queries, "result": result,
            })
            return result

    # ── handler factory and patching helpers ─────────────────────────────────

    @contextmanager
    def patched_constant(name, value):
        existed = hasattr(graphrag_handler, name)
        old = getattr(graphrag_handler, name, None)
        setattr(graphrag_handler, name, value)
        try:
            yield
        finally:
            if existed:
                setattr(graphrag_handler, name, old)
            else:
                delattr(graphrag_handler, name)

    def make_handler(tenant, graph, fingerprint=CONCEPT_FP):
        handler = graphrag_handler.GraphRAGHandler(
            neo4j_uri="bolt://fake",
            neo4j_user="u",
            neo4j_password="p",
            enable_entity_extraction=True,
            enable_concept_relations=True,
            spacy_models={"en": "en_core_web_sm"},
        )
        handler.agent_id = tenant
        handler._generation = "v1"
        handler._names = handler._versioned_names("v1", tenant)

        async def ensure_connected(*args, **kwargs):
            return None

        async def concept_fingerprint():
            return fingerprint

        handler._ensure_connected = ensure_connected
        handler._concept_fingerprint = concept_fingerprint
        handler._get_session = lambda: _Session(graph)
        return handler

    def add_doc(graph, doc_id, tenant, collection, content, metadata):
        graph.docs[doc_id] = {
            "tenant_id": tenant,
            "collection": collection,
            "content": content,
            "metadata": dict(metadata),
        }

    def add_entity(graph, entity_id, tenant, name, entity_type="PERSON", types=None,
                   metadata=None, embedding=None, concept_gen=None, concept_gen_active=None,
                   tracked=False):
        ent = {
            "id": entity_id,
            "tenant_id": tenant,
            "name": name,
            "type": entity_type,
            "types": types if types is not None else [entity_type],
            "metadata": metadata,
            "embedding": embedding,
        }
        if concept_gen is not None:
            ent["concept_gen"] = concept_gen
        if concept_gen_active is not None:
            ent["concept_gen_active"] = concept_gen_active
        if tracked:
            ent["tracked_by_provenance"] = True
        graph.entities[entity_id] = ent

    def add_mention(graph, doc_id, entity_id, confidence=0.9):
        graph.mentions[(doc_id, entity_id)] = {"confidence": confidence}

    def add_relation(graph, s, t, rel_type, weight=1.0, text=None, concept_gen=None,
                     source_files=None):
        graph.relations[(s, t, rel_type)] = {
            "weight": weight,
            "text": text,
            "concept_gen": concept_gen,
            "source_files": list(source_files) if source_files is not None else None,
        }

    def add_similar(graph, rid, tenant, a, b, rel_type, score=0.9):
        graph.similar[rid] = {
            "tenant_id": tenant, "a": a, "b": b, "type": rel_type, "score": score,
        }

    # ── canonical dumps ──────────────────────────────────────────────────────

    def clone_dump(graph, tenant):
        entities = []
        for eid, ent in graph.entities.items():
            if ent["tenant_id"] != tenant:
                continue
            metadata = ent.get("metadata")
            if isinstance(metadata, str):
                metadata = json.loads(metadata)
            entities.append({
                "id": eid,
                "name": ent.get("name"),
                "type": ent.get("type"),
                "types": ent.get("types"),
                "metadata": metadata,
                "embedding": ent.get("embedding"),
                "concept_gen": ent.get("concept_gen"),
                "concept_gen_active": ent.get("concept_gen_active"),
                "tracked_by_provenance": bool(ent.get("tracked_by_provenance")),
            })
        entities.sort(key=lambda x: x["name"] or "")
        mentions = sorted(
            (d, e, graph.mentions[(d, e)].get("confidence"))
            for (d, e) in graph.mentions
            if graph.docs.get(d, {}).get("tenant_id") == tenant
        )
        provenance = sorted(
            pair for pair in graph.provenance
            if graph.docs.get(pair[0], {}).get("tenant_id") == tenant
        )
        relations = []
        for (s, t, typ), rel in graph.relations.items():
            if graph.entities.get(s, {}).get("tenant_id") != tenant:
                continue
            relations.append({
                "source_id": s,
                "target_id": t,
                "rel_type": typ,
                "weight": rel.get("weight"),
                "text": rel.get("text"),
                "concept_gen": rel.get("concept_gen"),
                "source_files": (
                    sorted(rel["source_files"]) if rel.get("source_files") is not None else None
                ),
            })
        relations.sort(key=lambda x: (x["source_id"], x["target_id"], x["rel_type"]))
        similar = sorted(
            (
                {"a": edge["a"], "b": edge["b"], "score": edge["score"], "type": edge["type"]}
                for edge in graph.similar.values()
                if edge["tenant_id"] == tenant
            ),
            key=lambda x: (x["a"], x["b"], x["type"]),
        )
        return {
            "entities": entities,
            "mentions": mentions,
            "provenance": provenance,
            "relations": relations,
            "similar": similar,
        }

    def graph_state(graph, tenant=None):
        return {
            "docs": sorted(
                (d, doc["metadata"]) for d, doc in graph.docs.items()
                if tenant is None or doc["tenant_id"] == tenant
            ),
            "entities": sorted(
                eid for eid, ent in graph.entities.items()
                if tenant is None or ent["tenant_id"] == tenant
            ),
            "mentions": sorted(
                (d, e) for (d, e) in graph.mentions
                if tenant is None or graph.docs.get(d, {}).get("tenant_id") == tenant
            ),
            "provenance": sorted(
                (d, e) for (d, e) in graph.provenance
                if tenant is None or graph.docs.get(d, {}).get("tenant_id") == tenant
            ),
            "relations": sorted(
                (s, t, typ, sorted(rel.get("source_files") or []))
                for (s, t, typ), rel in graph.relations.items()
                if tenant is None or graph.entities.get(s, {}).get("tenant_id") == tenant
            ),
            "similar": sorted(
                (edge["a"], edge["b"], edge["type"]) for edge in graph.similar.values()
                if tenant is None or edge["tenant_id"] == tenant
            ),
        }

    def max_list_param(graph):
        worst = (0, None)
        for entry in graph.query_log:
            for key, value in entry["params"].items():
                if isinstance(value, (list, tuple)) and len(value) > worst[0]:
                    worst = (len(value), (entry["query"][:80], key))
        return worst

    def max_list_in_tx(graph):
        """The largest list parameter carried by any clone write transaction query."""
        worst = (0, None)
        for tx in graph.tx_details:
            for entry in tx["queries"]:
                for key, value in entry["params"].items():
                    if isinstance(value, (list, tuple)) and len(value) > worst[0]:
                        worst = (len(value), (entry["query"][:80], key))
        return worst

    # ── clone fixtures ───────────────────────────────────────────────────────

    CLONE_NAMES = ["alice", "bob", "carol", "dave", "eve"]
    CLONE_TEXTS = [
        "Alice met Bob", "Bob saw Carol", "Carol called Dave", "Dave emailed Eve", "Eve thanked Alice",
    ]
    CONCEPT_NAMES = ["concept1", "concept2", "concept3", "concept4", "concept5"]

    def seed_clone_docs(graph):
        for i in range(5):
            add_doc(
                graph, f"d{i + 1}", DONOR_AGENT, DECLARATIVE, CLONE_TEXTS[i],
                {"source": "donor.pdf", "chunk_index": i, "hash": "good"},
            )
            add_doc(
                graph, f"n{i + 1}", SOURCE_AGENT, DECLARATIVE, CLONE_TEXTS[i],
                {"source": "new.pdf", "chunk_index": i, "hash": "good"},
            )

    def seed_spacy_clone(graph, donor_relation):
        seed_clone_docs(graph)
        for i, name in enumerate(CLONE_NAMES):
            donor_id = donor_hash(name)
            meta = {"source_documents": [f"d{i + 1}"], "confidence": round(0.9 - 0.1 * i, 1)}
            if i == 0:
                meta = {"source_documents": ["d1", "d-other"], "confidence": 0.9}
            add_entity(
                graph, donor_id, DONOR_AGENT, name, "PERSON", ["PERSON"],
                json.dumps(meta), [float(i + 1), 0.5],
            )
            add_mention(graph, f"d{i + 1}", donor_id, round(0.9 - 0.1 * i, 1))
            graph.provenance.add((f"d{i + 1}", donor_id))
        for i, name in enumerate(CLONE_NAMES):
            j = (i + 1) % 5
            add_relation(
                graph, donor_hash(name), donor_hash(CLONE_NAMES[j]), "NEXT_TO",
                weight=round(1.0 - 0.1 * i, 1), source_files=["donor.pdf"],
            )
        similar_pairs = [("d1", "d2", 0.9), ("d2", "d3", 0.85), ("d3", "d4", 0.8),
                         ("d4", "d5", 0.75), ("d1", "d5", 0.7)]
        for idx, (a, b, score) in enumerate(similar_pairs):
            add_similar(graph, f"donor-sim-{idx}", DONOR_AGENT, a, b, donor_relation, score)
        # pre-existing source entity: metadata merged and stale concept_gen removed
        add_entity(
            graph, src_hash("alice"), SOURCE_AGENT, "alice", "PERSON", ["PERSON"],
            json.dumps({"source_documents": ["existing-doc"], "confidence": 0.5}),
            None, concept_gen="stale-gen", concept_gen_active=False,
        )

    def expected_spacy_clone_dump(source_relation):
        entities = []
        for i, name in enumerate(CLONE_NAMES):
            meta = {"source_documents": [f"n{i + 1}"], "confidence": round(0.9 - 0.1 * i, 1)}
            if i == 0:
                meta = {"source_documents": ["existing-doc", "n1"], "confidence": 0.9}
            entities.append({
                "id": src_hash(name), "name": name, "type": "PERSON", "types": ["PERSON"],
                "metadata": meta, "embedding": [float(i + 1), 0.5],
                "concept_gen": None, "concept_gen_active": None,
                "tracked_by_provenance": True,
            })
        entities.sort(key=lambda x: x["name"])
        mentions = sorted(
            (f"n{i + 1}", src_hash(name), round(0.9 - 0.1 * i, 1))
            for i, name in enumerate(CLONE_NAMES)
        )
        provenance = sorted(
            (f"n{i + 1}", src_hash(name)) for i, name in enumerate(CLONE_NAMES)
        )
        relations = []
        for i, name in enumerate(CLONE_NAMES):
            j = (i + 1) % 5
            relations.append({
                "source_id": src_hash(name), "target_id": src_hash(CLONE_NAMES[j]),
                "rel_type": "NEXT_TO", "weight": round(1.0 - 0.1 * i, 1),
                "text": None, "concept_gen": None, "source_files": ["new.pdf"],
            })
        relations.sort(key=lambda x: (x["source_id"], x["target_id"], x["rel_type"]))
        similar_pairs = [("n1", "n2", 0.9), ("n2", "n3", 0.85), ("n3", "n4", 0.8),
                         ("n4", "n5", 0.75), ("n1", "n5", 0.7)]
        similar = sorted(
            ({"a": a, "b": b, "score": score, "type": source_relation}
             for a, b, score in similar_pairs),
            key=lambda x: (x["a"], x["b"], x["type"]),
        )
        return {
            "entities": entities, "mentions": mentions, "provenance": provenance,
            "relations": relations, "similar": similar,
        }

    def seed_concept_clone(graph, donor_relation):
        seed_clone_docs(graph)
        # target NER entities of the donor (untagged), referenced by the concept relations
        for i, name in enumerate(CLONE_NAMES):
            add_entity(
                graph, donor_hash(name), DONOR_AGENT, name, "PERSON", ["PERSON"],
                json.dumps({"source_documents": [f"d{i + 1}"], "confidence": 0.9}),
                [float(i + 1), 0.25],
            )
            # the same NER entities exist in the source tenant (untagged, pre-existing)
            add_entity(
                graph, src_hash(name), SOURCE_AGENT, name, "PERSON", ["PERSON"],
                json.dumps({"source_documents": [f"other-doc-{i + 1}"], "confidence": 0.1}),
                None,
            )
        # donor concept entities / provenance / relations
        for i, name in enumerate(CONCEPT_NAMES):
            donor_id = donor_hash(name, "CONCEPT")
            add_entity(
                graph, donor_id, DONOR_AGENT, name, "CONCEPT", ["CONCEPT"],
                json.dumps({"source_documents": [f"d{i + 1}"], "confidence": 0.0}),
                None, concept_gen=CONCEPT_FP, concept_gen_active=False,
            )
            graph.provenance.add((f"d{i + 1}", donor_id))
            add_relation(
                graph, donor_id, donor_hash(CLONE_NAMES[i]), "DESCRIBES",
                weight=1.0, text=f"describes {CLONE_NAMES[i]}", concept_gen=CONCEPT_FP,
                source_files=["donor.pdf"],
            )
        similar_pairs = [("d1", "d2", 0.9), ("d2", "d3", 0.85), ("d3", "d4", 0.8),
                         ("d4", "d5", 0.75), ("d1", "d5", 0.7)]
        for idx, (a, b, score) in enumerate(similar_pairs):
            add_similar(graph, f"donor-sim-{idx}", DONOR_AGENT, a, b, donor_relation, score)
        # pre-existing source entities: concept1 concept-owned (retagged), concept5 NER-owned (untagged)
        add_entity(
            graph, src_hash("concept1", "CONCEPT"), SOURCE_AGENT, "concept1", "CONCEPT", ["CONCEPT"],
            json.dumps({"source_documents": ["existing-concept-doc"], "confidence": 0.0}),
            None, concept_gen="old-gen", concept_gen_active=False,
        )
        add_entity(
            graph, src_hash("concept5", "CONCEPT"), SOURCE_AGENT, "concept5", "CONCEPT", ["CONCEPT"],
            json.dumps({"source_documents": ["existing-ner-doc"], "confidence": 0.0}),
            None,
        )

    def expected_concept_clone_dump(source_relation):
        entities = []
        for i, name in enumerate(CLONE_NAMES):
            entities.append({
                "id": src_hash(name), "name": name, "type": "PERSON", "types": ["PERSON"],
                "metadata": {"source_documents": [f"other-doc-{i + 1}"], "confidence": 0.1},
                "embedding": None, "concept_gen": None, "concept_gen_active": None,
                "tracked_by_provenance": False,
            })
        for i, name in enumerate(CONCEPT_NAMES):
            meta = {"source_documents": [f"n{i + 1}"], "confidence": 0.0}
            if i == 0:
                meta = {"source_documents": ["existing-concept-doc", "n1"], "confidence": 0.0}
            if i == 4:
                meta = {"source_documents": ["existing-ner-doc", "n5"], "confidence": 0.0}
            entities.append({
                "id": src_hash(name, "CONCEPT"), "name": name, "type": "CONCEPT",
                "types": ["CONCEPT"], "metadata": meta, "embedding": None,
                "concept_gen": None if i == 4 else CONCEPT_FP,
                "concept_gen_active": None, "tracked_by_provenance": True,
            })
        entities.sort(key=lambda x: x["name"])
        provenance = sorted(
            (f"n{i + 1}", src_hash(name, "CONCEPT")) for i, name in enumerate(CONCEPT_NAMES)
        )
        relations = sorted(
            (
                {
                    "source_id": src_hash(name, "CONCEPT"),
                    "target_id": src_hash(CLONE_NAMES[i]),
                    "rel_type": "DESCRIBES", "weight": 1.0,
                    "text": f"describes {CLONE_NAMES[i]}", "concept_gen": CONCEPT_FP,
                    "source_files": ["new.pdf"],
                }
                for i, name in enumerate(CONCEPT_NAMES)
            ),
            key=lambda x: (x["source_id"], x["target_id"], x["rel_type"]),
        )
        similar_pairs = [("n1", "n2", 0.9), ("n2", "n3", 0.85), ("n3", "n4", 0.8),
                         ("n4", "n5", 0.75), ("n1", "n5", 0.7)]
        similar = sorted(
            ({"a": a, "b": b, "score": score, "type": source_relation}
             for a, b, score in similar_pairs),
            key=lambda x: (x["a"], x["b"], x["type"]),
        )
        return {
            "entities": entities, "mentions": [], "provenance": provenance,
            "relations": relations, "similar": similar,
        }

    def donor_snapshot(graph):
        return {
            "dump": clone_dump(graph, DONOR_AGENT),
            "state": graph_state(graph, DONOR_AGENT),
        }

    # ── purge fixtures ───────────────────────────────────────────────────────

    BIG_DOCS = 205

    def seed_purge_multibatch(graph, tenant, source="big.pdf", phase_tag=None):
        """A source larger than DELETE_BATCH_MAX_ITEMS with shared/untouched entities, similar and RELATED_TO."""
        rel_name = graphrag_relation_name(tenant, phase_tag)
        scoped_docs = []
        for i in range(BIG_DOCS):
            doc_id = f"big-d-{i:03d}"
            scoped_docs.append(doc_id)
            add_doc(graph, doc_id, tenant, DECLARATIVE, f"chunk {i}",
                    {"source": source, "chunk_index": i})
            big_e = f"{tenant}:big-e-{i:03d}"
            add_entity(graph, big_e, tenant, f"big-e-{i:03d}", "PERSON", ["PERSON"], "{}", None)
            add_mention(graph, doc_id, big_e, 0.9)
            graph.provenance.add((doc_id, big_e))
            add_similar(graph, f"sim-big-{i:03d}", tenant, doc_id, "other-d-1", rel_name, 0.5)
        # shared entity (pointed at by the source and by another source) and untouched entities
        shared = f"{tenant}:shared-e"
        other_e = f"{tenant}:other-e"
        orphan = f"{tenant}:untouched-orphan"
        add_entity(graph, shared, tenant, "shared-e", "PERSON", ["PERSON"], "{}", None)
        add_entity(graph, other_e, tenant, "other-e", "PERSON", ["PERSON"], "{}", None)
        add_entity(graph, orphan, tenant, "untouched-orphan", "PERSON", ["PERSON"], "{}", None)
        add_doc(graph, "other-d-1", tenant, DECLARATIVE, "other 1", {"source": "other.pdf", "chunk_index": 0})
        add_doc(graph, "other-d-2", tenant, DECLARATIVE, "other 2", {"source": "other.pdf", "chunk_index": 1})
        add_doc(graph, "other-d-3", tenant, DECLARATIVE, "other 3", {"source": "other.pdf", "chunk_index": 2})
        add_mention(graph, "big-d-000", shared, 0.9)
        graph.provenance.add(("big-d-000", shared))
        add_mention(graph, "other-d-1", shared, 0.9)
        graph.provenance.add(("other-d-1", shared))
        add_mention(graph, "other-d-2", other_e, 0.9)
        graph.provenance.add(("other-d-2", other_e))
        add_similar(graph, "sim-other", tenant, "other-d-1", "other-d-2", rel_name, 0.8)
        # RELATED_TO: endpoint entities untouched by the source (never candidates)
        for i in range(BIG_DOCS):
            for prefix in ("rel-a", "rel-b", "rel-c", "rel-d"):
                eid = f"{tenant}:{prefix}-{i:03d}"
                add_entity(graph, eid, tenant, f"{prefix}-{i:03d}", "PERSON", ["PERSON"], "{}", None)
            add_relation(
                graph, f"{tenant}:rel-a-{i:03d}", f"{tenant}:rel-b-{i:03d}", "R",
                source_files=[source],
            )
            add_relation(
                graph, f"{tenant}:rel-c-{i:03d}", f"{tenant}:rel-d-{i:03d}", "R",
                source_files=[source, "other.pdf"],
            )
        add_entity(graph, f"{tenant}:keep-src", tenant, "keep-src", "PERSON", ["PERSON"], "{}", None)
        add_entity(graph, f"{tenant}:keep-dst", tenant, "keep-dst", "PERSON", ["PERSON"], "{}", None)
        add_relation(
            graph, f"{tenant}:keep-src", f"{tenant}:keep-dst", "R", source_files=["other.pdf"],
        )
        return scoped_docs

    def graphrag_relation_name(tenant, phase_tag=None):
        # SIMILAR_TO_<token>_<gen>: purge matches `type(r) STARTS WITH 'SIMILAR_TO'`
        return f"SIMILAR_TO_{tenant[:8]}_v1"

    def expected_purge_multibatch_state(tenant, source="big.pdf"):
        docs = []
        for i in range(BIG_DOCS):
            docs.append((f"big-d-{i:03d}", {"source": source, "chunk_index": i}))
        docs.append(("other-d-1", {"source": "other.pdf", "chunk_index": 0}))
        docs.append(("other-d-2", {"source": "other.pdf", "chunk_index": 1}))
        docs.append(("other-d-3", {"source": "other.pdf", "chunk_index": 2}))
        entities = [f"{tenant}:shared-e", f"{tenant}:other-e", f"{tenant}:untouched-orphan",
                    f"{tenant}:keep-src", f"{tenant}:keep-dst"]
        for i in range(BIG_DOCS):
            for prefix in ("rel-a", "rel-b", "rel-c", "rel-d"):
                entities.append(f"{tenant}:{prefix}-{i:03d}")
        relations = []
        for i in range(BIG_DOCS):
            relations.append((
                f"{tenant}:rel-c-{i:03d}", f"{tenant}:rel-d-{i:03d}", "R", ["other.pdf"],
            ))
        relations.append((f"{tenant}:keep-src", f"{tenant}:keep-dst", "R", ["other.pdf"]))
        return {
            "docs": sorted(docs),
            "entities": sorted(entities),
            "mentions": sorted([("other-d-1", f"{tenant}:shared-e"), ("other-d-2", f"{tenant}:other-e")]),
            "provenance": sorted([("other-d-1", f"{tenant}:shared-e"), ("other-d-2", f"{tenant}:other-e")]),
            "relations": sorted(relations),
            "similar": sorted([
                ("other-d-1", "other-d-2", graphrag_relation_name(tenant)),
            ]),
        }

    def seed_phase_scoped_purge(graph, tenant):
        rel_name = graphrag_relation_name(tenant)
        for i in (1, 2, 3):
            add_doc(graph, f"s{i}", tenant, DECLARATIVE, f"scoped {i}",
                    {"source": "scoped.pdf", "chunk_index": i - 1})
        add_doc(graph, "o1", tenant, DECLARATIVE, "other 1", {"source": "other.pdf", "chunk_index": 0})
        add_doc(graph, "o2", tenant, DECLARATIVE, "other 2", {"source": "other.pdf", "chunk_index": 1})
        spacy_e = f"{tenant}:spacy-e"
        spacy_other = f"{tenant}:spacy-other"
        concept_e = f"{tenant}:concept-e"
        concept_other = f"{tenant}:concept-other"
        shared_concept = f"{tenant}:shared-concept"
        other_entity = f"{tenant}:other-entity"
        untouched = f"{tenant}:untouched-orphan"
        rel_u1 = f"{tenant}:rel-u1"
        rel_u2 = f"{tenant}:rel-u2"
        add_entity(graph, spacy_e, tenant, "spacy-e", "PERSON", ["PERSON"], "{}", None)
        add_entity(graph, spacy_other, tenant, "spacy-other", "PERSON", ["PERSON"], "{}", None)
        add_entity(graph, concept_e, tenant, "concept-e", "CONCEPT", ["CONCEPT"], "{}", None,
                   concept_gen=CONCEPT_FP)
        add_entity(graph, concept_other, tenant, "concept-other", "CONCEPT", ["CONCEPT"], "{}", None,
                   concept_gen=CONCEPT_FP)
        add_entity(graph, shared_concept, tenant, "shared-concept", "CONCEPT", ["CONCEPT"], "{}", None,
                   concept_gen=CONCEPT_FP)
        add_entity(graph, other_entity, tenant, "other-entity", "CONCEPT", ["CONCEPT"], "{}", None,
                   concept_gen=CONCEPT_FP)
        add_entity(graph, untouched, tenant, "untouched-orphan", "PERSON", ["PERSON"], "{}", None)
        add_entity(graph, rel_u1, tenant, "rel-u1", "PERSON", ["PERSON"], "{}", None)
        add_entity(graph, rel_u2, tenant, "rel-u2", "PERSON", ["PERSON"], "{}", None)
        for d in ("s1", "s2"):
            add_mention(graph, d, spacy_e, 0.9)
            graph.provenance.add((d, spacy_e))
            graph.provenance.add((d, concept_e))
        add_mention(graph, "s3", spacy_other, 0.9)
        graph.provenance.add(("s3", spacy_other))
        graph.provenance.add(("s3", concept_other))
        graph.provenance.add(("s1", shared_concept))
        graph.provenance.add(("o1", shared_concept))
        graph.provenance.add(("o1", other_entity))
        add_relation(graph, spacy_e, spacy_other, "SPACY_LINK", source_files=["scoped.pdf"])
        add_relation(graph, rel_u1, rel_u2, "SPACY_REL", source_files=["scoped.pdf"])
        add_relation(graph, rel_u1, rel_u2, "SPACY_REL_KEPT", source_files=["scoped.pdf", "other.pdf"])
        add_relation(graph, rel_u1, rel_u2, "CONCEPT_REL", concept_gen=CONCEPT_FP,
                     source_files=["scoped.pdf"])
        add_relation(graph, rel_u1, rel_u2, "CONCEPT_REL_KEPT", concept_gen=CONCEPT_FP,
                     source_files=["scoped.pdf", "other.pdf"])
        add_similar(graph, "sim-scoped", tenant, "s1", "s2", rel_name, 0.9)
        add_similar(graph, "sim-other", tenant, "o1", "o2", rel_name, 0.9)

    # ── baseline characterization tests (pass on unchanged code) ─────────────

    async def test_baseline_spacy_clone_canonical_graph_dump():
        graph = Neo4jGraph()
        donor = make_handler(DONOR_AGENT, graph)
        source = make_handler(SOURCE_AGENT, graph)
        donor_names = donor._versioned_names("v1", DONOR_AGENT)
        source_names = source._versioned_names("v1", SOURCE_AGENT)
        seed_spacy_clone(graph, donor_names["relation"])
        before = donor_snapshot(graph)

        result = await source.clone_source_graph(
            "donor.pdf", DECLARATIVE, None, "new.pdf", DECLARATIVE, None,
            "graph_spacy_extraction", "good", donor_handler=donor,
        )
        assert result == {"processed": 10}, result
        dump = clone_dump(graph, SOURCE_AGENT)
        assert dump == expected_spacy_clone_dump(source_names["relation"]), dump
        assert "d-other" not in json.dumps(dump), "a donor document id leaked into the source graph"
        assert all(not he["id"].startswith(DONOR_AGENT) for he in dump["entities"])
        assert donor_snapshot(graph) == before, "the donor graph was modified"
        print("PASS baseline spaCy clone canonical graph dump and processed count")

    async def test_baseline_concept_clone_canonical_graph_dump():
        graph = Neo4jGraph()
        donor = make_handler(DONOR_AGENT, graph)
        source = make_handler(SOURCE_AGENT, graph)
        donor_names = donor._versioned_names("v1", DONOR_AGENT)
        source_names = source._versioned_names("v1", SOURCE_AGENT)
        seed_concept_clone(graph, donor_names["relation"])
        before = donor_snapshot(graph)

        result = await source.clone_source_graph(
            "donor.pdf", DECLARATIVE, None, "new.pdf", DECLARATIVE, None,
            "graph_llm_extraction", "good", donor_handler=donor,
        )
        assert result == {"processed": 5}, result
        dump = clone_dump(graph, SOURCE_AGENT)
        assert dump == expected_concept_clone_dump(source_names["relation"]), dump
        assert donor_snapshot(graph) == before, "the donor graph was modified"
        print("PASS baseline concept clone canonical graph dump and processed count")

    async def test_baseline_purge_multi_batch_source_final_state():
        graph = Neo4jGraph()
        tenant = SOURCE_AGENT
        handler = make_handler(tenant, graph)
        seed_purge_multibatch(graph, tenant)
        before = graph_state(graph, tenant)

        doc_count = await handler.purge_source_graph_artifacts("big.pdf", DECLARATIVE)
        assert doc_count == BIG_DOCS, doc_count
        after = graph_state(graph, tenant)
        assert after == expected_purge_multibatch_state(tenant), "purge final state drifted"
        assert after["docs"] == before["docs"], "the purge deleted Documents"
        assert f"{tenant}:shared-e" in after["entities"], "a shared entity was pruned"
        assert f"{tenant}:untouched-orphan" in after["entities"], "an untouched entity was pruned"
        assert len(after["similar"]) == 1 and after["similar"][0][0:2] == ("other-d-1", "other-d-2")
        # idempotent second purge: zero docs left to purge, state unchanged
        assert await handler.purge_source_graph_artifacts("big.pdf", DECLARATIVE) == BIG_DOCS
        assert graph_state(graph, tenant) == after
        print("PASS baseline multi-batch purge final state (shared survives, untouched kept, doc count)")

    async def test_baseline_phase_scoped_purge_unchanged():
        graph = Neo4jGraph()
        tenant = SOURCE_AGENT
        handler = make_handler(tenant, graph)
        seed_phase_scoped_purge(graph, tenant)
        rel_name = graphrag_relation_name(tenant)

        await handler.purge_source_graph_artifacts("scoped.pdf", DECLARATIVE, phase="graph_llm_extraction")
        state = graph_state(graph, tenant)
        expected_entities_after_llm = sorted([
            f"{tenant}:spacy-e", f"{tenant}:spacy-other", f"{tenant}:shared-concept",
            f"{tenant}:other-entity", f"{tenant}:untouched-orphan",
            f"{tenant}:rel-u1", f"{tenant}:rel-u2",
        ])
        assert state["entities"] == expected_entities_after_llm, state["entities"]
        assert state["mentions"] == sorted([
            ("s1", f"{tenant}:spacy-e"), ("s2", f"{tenant}:spacy-e"), ("s3", f"{tenant}:spacy-other"),
        ]), state["mentions"]
        assert state["provenance"] == sorted([
            ("s1", f"{tenant}:spacy-e"), ("s2", f"{tenant}:spacy-e"), ("s3", f"{tenant}:spacy-other"),
            ("o1", f"{tenant}:shared-concept"), ("o1", f"{tenant}:other-entity"),
        ]), state["provenance"]
        assert (f"{tenant}:rel-u1", f"{tenant}:rel-u2", "CONCEPT_REL",
                ["scoped.pdf"]) not in state["relations"]
        assert (f"{tenant}:rel-u1", f"{tenant}:rel-u2", "CONCEPT_REL_KEPT",
                ["other.pdf"]) in state["relations"]
        assert (f"{tenant}:rel-u1", f"{tenant}:rel-u2", "SPACY_REL",
                ["scoped.pdf"]) in state["relations"]
        assert (f"{tenant}:spacy-e", f"{tenant}:spacy-other", "SPACY_LINK",
                ["scoped.pdf"]) in state["relations"]
        assert state["similar"] == sorted([
            ("s1", "s2", rel_name), ("o1", "o2", rel_name),
        ]), state["similar"]

        await handler.purge_source_graph_artifacts("scoped.pdf", DECLARATIVE, phase="graph_spacy_extraction")
        state = graph_state(graph, tenant)
        assert state["entities"] == sorted([
            f"{tenant}:shared-concept", f"{tenant}:other-entity",
            f"{tenant}:untouched-orphan", f"{tenant}:rel-u1", f"{tenant}:rel-u2",
        ]), state["entities"]
        assert state["mentions"] == [], state["mentions"]
        assert state["provenance"] == sorted([
            ("o1", f"{tenant}:shared-concept"), ("o1", f"{tenant}:other-entity"),
        ]), state["provenance"]
        remaining_relations = [
            (s, t, typ, tuple(files)) for (s, t, typ, files) in state["relations"]
        ]
        assert remaining_relations == sorted([
            (f"{tenant}:rel-u1", f"{tenant}:rel-u2", "SPACY_REL_KEPT", ("other.pdf",)),
            (f"{tenant}:rel-u1", f"{tenant}:rel-u2", "CONCEPT_REL_KEPT", ("other.pdf",)),
        ]), remaining_relations
        assert state["similar"] == [("o1", "o2", rel_name)], state["similar"]
        print("PASS baseline phase-scoped purge keeps each phase's own product")

    async def test_baseline_strip_provenance_multi_batch_final_state():
        graph = Neo4jGraph()
        tenant = SOURCE_AGENT
        handler = make_handler(tenant, graph)
        for i in range(205):
            a, b = f"{tenant}:sa-{i:03d}", f"{tenant}:sb-{i:03d}"
            add_entity(graph, a, tenant, f"sa-{i:03d}", "PERSON", ["PERSON"], "{}", None)
            add_entity(graph, b, tenant, f"sb-{i:03d}", "PERSON", ["PERSON"], "{}", None)
            add_relation(graph, a, b, "R_SPACY", source_files=["big.pdf"])
        for i in range(10):
            a, b = f"{tenant}:ka-{i}", f"{tenant}:kb-{i}"
            add_entity(graph, a, tenant, f"ka-{i}", "PERSON", ["PERSON"], "{}", None)
            add_entity(graph, b, tenant, f"kb-{i}", "PERSON", ["PERSON"], "{}", None)
            add_relation(graph, a, b, "R_KEEP", source_files=["big.pdf", "other.pdf"])
        for i in range(5):
            a, b = f"{tenant}:oa-{i}", f"{tenant}:ob-{i}"
            add_entity(graph, a, tenant, f"oa-{i}", "PERSON", ["PERSON"], "{}", None)
            add_entity(graph, b, tenant, f"ob-{i}", "PERSON", ["PERSON"], "{}", None)
            add_relation(graph, a, b, "R_OTHER", source_files=["other.pdf"])
        # concept-tagged relations with the same key: the spaCy-strip (concept_gen=False) leaves them alone
        add_entity(graph, f"{tenant}:ca", tenant, "ca", "CONCEPT", ["CONCEPT"], "{}", None,
                   concept_gen=CONCEPT_FP)
        add_entity(graph, f"{tenant}:cb", tenant, "cb", "CONCEPT", ["CONCEPT"], "{}", None,
                   concept_gen=CONCEPT_FP)
        add_relation(graph, f"{tenant}:ca", f"{tenant}:cb", "R_CONCEPT", concept_gen=CONCEPT_FP,
                     source_files=["big.pdf"])

        session = _Session(graph)
        await handler._strip_provenance(session, key="big.pdf", concept_gen=False)

        state = graph_state(graph, tenant)
        assert len(state["relations"]) == 10 + 5 + 1, len(state["relations"])
        assert all(rel[2] != "R_SPACY" for rel in state["relations"])
        kept = [rel for rel in state["relations"] if rel[2] == "R_KEEP"]
        assert len(kept) == 10 and all(rel[3] == ["other.pdf"] for rel in kept), kept
        assert any(rel[2] == "R_CONCEPT" and rel[3] == ["big.pdf"] for rel in state["relations"])
        print("PASS baseline provenance stripping on a multi-batch relation set")

    async def test_baseline_clone_stale_and_missing_donor_raise_reuse_stale():
        async def drive(graph, phase="graph_spacy_extraction"):
            donor = make_handler(DONOR_AGENT, graph)
            source = make_handler(SOURCE_AGENT, graph)
            graph.query_log.clear()
            graph.tx_count = 0
            graph.tx_details.clear()
            try:
                await source.clone_source_graph(
                    "donor.pdf", DECLARATIVE, None, "new.pdf", DECLARATIVE, None,
                    phase, "good", donor_handler=donor,
                )
            except ReuseStale:
                return graph.query_log, graph.tx_details
            raise AssertionError("expected ReuseStale")

        # missing donor: no donor documents
        graph = Neo4jGraph()
        seed_clone_docs(graph)
        for doc_id in [d for d in graph.docs if d.startswith("d")]:
            del graph.docs[doc_id]
        log, tx = await drive(graph, "graph_spacy_extraction")
        assert not any("MERGE" in e["query"] or "CREATE" in e["query"] for e in log), log
        assert tx == [], tx

        # stale hash: all donor docs hold a different hash
        graph = Neo4jGraph()
        names = make_handler(DONOR_AGENT, graph)._versioned_names("v1", DONOR_AGENT)
        seed_spacy_clone(graph, names["relation"])
        for doc_id in [d for d in graph.docs if d.startswith("d")]:
            graph.docs[doc_id]["metadata"]["hash"] = "stale"
        log, tx = await drive(graph, "graph_spacy_extraction")
        assert not any("MERGE" in e["query"] or "CREATE" in e["query"] for e in log), log
        assert tx == [], tx

        # unmatched documents: same hash, different content so doc_map fails
        graph = Neo4jGraph()
        names = make_handler(DONOR_AGENT, graph)._versioned_names("v1", DONOR_AGENT)
        seed_spacy_clone(graph, names["relation"])
        for i in range(5):
            graph.docs[f"n{i + 1}"]["content"] = f"unrelated content {i}"
        log, tx = await drive(graph, "graph_spacy_extraction")
        assert not any("MERGE" in e["query"] or "CREATE" in e["query"] for e in log), log
        assert tx == [], tx

        # concept phase: missing donor concept generation also raises ReuseStale before any write
        graph = Neo4jGraph()
        names = make_handler(DONOR_AGENT, graph)._versioned_names("v1", DONOR_AGENT)
        seed_concept_clone(graph, names["relation"])
        for doc_id in [d for d in graph.docs if d.startswith("d")]:
            del graph.docs[doc_id]
        log, tx = await drive(graph, "graph_llm_extraction")
        assert not any("MERGE" in e["query"] or "CREATE" in e["query"] for e in log), log
        assert tx == [], tx
        print("PASS baseline ReuseStale on missing donor, stale hash and mismatched documents (no writes)")

    async def test_baseline_wipe_tenant_graph_statements_unchanged():
        graph = Neo4jGraph()
        tenant = SOURCE_AGENT
        handler = make_handler(tenant, graph)
        seed_phase_scoped_purge(graph, tenant)
        before_docs = sorted(graph.docs)
        before_other_tenant = graph_state(graph, "another_tenant")
        before_rel_name = graphrag_relation_name(tenant)

        await handler.wipe_tenant_graph()

        assert len(graph.wipe_statements) == 4, graph.wipe_statements
        for statement in graph.wipe_statements:
            assert "IN TRANSACTIONS OF 5000 ROWS" in statement, statement
        assert any("RELATED_TO" in s for s in graph.wipe_statements)
        assert any("MENTIONS|PROVENANCE" in s for s in graph.wipe_statements)
        assert any("STARTS WITH 'SIMILAR_TO_'" in s for s in graph.wipe_statements)
        assert any("NOT (e)--()" in s for s in graph.wipe_statements)
        state = graph_state(graph, tenant)
        assert state["mentions"] == [] and state["provenance"] == [], state
        assert state["relations"] == [] and state["similar"] == [], state
        assert state["entities"] == [], state["entities"]
        assert state["docs"] == sorted(
            (d, doc["metadata"]) for d, doc in graph.docs.items() if doc["tenant_id"] == tenant
        ), "the wipe deleted Documents"
        assert sorted(graph.docs) == before_docs
        assert graph_state(graph, "another_tenant") == before_other_tenant
        assert before_rel_name  # fixture sanity
        # idempotent on an empty graph
        await handler.wipe_tenant_graph()
        assert len(graph.wipe_statements) == 8
        print("PASS baseline wipe_tenant_graph statements unchanged and tenant-safe")

    async def test_baseline_purge_failure_propagates():
        graph = Neo4jGraph()
        tenant = SOURCE_AGENT
        handler = make_handler(tenant, graph)
        seed_purge_multibatch(graph, tenant)

        def fail_prune(q, params):
            return "DETACH DELETE e" in q

        graph.fail_on_query = fail_prune
        try:
            await handler.purge_source_graph_artifacts("big.pdf", DECLARATIVE)
        except RuntimeError as exc:
            assert "neo4j query failed" in str(exc), exc
        else:
            raise AssertionError("a failing purge batch did not propagate")
        print("PASS baseline purge failure propagates")

    # ── new-behavior tests (fail before the implementation) ──────────────────

    async def test_spacy_clone_writes_split_in_bounded_transactions():
        graph = Neo4jGraph()
        donor = make_handler(DONOR_AGENT, graph)
        source = make_handler(SOURCE_AGENT, graph)
        donor_names = donor._versioned_names("v1", DONOR_AGENT)
        source_names = source._versioned_names("v1", SOURCE_AGENT)
        seed_spacy_clone(graph, donor_names["relation"])

        with patched_constant("GRAPH_WRITE_BATCH_MAX_ITEMS", 2):
            result = await source.clone_source_graph(
                "donor.pdf", DECLARATIVE, None, "new.pdf", DECLARATIVE, None,
                "graph_spacy_extraction", "good", donor_handler=donor,
            )

        assert result == {"processed": 10}, result
        assert clone_dump(graph, SOURCE_AGENT) == expected_spacy_clone_dump(
            source_names["relation"]
        ), "batched spaCy clone changed the final graph"
        tx_counts = [tx["items"] for tx in graph.tx_details]
        assert len(tx_counts) > 1, f"expected multiple clone transactions, got {tx_counts}"
        assert max(tx_counts) <= 2, f"a clone transaction exceeded the batch size: {tx_counts}"
        categories = [tuple(tx["categories"]) for tx in graph.tx_details]
        # independent slices: 3 per list (5 items / batch 2) for entities, mentions, provenance, relations, similar
        assert len(tx_counts) == 15, f"expected 15 slices (5 lists x 3), got {len(tx_counts)}: {categories}"
        assert sum(1 for c in categories if c == ("metadata-ids", "entities")) == 3, categories
        assert sum(1 for c in categories if c == ("mentions",)) == 3, categories
        assert sum(1 for c in categories if c == ("provenance",)) == 3, categories
        assert sum(1 for c in categories if c == ("relations",)) == 3, categories
        assert sum(1 for c in categories if c == ("similar",)) == 3, categories
        max_len, where = max_list_in_tx(graph)
        assert max_len <= 2, f"a clone write transaction carried {max_len} items ({where})"
        print("PASS spaCy clone writes split in bounded transactions with the same final graph")

    async def test_concept_clone_writes_split_in_bounded_transactions():
        graph = Neo4jGraph()
        donor = make_handler(DONOR_AGENT, graph)
        source = make_handler(SOURCE_AGENT, graph)
        donor_names = donor._versioned_names("v1", DONOR_AGENT)
        source_names = source._versioned_names("v1", SOURCE_AGENT)
        seed_concept_clone(graph, donor_names["relation"])

        with patched_constant("GRAPH_WRITE_BATCH_MAX_ITEMS", 2):
            result = await source.clone_source_graph(
                "donor.pdf", DECLARATIVE, None, "new.pdf", DECLARATIVE, None,
                "graph_llm_extraction", "good", donor_handler=donor,
            )

        assert result == {"processed": 5}, result
        assert clone_dump(graph, SOURCE_AGENT) == expected_concept_clone_dump(
            source_names["relation"]
        ), "batched concept clone changed the final graph"
        tx_counts = [tx["items"] for tx in graph.tx_details]
        assert len(tx_counts) == 12, (
            f"expected 12 slices (entities/provenance/relations/similar x 3), got {tx_counts}"
        )
        assert max(tx_counts) <= 2, f"a clone transaction exceeded the batch size: {tx_counts}"
        categories = [tuple(tx["categories"]) for tx in graph.tx_details]
        assert sum(1 for c in categories if c == ("metadata-ids", "entities")) == 3, categories
        assert sum(1 for c in categories if c == ("provenance",)) == 3, categories
        assert sum(1 for c in categories if c == ("relations",)) == 3, categories
        assert sum(1 for c in categories if c == ("similar",)) == 3, categories
        max_len, where = max_list_in_tx(graph)
        assert max_len <= 2, f"a clone write transaction carried {max_len} items ({where})"
        print("PASS concept clone writes split in bounded transactions with the same final graph")

    async def test_strip_provenance_bounded_candidate_loops():
        graph = Neo4jGraph()
        tenant = SOURCE_AGENT
        handler = make_handler(tenant, graph)
        for i in range(7):
            a, b = f"{tenant}:ba-{i}", f"{tenant}:bb-{i}"
            add_entity(graph, a, tenant, f"ba-{i}", "PERSON", ["PERSON"], "{}", None)
            add_entity(graph, b, tenant, f"bb-{i}", "PERSON", ["PERSON"], "{}", None)
            add_relation(graph, a, b, "R_MATCH", source_files=["big.pdf"])
        add_entity(graph, f"{tenant}:oa", tenant, "oa", "PERSON", ["PERSON"], "{}", None)
        add_entity(graph, f"{tenant}:ob", tenant, "ob", "PERSON", ["PERSON"], "{}", None)
        add_relation(graph, f"{tenant}:oa", f"{tenant}:ob", "R_KEEP", source_files=["big.pdf", "other.pdf"])
        add_entity(graph, f"{tenant}:ca", tenant, "ca", "CONCEPT", ["CONCEPT"], "{}", None,
                   concept_gen=CONCEPT_FP)
        add_entity(graph, f"{tenant}:cb", tenant, "cb", "CONCEPT", ["CONCEPT"], "{}", None,
                   concept_gen=CONCEPT_FP)
        add_relation(graph, f"{tenant}:ca", f"{tenant}:cb", "R_CONCEPT", concept_gen=CONCEPT_FP,
                     source_files=["big.pdf"])
        add_relation(graph, f"{tenant}:oa", f"{tenant}:ob", "R_OTHER", source_files=["other.pdf"])

        session = _Session(graph)
        with patched_constant("DELETE_BATCH_MAX_ITEMS", 2):
            await handler._strip_provenance(session, key="big.pdf", concept_gen=False)

        selects = [e for e in graph.query_log if "RETURN elementId(r) AS rid" in e["query"]]
        assert selects, "no provenance candidate query ran"
        assert all("LIMIT $batch" in e["query"] for e in selects), selects[0]["query"]
        assert all(e["params"].get("batch") == 2 for e in selects), [e["params"] for e in selects]
        assert all(e["result_len"] <= 2 for e in selects), [e["result_len"] for e in selects]
        # 7 R_MATCH edges + R_KEEP (strip keeps its other key) = 8 candidate edges in batches of 2 -> 4 + 1 empty
        assert [e["result_len"] for e in selects] == [2, 2, 2, 2, 0], [e["result_len"] for e in selects]
        strip_updates = [e for e in graph.query_log if "SET r.source_files" in e["query"]]
        assert len(strip_updates) == 4, len(strip_updates)
        assert all(len(e["params"].get("rids", [])) <= 2 for e in strip_updates)
        assert all(len(e["params"].get("rids", [])) > 0 for e in strip_updates)
        max_len, where = max_list_param(graph)
        assert max_len <= 2, f"a strip query carried {max_len} ids ({where})"

        state = graph_state(graph, tenant)
        remaining = {rel[2]: rel[3] for rel in state["relations"]}
        assert "R_MATCH" not in remaining, remaining
        assert remaining["R_KEEP"] == ["other.pdf"], remaining
        assert remaining["R_CONCEPT"] == ["big.pdf"], remaining
        assert remaining["R_OTHER"] == ["other.pdf"], remaining
        print("PASS _strip_provenance loops in bounded candidate batches until empty")

    async def test_purge_multi_batch_bounded_candidate_loops_same_result():
        graph = Neo4jGraph()
        tenant = SOURCE_AGENT
        handler = make_handler(tenant, graph)
        seed_purge_multibatch(graph, tenant)
        expected = expected_purge_multibatch_state(tenant)

        with patched_constant("DELETE_BATCH_MAX_ITEMS", 2):
            doc_count = await handler.purge_source_graph_artifacts("big.pdf", DECLARATIVE)

        assert doc_count == BIG_DOCS, doc_count
        assert graph_state(graph, tenant) == expected, "bounded purge changed the final graph"
        max_len, where = max_list_param(graph)
        assert max_len <= 2, f"a purge query carried {max_len} ids ({where})"

        doc_pages = [
            e for e in graph.query_log
            if "RETURN d.id AS id" in e["query"] and "d.metadata CONTAINS $meta" in e["query"]
        ]
        assert len(doc_pages) > 1, "expected keyset pages for the source documents"
        assert all("ORDER BY d.id" in e["query"] and "LIMIT $batch" in e["query"] for e in doc_pages)
        assert all(e["result_len"] <= 2 for e in doc_pages), [e["result_len"] for e in doc_pages]
        non_empty_pages = [e for e in doc_pages if e["result_len"]]
        assert sum(e["result_len"] for e in non_empty_pages) == BIG_DOCS

        candidate_selects = [
            e for e in graph.query_log
            if "RETURN DISTINCT e.id AS id" in e["query"]
            and "type(r) IN ['PROVENANCE', 'MENTIONS']" in e["query"]
        ]
        assert candidate_selects, "no candidate entity query ran"
        assert all("LIMIT $batch" in e["query"] and e["params"].get("batch") == 2
                   for e in candidate_selects)
        assert all(e["result_len"] <= 2 for e in candidate_selects), [e["result_len"] for e in candidate_selects]
        # old implementation returned the whole candidate list in one query (205 rows)
        assert sum(e["result_len"] for e in candidate_selects) == BIG_DOCS + 1, (
            "candidate entity id total drifted (205 source entities + shared entity)"
        )
        similar_selects = [
            e for e in graph.query_log
            if "RETURN DISTINCT elementId(r) AS rid" in e["query"] and "SIMILAR_TO" in e["query"]
        ]
        assert similar_selects, "no similar edge query ran"
        assert all("LIMIT $batch" in e["query"] and e["params"].get("batch") == 2
                   for e in similar_selects)
        assert all(e["result_len"] <= 2 for e in similar_selects), [e["result_len"] for e in similar_selects]
        assert sum(e["result_len"] for e in similar_selects) == BIG_DOCS, (
            "similar edge id total drifted"
        )
        assert not any("doc_ids" in e["params"] and len(e["params"]["doc_ids"]) > 2
                       for e in graph.query_log), "a purge query received a full document id list"
        after = graph_state(graph, tenant)
        assert f"{tenant}:shared-e" in after["entities"], "a shared entity was pruned"
        assert f"{tenant}:untouched-orphan" in after["entities"], "an untouched entity was pruned"
        print("PASS purge uses bounded keyset/candidate loops and yields the baseline result")

    async def test_clone_mid_transaction_failure_propagates_and_retry_converges():
        for phase, seed_fn, expected_fn, expected_processed in (
            ("graph_spacy_extraction", seed_spacy_clone, expected_spacy_clone_dump, 10),
            ("graph_llm_extraction", seed_concept_clone, expected_concept_clone_dump, 5),
        ):
            clean_graph = Neo4jGraph()
            donor = make_handler(DONOR_AGENT, clean_graph)
            source = make_handler(SOURCE_AGENT, clean_graph)
            donor_names = donor._versioned_names("v1", DONOR_AGENT)
            source_names = source._versioned_names("v1", SOURCE_AGENT)
            seed_fn(clean_graph, donor_names["relation"])
            with patched_constant("GRAPH_WRITE_BATCH_MAX_ITEMS", 2):
                clean_result = await source.clone_source_graph(
                    "donor.pdf", DECLARATIVE, None, "new.pdf", DECLARATIVE, None,
                    phase, "good", donor_handler=donor,
                )

            graph = Neo4jGraph()
            donor = make_handler(DONOR_AGENT, graph)
            source = make_handler(SOURCE_AGENT, graph)
            donor_names = donor._versioned_names("v1", DONOR_AGENT)
            source_names = source._versioned_names("v1", SOURCE_AGENT)
            seed_fn(graph, donor_names["relation"])
            graph.fail_on_tx = 2  # the second clone transaction fails; the first stays committed
            with patched_constant("GRAPH_WRITE_BATCH_MAX_ITEMS", 2):
                try:
                    await source.clone_source_graph(
                        "donor.pdf", DECLARATIVE, None, "new.pdf", DECLARATIVE, None,
                        phase, "good", donor_handler=donor,
                    )
                except RuntimeError as exc:
                    assert "batch 2" in str(exc), exc
                else:
                    raise AssertionError(f"{phase}: the failing clone batch did not propagate")
                partial = clone_dump(graph, SOURCE_AGENT)
                assert partial["entities"], f"{phase}: expected partial MERGE writes from the first batch"
                assert partial != expected_fn(source_names["relation"]), (
                    f"{phase}: the failure should leave an incomplete graph"
                )
                graph.fail_on_tx = None
                graph.tx_count = 0
                graph.tx_details.clear()
                retry_result = await source.clone_source_graph(
                    "donor.pdf", DECLARATIVE, None, "new.pdf", DECLARATIVE, None,
                    phase, "good", donor_handler=donor,
                )
            assert retry_result == clean_result == {"processed": expected_processed}, retry_result
            assert clone_dump(graph, SOURCE_AGENT) == expected_fn(
                source_names["relation"]
            ), f"{phase}: retry did not converge to the clean graph"
            retry_dump = clone_dump(graph, SOURCE_AGENT)
            assert len(retry_dump["entities"]) == len(expected_fn(source_names["relation"])["entities"])
            assert len(retry_dump["relations"]) == len(expected_fn(source_names["relation"])["relations"])
            assert len(retry_dump["similar"]) == len(expected_fn(source_names["relation"])["similar"])
            # no duplicate mention/provenance pairs either
            assert len(retry_dump["mentions"]) == len(set(retry_dump["mentions"]))
            assert len(retry_dump["provenance"]) == len(set(retry_dump["provenance"]))
        print("PASS clone mid-transaction failure propagates and retry converges (both phases)")

    BASELINE_TESTS = [
        test_baseline_spacy_clone_canonical_graph_dump,
        test_baseline_concept_clone_canonical_graph_dump,
        test_baseline_purge_multi_batch_source_final_state,
        test_baseline_phase_scoped_purge_unchanged,
        test_baseline_strip_provenance_multi_batch_final_state,
        test_baseline_clone_stale_and_missing_donor_raise_reuse_stale,
        test_baseline_wipe_tenant_graph_statements_unchanged,
        test_baseline_purge_failure_propagates,
    ]
    NEW_BEHAVIOR_TESTS = [
        test_spacy_clone_writes_split_in_bounded_transactions,
        test_concept_clone_writes_split_in_bounded_transactions,
        test_strip_provenance_bounded_candidate_loops,
        test_purge_multi_batch_bounded_candidate_loops_same_result,
        test_clone_mid_transaction_failure_propagates_and_retry_converges,
    ]

    async def run_tests(tests):
        failed = 0
        for test in tests:
            try:
                await test()
            except Exception as exc:  # noqa: BLE001 - report every failure
                failed += 1
                traceback.print_exc()
                print(f"FAIL {test.__name__}: {exc}")
        print(f"\ntest_clone_purge_batching: {len(tests) - failed}/{len(tests)} passed")
        return failed

    # ── manual QA: print counters and graph equality ─────────────────────────

    async def manual_qa():
        print("MANUAL QA scenario A: spaCy clone (GRAPH_WRITE_BATCH_MAX_ITEMS=2, 5 items per list)")
        graph = Neo4jGraph()
        donor = make_handler(DONOR_AGENT, graph)
        source = make_handler(SOURCE_AGENT, graph)
        donor_names = donor._versioned_names("v1", DONOR_AGENT)
        source_names = source._versioned_names("v1", SOURCE_AGENT)
        seed_spacy_clone(graph, donor_names["relation"])
        with patched_constant("GRAPH_WRITE_BATCH_MAX_ITEMS", 2):
            result = await source.clone_source_graph(
                "donor.pdf", DECLARATIVE, None, "new.pdf", DECLARATIVE, None,
                "graph_spacy_extraction", "good", donor_handler=donor,
            )
        print(f"  processed={result['processed']}")
        print(f"  tx_item_counts={[tx['items'] for tx in graph.tx_details]}")
        print(f"  tx_count={len(graph.tx_details)}")
        print(f"  tx_categories={[tx['categories'] for tx in graph.tx_details]}")
        print(f"  max_items_in_tx_query={max_list_in_tx(graph)[0]}")
        print(f"  final_graph_equal_expected="
              f"{clone_dump(graph, SOURCE_AGENT) == expected_spacy_clone_dump(source_names['relation'])}")

        print("MANUAL QA scenario B: concept clone (GRAPH_WRITE_BATCH_MAX_ITEMS=2, 5 items per list)")
        graph = Neo4jGraph()
        donor = make_handler(DONOR_AGENT, graph)
        source = make_handler(SOURCE_AGENT, graph)
        donor_names = donor._versioned_names("v1", DONOR_AGENT)
        source_names = source._versioned_names("v1", SOURCE_AGENT)
        seed_concept_clone(graph, donor_names["relation"])
        with patched_constant("GRAPH_WRITE_BATCH_MAX_ITEMS", 2):
            result = await source.clone_source_graph(
                "donor.pdf", DECLARATIVE, None, "new.pdf", DECLARATIVE, None,
                "graph_llm_extraction", "good", donor_handler=donor,
            )
        print(f"  processed={result['processed']}")
        print(f"  tx_item_counts={[tx['items'] for tx in graph.tx_details]}")
        print(f"  tx_count={len(graph.tx_details)}")
        print(f"  tx_categories={[tx['categories'] for tx in graph.tx_details]}")
        print(f"  max_items_in_tx_query={max_list_in_tx(graph)[0]}")
        print(f"  final_graph_equal_expected="
              f"{clone_dump(graph, SOURCE_AGENT) == expected_concept_clone_dump(source_names['relation'])}")

        print("MANUAL QA scenario C: provenance strip (DELETE_BATCH_MAX_ITEMS=2, 7 matching edges)")
        graph = Neo4jGraph()
        tenant = SOURCE_AGENT
        handler = make_handler(tenant, graph)
        for i in range(7):
            a, b = f"{tenant}:qa-{i}", f"{tenant}:qb-{i}"
            add_entity(graph, a, tenant, f"qa-{i}", "PERSON", ["PERSON"], "{}", None)
            add_entity(graph, b, tenant, f"qb-{i}", "PERSON", ["PERSON"], "{}", None)
            add_relation(graph, a, b, "R_MATCH", source_files=["big.pdf"])
        session = _Session(graph)
        with patched_constant("DELETE_BATCH_MAX_ITEMS", 2):
            await handler._strip_provenance(session, key="big.pdf", concept_gen=False)
        selects = [e["result_len"] for e in graph.query_log if "RETURN elementId(r) AS rid" in e["query"]]
        updates = [len(e["params"].get("rids", [])) for e in graph.query_log
                   if "SET r.source_files" in e["query"]]
        print(f"  select_result_sizes={selects}")
        print(f"  strip_rids_batches={updates}")
        print(f"  max_ids_in_query={max_list_param(graph)[0]}")
        print(f"  matching_edges_remaining="
              f"{sum(1 for r in graph.relations.values() if 'big.pdf' in (r.get('source_files') or []))}")

        print("MANUAL QA scenario D: multi-batch purge (DELETE_BATCH_MAX_ITEMS=2, 205 docs)")
        graph = Neo4jGraph()
        tenant = SOURCE_AGENT
        handler = make_handler(tenant, graph)
        seed_purge_multibatch(graph, tenant)
        with patched_constant("DELETE_BATCH_MAX_ITEMS", 2):
            doc_count = await handler.purge_source_graph_artifacts("big.pdf", DECLARATIVE)
        doc_pages = [e["result_len"] for e in graph.query_log
                     if "RETURN d.id AS id" in e["query"] and "d.metadata CONTAINS $meta" in e["query"]]
        cand = [e["result_len"] for e in graph.query_log
                if "RETURN DISTINCT e.id AS id" in e["query"]
                and "type(r) IN ['PROVENANCE', 'MENTIONS']" in e["query"]]
        sims = [e["result_len"] for e in graph.query_log
                if "RETURN DISTINCT elementId(r) AS rid" in e["query"] and "SIMILAR_TO" in e["query"]]
        print(f"  doc_count={doc_count}")
        print(f"  doc_page_result_sizes={doc_pages}")
        print(f"  candidate_select_result_sizes={cand}")
        print(f"  similar_select_result_sizes={sims}")
        print(f"  max_ids_in_query={max_list_param(graph)[0]}")
        print(f"  final_state_equal_expected="
              f"{graph_state(graph, tenant) == expected_purge_multibatch_state(tenant)}")
        print(f"  shared_entity_survived={f'{tenant}:shared-e' in graph.entities}")
        print(f"  untouched_entity_survived={f'{tenant}:untouched-orphan' in graph.entities}")

    # ── adversarial probes ───────────────────────────────────────────────────

    async def adversarial():
        print("ADVERSARIAL malformed input: missing donor documents -> ReuseStale, no writes")
        graph = Neo4jGraph()
        source = make_handler(SOURCE_AGENT, graph)
        donor = make_handler(DONOR_AGENT, graph)
        seed_clone_docs(graph)
        for doc_id in [d for d in graph.docs if d.startswith("d")]:
            del graph.docs[doc_id]
        try:
            await source.clone_source_graph(
                "donor.pdf", DECLARATIVE, None, "new.pdf", DECLARATIVE, None,
                "graph_spacy_extraction", "good", donor_handler=donor,
            )
            print("  result=unexpected-success")
        except ReuseStale as exc:
            print(f"  result=ReuseStale:{exc}")
        print(f"  clone_transactions={graph.tx_count}")

        print("ADVERSARIAL malformed input: stale donor hash -> ReuseStale, no writes")
        graph = Neo4jGraph()
        source = make_handler(SOURCE_AGENT, graph)
        donor = make_handler(DONOR_AGENT, graph)
        donor_names = donor._versioned_names("v1", DONOR_AGENT)
        seed_spacy_clone(graph, donor_names["relation"])
        for doc_id in [d for d in graph.docs if d.startswith("d")]:
            graph.docs[doc_id]["metadata"]["hash"] = "stale"
        try:
            await source.clone_source_graph(
                "donor.pdf", DECLARATIVE, None, "new.pdf", DECLARATIVE, None,
                "graph_spacy_extraction", "good", donor_handler=donor,
            )
            print("  result=unexpected-success")
        except ReuseStale as exc:
            print(f"  result=ReuseStale:{exc}")
        print(f"  clone_transactions={graph.tx_count}")

        print("ADVERSARIAL stale state: clone retry after mid-transaction failure")
        graph = Neo4jGraph()
        source = make_handler(SOURCE_AGENT, graph)
        donor = make_handler(DONOR_AGENT, graph)
        donor_names = donor._versioned_names("v1", DONOR_AGENT)
        source_names = source._versioned_names("v1", SOURCE_AGENT)
        seed_spacy_clone(graph, donor_names["relation"])
        graph.fail_on_tx = 2
        with patched_constant("GRAPH_WRITE_BATCH_MAX_ITEMS", 2):
            try:
                await source.clone_source_graph(
                    "donor.pdf", DECLARATIVE, None, "new.pdf", DECLARATIVE, None,
                    "graph_spacy_extraction", "good", donor_handler=donor,
                )
                print("  first_attempt=unexpected-success")
            except RuntimeError as exc:
                print(f"  first_attempt=error:{exc}")
            partial_entities = len(clone_dump(graph, SOURCE_AGENT)["entities"])
            graph.fail_on_tx = None
            graph.tx_count = 0
            graph.tx_details.clear()
            retry = await source.clone_source_graph(
                "donor.pdf", DECLARATIVE, None, "new.pdf", DECLARATIVE, None,
                "graph_spacy_extraction", "good", donor_handler=donor,
            )
        print(f"  partial_entities_after_failure={partial_entities}")
        print(f"  retry_processed={retry['processed']}")
        print(f"  retry_graph_equal_expected="
              f"{clone_dump(graph, SOURCE_AGENT) == expected_spacy_clone_dump(source_names['relation'])}")

        print("ADVERSARIAL stale state: purge failure before any mutation propagates; retry converges")
        graph = Neo4jGraph()
        tenant = SOURCE_AGENT
        handler = make_handler(tenant, graph)
        seed_purge_multibatch(graph, tenant)
        before_failure = graph_state(graph, tenant)
        failed = {"done": False}

        def fail_once(q, params):
            if ("RETURN DISTINCT e.id AS id" in q
                    and "type(r) IN ['PROVENANCE', 'MENTIONS']" in q
                    and not failed["done"]):
                failed["done"] = True
                return True
            return False

        graph.fail_on_query = fail_once
        try:
            await handler.purge_source_graph_artifacts("big.pdf", DECLARATIVE)
            print("  first_attempt=unexpected-success")
        except RuntimeError as exc:
            print(f"  first_attempt=error:{exc}")
        print(f"  state_unchanged_after_failure={graph_state(graph, tenant) == before_failure}")
        graph.fail_on_query = None
        doc_count = await handler.purge_source_graph_artifacts("big.pdf", DECLARATIVE)
        print(f"  retry_doc_count={doc_count}")
        print(f"  retry_state_equal_expected="
              f"{graph_state(graph, tenant) == expected_purge_multibatch_state(tenant)}")

        print("ADVERSARIAL stale state: purge delete failure propagates (no retry claim)")
        graph = Neo4jGraph()
        handler = make_handler(tenant, graph)
        seed_purge_multibatch(graph, tenant)
        graph.fail_on_query = lambda q, params: "DETACH DELETE e" in q
        try:
            await handler.purge_source_graph_artifacts("big.pdf", DECLARATIVE)
            print("  result=unexpected-success")
        except RuntimeError as exc:
            print(f"  result=error:{exc}")
        print("  note=a failure between edge deletion and pruning leaves a partial state (pre-existing)")
        graph.fail_on_query = None

        print("ADVERSARIAL misleading success output: actual outputs")
        graph = Neo4jGraph()
        donor = make_handler(DONOR_AGENT, graph)
        source = make_handler(SOURCE_AGENT, graph)
        donor_names = donor._versioned_names("v1", DONOR_AGENT)
        seed_spacy_clone(graph, donor_names["relation"])
        with patched_constant("GRAPH_WRITE_BATCH_MAX_ITEMS", 2):
            clone_result = await source.clone_source_graph(
                "donor.pdf", DECLARATIVE, None, "new.pdf", DECLARATIVE, None,
                "graph_spacy_extraction", "good", donor_handler=donor,
            )
        g2 = Neo4jGraph()
        h2 = make_handler(SOURCE_AGENT, g2)
        seed_purge_multibatch(g2, SOURCE_AGENT)
        with patched_constant("DELETE_BATCH_MAX_ITEMS", 2):
            purge_doc_count = await h2.purge_source_graph_artifacts("big.pdf", DECLARATIVE)
        print(f"  clone_result={clone_result} clone_transactions={graph.tx_count} "
              f"max_items_in_tx={max_list_in_tx(graph)[0]}")
        print(f"  purge_doc_count={purge_doc_count} max_ids={max_list_param(g2)[0]} "
              f"shared_survived={f'{SOURCE_AGENT}:shared-e' in g2.entities}")
        print("ADVERSARIAL long-running: none (batch sizes are the existing memory-guard constants)")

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
