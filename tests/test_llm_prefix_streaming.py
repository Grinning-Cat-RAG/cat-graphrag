"""LLM phase prefix selection and batched concept writes (todo 7).

Standalone, import-safe harness (the host imports every ``.py`` under the plugin): the ENTIRE body lives inside
``if __name__ == "__main__":`` so importing this file executes nothing. It stubs the external services the plugin
imports (no real Cat/Neo4j/spaCy is loaded) and drives the REAL ``GraphRAGHandler`` orchestration against an
in-memory point store and an in-memory graph at the Neo4j session boundary.

What is verified:

- baseline characterization (passes on the previous all-at-once implementation):
  - the combined LLM prompt/text selected by ``_select_extraction_text_points`` + concatenation on a multi-chunk
    fixture (card/binary/blank/image/punctuation chunks, card-flagged prose, start_index vs chunk_index precedence,
    unpositioned points) is pinned;
  - the cutoff includes the crossing chunk; the selector budget is settings-driven
    (``concept_extraction_batch_chars * concept_extraction_max_batches``, default 12000) and the combined text is
    the full join of the planned unique points (no hardcoded 12k truncation);
  - ``_store_concept_relations`` produces the pinned final concept graph (entities, types, metadata, RELATED_TO
    edge, provenance) and is idempotent on re-run;
  - LLM timeout/empty/invalid output mapping is unchanged (``not_ready`` / ``error`` / ``done`` + warning);
  - an all-binary/card source is ``done`` + ``empty-extraction`` warning with the real stored count;
- new behavior (fails before the implementation):
  - ``select_source_text_prefix`` pages with finite limits (no vectors), returns the identical selected points/text
    as the previous ``_select_extraction_text_points`` + concatenation on the same fixtures;
  - ``run_llm_extraction_phase`` no longer calls ``get_source_points`` (no vectors loaded) and the spy LLM receives
    the identical combined text;
  - the all-binary/card case uses a bounded metadata-only count pass and passes ``stored_count`` to
    ``_extract_concept_relations``;
  - ``CONCEPT_WRITE_BATCH_SIZE == 200``; ``_store_concept_relations`` runs one ``execute_write`` per batch of at
    most 200 items (concepts batch, relations batch resets the counter), final graph equivalent;
  - a write failure inside a batch propagates and a retry remains idempotent (MERGE).

Run as a plain script:

    python tests/test_llm_prefix_streaming.py [--baseline] [--manual-qa] [--adversarial]
"""

if __name__ == "__main__":
    import argparse
    import asyncio
    import copy
    import importlib
    import importlib.util
    import json
    import os
    import sys
    import types
    from unittest.mock import patch

    TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
    REPO_ROOT = os.path.dirname(TESTS_DIR)

    def _load_kg_harness():
        """Reuse the import-safe stub set from the sibling standalone test."""
        path = os.path.join(TESTS_DIR, "test_kg_master_switch.py")
        spec = importlib.util.spec_from_file_location("_kg_stub_harness_llm", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module._install_stubs()
        return module

    _load_kg_harness()

    _pkg = types.ModuleType("catgraphrag_llmstreamtest")
    _pkg.__path__ = [REPO_ROOT]
    sys.modules["catgraphrag_llmstreamtest"] = _pkg
    graphrag_handler = importlib.import_module("catgraphrag_llmstreamtest.graphrag_handler")
    from cat.services.memory.models import VectorMemoryType

    DECLARATIVE = str(VectorMemoryType.DECLARATIVE)
    AGENT = "agent_llmstream"
    StructuredLLMError = graphrag_handler.StructuredLLMError

    # ── in-memory point store at the get_all_tenant_points boundary ──────────

    class FakeStore:
        def __init__(self):
            self.docs = {}  # id -> {"collection", "content", "metadata", "vector"}
            self.page_reads = []  # (limit, offset, with_vectors, metadata)
            self.purges = []  # (source, collection, chat_id, phase)
            self.read_calls = 0
            self.fail_read_on_call = None

        def add(self, pid, content, metadata, collection=DECLARATIVE, vector=None):
            self.docs[pid] = {
                "collection": collection,
                "content": content,
                "metadata": dict(metadata),
                "vector": vector,
            }

        def matching(self, collection, metadata):
            out = []
            for pid, doc in self.docs.items():
                if doc["collection"] != collection:
                    continue
                if all(doc["metadata"].get(k) == v for k, v in (metadata or {}).items()):
                    out.append(pid)
            return sorted(out)

        async def get_all_tenant_points(
            self, collection_name, limit=None, offset=None, metadata=None, with_vectors=True
        ):
            self.read_calls += 1
            self.page_reads.append((limit, offset, with_vectors, dict(metadata or {})))
            if self.fail_read_on_call == self.read_calls:
                raise RuntimeError("store read failed")
            rows = self.matching(collection_name, metadata)
            skip = int(offset) if offset and str(offset).isdigit() else 0
            if limit is None:
                chosen = rows[skip:]
                next_offset = None
            else:
                chosen = rows[skip:skip + limit]
                next_offset = str(skip + len(chosen)) if len(chosen) == limit else None
            points = [
                types.SimpleNamespace(
                    id=pid,
                    payload={
                        "id": pid,
                        "page_content": self.docs[pid]["content"],
                        "metadata": dict(self.docs[pid]["metadata"]),
                    },
                    vector=self.docs[pid]["vector"] if with_vectors else None,
                )
                for pid in chosen
            ]
            return points, next_offset

    # ── in-memory graph at the Neo4j session boundary (concept writes) ───────

    class ConceptGraph:
        def __init__(self):
            self.entities = {}  # id -> entity dict
            self.relations = {}  # (s, t, type) -> edge dict
            self.provenance = set()  # (doc_id, entity_id)
            self.transactions = []  # item counts per committed execute_write
            self.tx_queries = []  # query strings per committed execute_write
            self.tx_count = 0
            self.fail_on_transaction = None  # 1-based transaction index to fail
            self.fail_on_item = None  # (tx_index, item_index) to fail inside a batch

        def reset_counters(self):
            self.transactions = []
            self.tx_queries = []
            self.tx_count = 0

        def snapshot(self):
            return (
                copy.deepcopy(self.entities),
                copy.deepcopy(self.relations),
                set(self.provenance),
            )

        def restore(self, snapshot):
            self.entities, self.relations, self.provenance = snapshot

        def _apply_endpoint(self, eid, name, etype, gen, metadata):
            entity = self.entities.get(eid)
            if entity is None:
                for other in self.entities.values():
                    if other["name"] == name:
                        entity = other
                        entity["id"] = eid
                        self.entities[eid] = entity
                        break
            if entity is None:
                entity = {
                    "id": eid,
                    "name": name,
                    "type": None,
                    "types": None,
                    "metadata": {},
                    "concept_gen": gen if gen is not None else None,
                    "concept_gen_active": None,
                    "tracked_by_provenance": False,
                }
                self.entities[eid] = entity
            if gen is not None and entity["concept_gen"] is not None:
                entity["concept_gen"] = gen
            if gen is not None and entity["concept_gen"] == gen:
                entity["concept_gen_active"] = None
            entity["name"] = name
            if entity["type"] is None:
                entity["type"] = etype
            if entity["types"] is None:
                entity["types"] = [etype]
            elif etype not in entity["types"]:
                entity["types"] = entity["types"] + [etype]
            entity["tracked_by_provenance"] = True
            entity["metadata"] = json.loads(metadata)

        def _apply_relation(self, params):
            self._apply_endpoint(
                params["subject_id"], params["subject"], params["s_type"],
                params["s_gen"], params["s_metadata"],
            )
            self._apply_endpoint(
                params["object_id"], params["object"], params["o_type"],
                params["t_gen"], params["t_metadata"],
            )
            key = (params["subject_id"], params["object_id"], params["rel_type"])
            edge = self.relations.get(key)
            if edge is None:
                edge = {"weight": None, "text": None, "source_files": None, "concept_gen": None}
                self.relations[key] = edge
            if params["r_gen"] is not None:
                edge["concept_gen"] = params["r_gen"]
            if edge["weight"] is None:
                edge["weight"] = 1.0
            edge["text"] = params["rel_text"]
            sf = params["source_files"]
            if sf is not None:
                if edge["source_files"] is None:
                    edge["source_files"] = list(sf)
                else:
                    edge["source_files"] = [
                        x for x in edge["source_files"] if x not in sf
                    ] + list(sf)

        def _apply_provenance(self, params):
            for did in params["doc_ids"]:
                self.provenance.add((did, params["subject_id"]))
                self.provenance.add((did, params["object_id"]))

        def dump(self):
            names = {eid: e["name"] for eid, e in self.entities.items()}
            return {
                "entities": sorted(
                    (
                        {
                            "name": e["name"],
                            "type": e["type"],
                            "types": list(e["types"]),
                            "metadata": e["metadata"],
                            "concept_gen": e["concept_gen"],
                            "concept_gen_active": e["concept_gen_active"],
                            "tracked_by_provenance": e["tracked_by_provenance"],
                        }
                        for e in self.entities.values()
                    ),
                    key=lambda x: x["name"],
                ),
                "relations": sorted(
                    (
                        {
                            "origin": names.get(s, s),
                            "destination": names.get(t, t),
                            "type": typ,
                            "weight": r["weight"],
                            "text": r["text"],
                            "source_files": (
                                list(r["source_files"]) if r["source_files"] is not None else None
                            ),
                            "concept_gen": r["concept_gen"],
                        }
                        for (s, t, typ), r in self.relations.items()
                    ),
                    key=lambda x: (x["origin"], x["destination"], x["type"]),
                ),
                "provenance": sorted(
                    (doc_id, names.get(eid, eid)) for doc_id, eid in self.provenance
                ),
            }

    class _Result:
        def __init__(self, record=None):
            self._record = record

        async def single(self):
            return self._record

        async def data(self):
            return [] if self._record is None else [self._record]

        def __aiter__(self):
            return self._iter()

        async def _iter(self):
            if self._record is not None:
                yield self._record

        async def consume(self):
            return None

    class _Tx:
        def __init__(self, session, tx_index):
            self.session = session
            self.tx_index = tx_index
            self.items = 0
            self.queries = []

        async def run(self, query, **params):
            q = str(query)
            self.queries.append(q)
            graph = self.session.graph
            is_endpoint = "MERGE (z:Entity" in q and "SET e.metadata = $metadata" in q
            is_relation = "MERGE (s)-[r:RELATED_TO" in q
            if is_endpoint or is_relation:
                next_item = self.items + 1
                if graph.fail_on_item == (self.tx_index, next_item):
                    raise RuntimeError(
                        f"neo4j item {next_item} of batch {self.tx_index} failed"
                    )
                self.items = next_item
            if "RETURN n.metadata AS md" in q:
                entity = graph.entities.get(params["eid"])
                return _Result({"md": json.dumps(entity["metadata"]) if entity else None})
            if "RETURN s.metadata AS smd, t.metadata AS tmd" in q:
                s = graph.entities.get(params["sid"])
                t = graph.entities.get(params["tid"])
                return _Result({
                    "smd": json.dumps(s["metadata"]) if s else None,
                    "tmd": json.dumps(t["metadata"]) if t else None,
                })
            if is_endpoint:
                graph._apply_endpoint(
                    params["eid"], params["name"], params["type"],
                    params["gen"], params["metadata"],
                )
                return _Result()
            if is_relation:
                graph._apply_relation(params)
                return _Result()
            if "UNWIND $doc_ids AS did" in q and "MERGE (d)-[:PROVENANCE]->(s)" in q:
                graph._apply_provenance(params)
                return _Result()
            raise AssertionError(f"Unhandled concept query:\n{q}\nparams={params}")

    class _ConceptSession:
        def __init__(self, graph):
            self.graph = graph

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def run(self, query, **params):
            # The previous implementation ran the provenance statement via session.run.
            q = str(query)
            if "UNWIND $doc_ids AS did" in q and "MERGE (d)-[:PROVENANCE]->(s)" in q:
                self.graph._apply_provenance(params)
                return _Result()
            raise AssertionError(f"Unhandled session.run query:\n{q}\nparams={params}")

        async def execute_write(self, fn):
            self.graph.tx_count += 1
            tx_index = self.graph.tx_count
            tx = _Tx(self, tx_index)
            snapshot = self.graph.snapshot()
            try:
                if self.graph.fail_on_transaction == tx_index:
                    raise RuntimeError(f"neo4j batch {tx_index} failed")
                await fn(tx)
            except Exception:
                self.graph.restore(snapshot)
                raise
            self.graph.transactions.append(tx.items)
            self.graph.tx_queries.append(tx.queries)

    class _ConceptSessionCM:
        def __init__(self, session):
            self.session = session

        async def __aenter__(self):
            return self.session

        async def __aexit__(self, *exc):
            return False

    # ── spy structured LLM ───────────────────────────────────────────────────

    class _LLMResult:
        def __init__(self, model, text):
            self.model = model
            self.text = text

    class SpyStructuredLLM:
        calls = 0
        prompts = []
        behavior = None

        async def run(self, prompt, llm, output_model):
            type(self).calls += 1
            type(self).prompts.append(prompt)
            return type(self).behavior()

    def reset_llm():
        SpyStructuredLLM.calls = 0
        SpyStructuredLLM.prompts = []
        SpyStructuredLLM.behavior = None

    # ── handler / fixtures ───────────────────────────────────────────────────

    def make_handler(store, **overrides):
        kwargs = dict(
            neo4j_uri="bolt://fake",
            neo4j_user="u",
            neo4j_password="p",
            enable_entity_extraction=True,
            enable_concept_relations=True,
        )
        kwargs.update(overrides)
        handler = graphrag_handler.GraphRAGHandler(**kwargs)
        handler.agent_id = AGENT
        handler._generation = "v1"
        handler._names = handler._versioned_names("v1", AGENT)
        handler.get_all_tenant_points = store.get_all_tenant_points

        async def ensure_connected(*args, **kwargs):
            return None

        async def purge(source, collection_name, chat_id=None, phase=None):
            store.purges.append((source, collection_name, chat_id, phase))
            return 0

        async def fingerprint():
            return "gen-1"

        handler._ensure_connected = ensure_connected
        handler.purge_source_graph_artifacts = purge
        handler._concept_fingerprint = fingerprint
        return handler

    def multi_chunk_points():
        """(id, content, metadata) in store order (sorted by id)."""
        return [
            ("a-card", "# CATALOGUE CARD\n## Initial page\nCARD BODY",
             {"source": "a.pdf", "chunk_index": 0}),
            ("b-binary", "%PDF-1.5\n\x00\x01\x02 binary bytes",
             {"source": "a.pdf", "chunk_index": 1}),
            ("c-blank", "   \n\t  ", {"source": "a.pdf", "chunk_index": 2}),
            ("d-image", "[Image] scan.pdf",
             {"source": "a.pdf", "chunk_index": 3, "image": True}),
            ("e-image-file", "[Image] scan.pdf",
             {"source": "a.pdf", "chunk_index": 4, "image_file": "x.png"}),
            ("f-image-mime", "[Image] scan.pdf",
             {"source": "a.pdf", "chunk_index": 5, "image_mime_type": "image/png"}),
            ("g-punct", "--- ... !!! ???", {"source": "a.pdf", "chunk_index": 6}),
            ("h-p30", "THIRTY comes last.",
             {"source": "a.pdf", "start_index": 30, "chunk_index": 0}),
            ("i-p5", "FIVE comes first.",
             {"source": "a.pdf", "start_index": 5, "chunk_index": 999}),
            ("j-p20", "TWENTY comes second.",
             {"source": "a.pdf", "start_index": 20, "chunk_index": 1}),
            ("k-p10", "TEN comes third.",
             {"source": "a.pdf", "start_index": 10, "chunk_index": 2}),
            ("l-leaked", "LEAKED prose with card metadata.",
             {"source": "a.pdf", "start_index": 15, "is_catalogue_card": True,
              "is_catalogue_card_segment": True, "full_card": "# CATALOGUE CARD\n..."}),
            ("m-ci", "CHUNKINDEX positioned.", {"source": "a.pdf", "chunk_index": 25}),
            ("n-zero", "ZERO start index.",
             {"source": "a.pdf", "start_index": 0, "chunk_index": 999}),
            ("o-u1", "UNPOSITIONED one.", {"source": "a.pdf"}),
            ("p-u2", "UNPOSITIONED two.", {"source": "a.pdf"}),
            ("q-repl", "REPLACEMENT flood " + "\ufffd" * 20,
             {"source": "a.pdf", "chunk_index": 7}),
            ("r-nul", "NUL \x00 byte prose", {"source": "a.pdf", "chunk_index": 8}),
            ("s-pdf-space", "  %PDF-1.7 leading spaces",
             {"source": "a.pdf", "chunk_index": 9}),
            ("t-card-space", "  # CATALOGUE CARD leading spaces",
             {"source": "a.pdf", "chunk_index": 10}),
            ("u-low-repl", "Prose with one \ufffd replacement char.",
             {"source": "a.pdf", "chunk_index": 11}),
            ("v-image-flag-str", "IMAGE flag string is not True.",
             {"source": "a.pdf", "chunk_index": 12, "image": "yes"}),
            ("w-image-flag-int", "IMAGE flag int is not True.",
             {"source": "a.pdf", "chunk_index": 13, "image": 1}),
            ("x-card-flag-only", "CARD flag only, real prose.",
             {"source": "a.pdf", "chunk_index": 14, "is_catalogue_card": True}),
            ("y-unicode", "Café résumé naïve 漢字 Привет",
             {"source": "a.pdf", "chunk_index": 15}),
            ("z-digits", "12345", {"source": "a.pdf", "chunk_index": 16}),
        ]

    def cutoff_points(count=130, size=100, source="big.pdf"):
        return [
            (f"c{i:03d}", f"{i:03d} " + "x" * (size - 4),
             {"source": source, "chunk_index": i})
            for i in range(count)
        ]

    def binary_only_points(source="bin.pdf"):
        return [
            ("card1", "# CATALOGUE CARD\n## Initial page\nCARD BODY",
             {"source": source, "chunk_index": 0, "is_catalogue_card": True}),
            ("card2", "%PDF-1.5\n\x00\x00 more binary",
             {"source": source, "chunk_index": 1, "is_catalogue_card": True}),
        ]

    def seed_store(points, collection=DECLARATIVE):
        store = FakeStore()
        for pid, content, metadata in points:
            store.add(pid, content, metadata, collection=collection)
        return store

    def reference_selection(points, max_chars=12000):
        """Independent reference of the ordered selection + crossing-chunk cutoff (no text truncation)."""
        selected = []
        for arrival, (pid, content, metadata) in enumerate(points):
            if not content.strip():
                continue
            if (
                metadata.get("image") is True
                or metadata.get("image_file")
                or metadata.get("image_mime_type")
            ):
                continue
            if "\x00" in content or content.lstrip().startswith("%PDF"):
                continue
            sample = content[:4096]
            if sample and sample.count("\ufffd") / len(sample) >= 0.10:
                continue
            if content.lstrip().startswith("# CATALOGUE CARD"):
                continue
            if not any(ch.isalnum() for ch in content):
                continue
            position = metadata.get("start_index")
            if position is None:
                position = metadata.get("chunk_index")
            selected.append((
                position is None,
                position if position is not None else 0,
                arrival,
                pid,
                content,
            ))
        selected.sort(key=lambda item: (item[0], item[1], item[2]))
        texts = []
        total = 0
        for _unpos, _pos, _arr, _pid, content in selected:
            texts.append(content)
            total += len(content)
            if total > max_chars:
                break
        combined = "\n\n".join(texts)
        return [item[3] for item in selected[:len(texts)]], combined

    PRODUCT = {
        "concepts": [
            {"type": "CONCEPT", "text": "Algebra"},
            {"type": "CONCEPT", "text": "Calculus"},
        ],
        "relations": [
            {
                "type": "PREREQUISITE_FOR",
                "origin": "Algebra",
                "destination": "Calculus",
                "text": "Algebra is a prerequisite for Calculus",
            }
        ],
    }

    def product_behavior():
        return _LLMResult(PRODUCT, json.dumps(PRODUCT))

    def run_phase(handler, source="a.pdf", chat_id=None, cat=None):
        if cat is None:
            cat = types.SimpleNamespace(large_language_model=object())
        return handler.run_llm_extraction_phase(source, DECLARATIVE, chat_id, cat)

    def concept_fixture():
        return {
            "concepts": [
                {"type": "CONCEPT", "text": "Overfitting", "_norm": "overfitting"},
                {"type": "DEFINITION", "text": "Generalization", "_norm": "generalization"},
            ],
            "relations": [
                {
                    "type": "CAUSES",
                    "origin": "Overfitting",
                    "destination": "Generalization",
                    "text": "Overfitting causes poor generalization",
                },
            ],
        }

    def expected_concept_dump():
        metadata = {"source_documents": ["d1", "d2"], "confidence": 0.0}
        return {
            "entities": [
                {
                    "name": "generalization",
                    "type": "DEFINITION",
                    "types": ["DEFINITION"],
                    "metadata": metadata,
                    "concept_gen": "gen-1",
                    "concept_gen_active": None,
                    "tracked_by_provenance": True,
                },
                {
                    "name": "overfitting",
                    "type": "CONCEPT",
                    "types": ["CONCEPT"],
                    "metadata": metadata,
                    "concept_gen": "gen-1",
                    "concept_gen_active": None,
                    "tracked_by_provenance": True,
                },
            ],
            "relations": [
                {
                    "origin": "overfitting",
                    "destination": "generalization",
                    "type": "CAUSES",
                    "weight": 1.0,
                    "text": "Overfitting causes poor generalization",
                    "source_files": ["a.pdf"],
                    "concept_gen": "gen-1",
                }
            ],
            "provenance": [
                ("d1", "generalization"),
                ("d1", "overfitting"),
                ("d2", "generalization"),
                ("d2", "overfitting"),
            ],
        }

    async def store_concepts(handler, graph, relations, source="a.pdf",
                             document_ids=("d1", "d2"), concept_gen="gen-1"):
        session = _ConceptSession(graph)
        handler._get_session = lambda: _ConceptSessionCM(session)
        await handler._store_concept_relations(
            AGENT,
            relations,
            source=source,
            document_ids=list(document_ids),
            concept_gen=concept_gen,
        )

    # ── baseline characterization tests (pass on unchanged code) ─────────────

    async def test_baseline_selected_text_and_prompt_on_multi_chunk_fixture():
        reset_llm()
        SpyStructuredLLM.behavior = product_behavior
        points = multi_chunk_points()
        store = seed_store(points)
        handler = make_handler(store)
        stored = []

        async def capture_store(tenant_id, relations, source=None, document_ids=None, concept_gen=None):
            stored.append((tenant_id, relations, source, document_ids, concept_gen))

        handler._store_concept_relations = capture_store
        with patch.object(graphrag_handler, "StructuredLLM", SpyStructuredLLM):
            outcome = await run_phase(handler)

        expected_ids, expected_combined = reference_selection(points)
        assert expected_ids == [
            "n-zero", "i-p5", "k-p10", "u-low-repl", "v-image-flag-str",
            "w-image-flag-int", "x-card-flag-only", "l-leaked", "y-unicode",
            "z-digits", "j-p20", "m-ci", "h-p30", "o-u1", "p-u2",
        ], expected_ids
        assert outcome["status"] == "done", outcome
        # Default two-stage path: one concepts-only Stage 1 call and one
        # relations-only Stage 2 call.
        assert SpyStructuredLLM.calls == 2, SpyStructuredLLM.calls
        stage1_prompt, stage2_prompt = SpyStructuredLLM.prompts
        assert stage1_prompt.endswith(expected_combined), "combined text is not the Stage 1 prompt tail"
        assert expected_combined in stage2_prompt, "combined text is not in the Stage 2 snippets"
        for dropped in ("CARD BODY", "%PDF", "binary bytes", "scan.pdf", "--- ...", "REPLACEMENT flood"):
            assert dropped not in stage1_prompt, f"dropped content leaked into the Stage 1 prompt: {dropped!r}"
            assert dropped not in stage2_prompt, f"dropped content leaked into the Stage 2 prompt: {dropped!r}"
        assert stored, stored
        stored_product = stored[0][1]
        assert [c["text"] for c in stored_product["concepts"]] == ["Algebra", "Calculus"], stored_product
        assert [c["type"] for c in stored_product["concepts"]] == ["CONCEPT", "CONCEPT"], stored_product
        assert len(stored_product["relations"]) == 1, stored_product
        relation = stored_product["relations"][0]
        assert relation["type"] == "PREREQUISITE_FOR", relation
        assert relation["origin"] == "Algebra" and relation["destination"] == "Calculus", relation
        assert relation["text"] == "Algebra is a prerequisite for Calculus", relation
        print("PASS baseline selected text and prompt on multi-chunk fixture")

    async def test_baseline_cutoff_includes_crossing_chunk_without_hardcoded_truncation():
        reset_llm()
        SpyStructuredLLM.behavior = product_behavior
        points = cutoff_points()
        store = seed_store(points)
        handler = make_handler(store)
        handler._store_concept_relations = _noop_store
        with patch.object(graphrag_handler, "StructuredLLM", SpyStructuredLLM):
            outcome = await run_phase(handler, source="big.pdf")

        assert handler._extraction_text_budget_chars() == 12000
        expected_ids, expected_combined = reference_selection(points)
        assert len(expected_ids) == 121, len(expected_ids)
        assert expected_ids[-1] == "c120", expected_ids[-1]
        assert not expected_combined.endswith(" [truncated]"), expected_combined[-40:]
        assert len(expected_combined) == 121 * 100 + 120 * 2, len(expected_combined)
        assert outcome["status"] == "done", outcome
        # Default two-stage path: the planner splits the 121 selected points
        # into 4 batches (default 3000-char batches, max 4), then Stage 2 runs
        # one relation group over the 2 concepts the fake returns.
        assert SpyStructuredLLM.calls == 5, SpyStructuredLLM.calls
        stage1_prompts = SpyStructuredLLM.prompts[:4]
        stage2_prompt = SpyStructuredLLM.prompts[4]
        stage1_texts = []
        for prompt in stage1_prompts:
            marker = "Text:\n"
            assert marker in prompt, prompt[-200:]
            stage1_texts.append(prompt.split(marker, 1)[1])
        joined_stage1 = "\n\n".join(stage1_texts)
        assert joined_stage1 == expected_combined
        # The selection includes the crossing chunk (c120) and the planner keeps all planned points.
        assert "120 xxx" in joined_stage1 and "121 xxx" not in joined_stage1
        assert "Algebra (CONCEPT)" in stage2_prompt and "Calculus (CONCEPT)" in stage2_prompt
        print("PASS baseline cutoff includes crossing chunk without hardcoded truncation")

    async def test_baseline_concept_store_final_graph():
        graph = ConceptGraph()
        handler = make_handler(FakeStore())
        await store_concepts(handler, graph, concept_fixture())
        assert graph.dump() == expected_concept_dump(), graph.dump()
        # Re-running the same source+gen is idempotent (MERGE, no weight accumulation).
        await store_concepts(handler, graph, concept_fixture())
        assert graph.dump() == expected_concept_dump(), graph.dump()
        print("PASS baseline concept store final graph and idempotent re-run")

    async def test_baseline_llm_error_mapping_unchanged():
        points = multi_chunk_points()
        # timeout -> not_ready (1x, 2x) then error (4x)
        reset_llm()
        SpyStructuredLLM.behavior = lambda: (_ for _ in ()).throw(TimeoutError("deadline exceeded"))
        handler = make_handler(seed_store(points))
        handler._store_concept_relations = _noop_store
        with patch.object(graphrag_handler, "StructuredLLM", SpyStructuredLLM):
            first = await run_phase(handler)
            second = await run_phase(handler)
            third = await run_phase(handler)
        assert first["status"] == "not_ready", first
        assert second["status"] == "not_ready", second
        assert third["status"] == "error" and "timed out" in third["reason"], third

        # invalid output -> not_ready on the first attempt, error afterwards
        reset_llm()
        SpyStructuredLLM.behavior = lambda: (_ for _ in ()).throw(
            StructuredLLMError("unparsable", "not json at all")
        )
        handler = make_handler(seed_store(points))
        handler._store_concept_relations = _noop_store
        with patch.object(graphrag_handler, "StructuredLLM", SpyStructuredLLM):
            first = await run_phase(handler)
            second = await run_phase(handler)
        assert first["status"] == "not_ready", first
        assert second["status"] == "error", second

        # valid empty output -> done + empty-extraction warning
        reset_llm()
        SpyStructuredLLM.behavior = lambda: _LLMResult(
            {"concepts": [], "relations": []}, '{"concepts": [], "relations": []}'
        )
        handler = make_handler(seed_store(points))
        handler._store_concept_relations = _noop_store
        with patch.object(graphrag_handler, "StructuredLLM", SpyStructuredLLM):
            outcome = await run_phase(handler)
        assert outcome["status"] == "done", outcome
        assert outcome["processed"] == 0, outcome
        assert outcome["warnings"][0]["code"] == "empty-extraction", outcome
        print("PASS baseline LLM timeout/empty/invalid output mapping unchanged")

    async def test_baseline_all_binary_source_done_with_empty_warning():
        reset_llm()
        SpyStructuredLLM.behavior = product_behavior
        store = seed_store(binary_only_points())
        handler = make_handler(store)
        with patch.object(graphrag_handler, "StructuredLLM", SpyStructuredLLM):
            outcome = await run_phase(handler, source="bin.pdf")
        assert outcome["status"] == "done", outcome
        assert outcome["processed"] == 0, outcome
        assert SpyStructuredLLM.calls == 0, SpyStructuredLLM.calls
        warnings = outcome.get("warnings") or []
        assert len(warnings) == 1 and warnings[0]["code"] == "empty-extraction", outcome
        assert "no usable text in 2 point(s) for 'bin.pdf'" == warnings[0]["message"], warnings[0]
        assert store.purges and store.purges[-1][3] == "graph_llm_extraction", store.purges
        print("PASS baseline all-binary source -> done + empty-extraction with real count")

    async def _noop_store(*args, **kwargs):
        return None

    # ── new behavior tests (fail before the implementation) ──────────────────

    async def test_select_source_text_prefix_pages_with_finite_limits():
        points = multi_chunk_points()
        store = seed_store(points)
        handler = make_handler(store)
        old = os.environ.get("CAT_INGESTION_POINT_BATCH_SIZE")
        os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = "3"
        try:
            selected = await handler.select_source_text_prefix(DECLARATIVE, "a.pdf")
        finally:
            if old is None:
                os.environ.pop("CAT_INGESTION_POINT_BATCH_SIZE", None)
            else:
                os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = old

        expected_ids, expected_combined = reference_selection(points)
        assert [p.id for p in selected] == expected_ids, [p.id for p in selected]
        assert "\n\n".join(p.payload["page_content"] for p in selected) == expected_combined
        for p in selected:
            assert p.vector == [], p.vector
            assert set(p.payload) == {"id", "page_content", "metadata"}, p.payload
            assert p.payload["id"] == p.id
        assert store.page_reads, "no page read recorded"
        assert all(limit is not None and limit <= 3 for limit, _o, _v, _m in store.page_reads), store.page_reads
        assert all(with_vectors is False for _l, _o, with_vectors, _m in store.page_reads), store.page_reads
        assert len(store.page_reads) >= 2, "expected multiple pages"
        print("PASS select_source_text_prefix pages with finite limits and no vectors")

    async def test_select_source_text_prefix_matches_previous_selection_on_fixtures():
        for points, source in (
            (multi_chunk_points(), "a.pdf"),
            (cutoff_points(), "big.pdf"),
        ):
            store = seed_store(points)
            handler = make_handler(store)
            budget = handler._extraction_text_budget_chars()
            assert budget == 12000, budget
            selected = await handler.select_source_text_prefix(DECLARATIVE, source)
            expected_ids, expected_combined = reference_selection(points, max_chars=budget)
            assert [p.id for p in selected] == expected_ids, (source, [p.id for p in selected])
            by_id = {pid: content for pid, content, _metadata in points}
            raw_combined = "\n\n".join(by_id[pid] for pid in expected_ids)
            assert "\n\n".join(p.payload["page_content"] for p in selected) == raw_combined
            assert raw_combined == expected_combined
            # The previous all-at-once selection + concatenation on the same fixture.
            all_points = [
                types.SimpleNamespace(
                    id=pid,
                    payload={"id": pid, "page_content": content, "metadata": dict(metadata)},
                    vector=None,
                )
                for pid, content, metadata in points
            ]
            previous = handler._select_extraction_text_points(all_points)
            texts, total = [], 0
            for p in previous:
                content = p.payload["page_content"]
                texts.append(content)
                total += len(content)
                if total > budget:
                    break
            previous_raw = "\n\n".join(texts)
            assert [p.id for p in selected] == [p.id for p in previous[:len(texts)]]
            assert "\n\n".join(p.payload["page_content"] for p in selected) == previous_raw
            assert previous_raw == expected_combined
        print("PASS select_source_text_prefix equals previous selection on both fixtures")

    async def test_llm_phase_uses_selector_no_get_source_points_no_vectors():
        reset_llm()
        SpyStructuredLLM.behavior = product_behavior
        points = multi_chunk_points()
        store = seed_store(points)
        handler = make_handler(store)
        handler._store_concept_relations = _noop_store

        async def forbidden_get_source_points(*args, **kwargs):
            raise AssertionError("run_llm_extraction_phase must not call get_source_points")

        handler.get_source_points = forbidden_get_source_points
        original_select = handler.select_source_text_prefix
        select_calls = []

        async def spy_select(collection_name, source, chat_id=None, max_chars=None):
            select_calls.append((collection_name, source, chat_id, max_chars))
            return await original_select(collection_name, source, chat_id, max_chars)

        handler.select_source_text_prefix = spy_select
        with patch.object(graphrag_handler, "StructuredLLM", SpyStructuredLLM):
            outcome = await run_phase(handler)

        expected_ids, expected_combined = reference_selection(points)
        assert outcome["status"] == "done", outcome
        assert select_calls == [(DECLARATIVE, "a.pdf", None, None)], select_calls
        assert handler._extraction_text_budget_chars() == 12000
        # Default two-stage path: one concepts-only Stage 1 call and one
        # relations-only Stage 2 call.
        assert SpyStructuredLLM.calls == 2, SpyStructuredLLM.calls
        stage1_prompt, stage2_prompt = SpyStructuredLLM.prompts
        assert stage1_prompt.endswith(expected_combined)
        assert expected_combined in stage2_prompt
        assert store.page_reads, "no page read recorded"
        assert all(limit is not None for limit, _o, _v, _m in store.page_reads), store.page_reads
        assert all(with_vectors is False for _l, _o, with_vectors, _m in store.page_reads), store.page_reads
        print("PASS LLM phase uses selector, no get_source_points, no vectors")

    async def test_llm_phase_all_binary_uses_bounded_count_pass():
        reset_llm()
        SpyStructuredLLM.behavior = product_behavior
        store = seed_store(binary_only_points())
        handler = make_handler(store)
        captured = {}

        async def spy_extract(source, stored_points, stray_cat=None, gen=None, llm=None, stored_count=None,
                              document_ids=None, collection_name=None, chat_id=None):
            captured["source"] = source
            captured["stored_points"] = list(stored_points)
            captured["stored_count"] = stored_count
            captured["document_ids"] = document_ids
            return await original_extract(source, stored_points, stray_cat=stray_cat, gen=gen, llm=llm,
                                          stored_count=stored_count, document_ids=document_ids,
                                          collection_name=collection_name, chat_id=chat_id)

        original_extract = handler._extract_concept_relations
        handler._extract_concept_relations = spy_extract
        with patch.object(graphrag_handler, "StructuredLLM", SpyStructuredLLM):
            outcome = await run_phase(handler, source="bin.pdf")

        assert outcome["status"] == "done", outcome
        assert outcome["processed"] == 0, outcome
        assert SpyStructuredLLM.calls == 0, SpyStructuredLLM.calls
        warnings = outcome.get("warnings") or []
        assert len(warnings) == 1 and warnings[0]["code"] == "empty-extraction", outcome
        assert warnings[0]["message"] == "no usable text in 2 point(s) for 'bin.pdf'", warnings[0]
        assert captured["stored_points"] == [], captured
        assert captured["stored_count"] == 2, captured
        assert store.page_reads, "no page read recorded"
        assert all(limit is not None for limit, _o, _v, _m in store.page_reads), store.page_reads
        assert all(with_vectors is False for _l, _o, with_vectors, _m in store.page_reads), store.page_reads
        assert store.purges and store.purges[-1][3] == "graph_llm_extraction", store.purges
        print("PASS all-binary phase uses bounded count pass and stored_count")

    async def test_llm_phase_provenance_document_ids_include_all_source_points():
        reset_llm()
        SpyStructuredLLM.behavior = product_behavior
        points = multi_chunk_points()
        store = seed_store(points)
        handler = make_handler(store)
        stored = []

        async def capture_store(tenant_id, relations, source=None, document_ids=None, concept_gen=None):
            stored.append((source, list(document_ids or [])))

        handler._store_concept_relations = capture_store
        with patch.object(graphrag_handler, "StructuredLLM", SpyStructuredLLM):
            outcome = await run_phase(handler)

        expected_ids, _combined = reference_selection(points)
        all_ids = sorted(pid for pid, _content, _metadata in points)
        assert outcome["status"] == "done", outcome
        assert len(expected_ids) < len(all_ids), (len(expected_ids), len(all_ids))
        assert stored, "concept store was not called"
        assert stored[0][0] == "a.pdf", stored
        assert stored[0][1] == all_ids, (stored[0][1], all_ids)
        assert store.page_reads, "no page read recorded"
        assert all(limit is not None for limit, _o, _v, _m in store.page_reads), store.page_reads
        assert all(with_vectors is False for _l, _o, with_vectors, _m in store.page_reads), store.page_reads
        print("PASS LLM phase provenance document_ids include all source points")

    async def test_llm_phase_all_binary_passes_all_document_ids():
        reset_llm()
        SpyStructuredLLM.behavior = product_behavior
        points = binary_only_points()
        store = seed_store(points)
        handler = make_handler(store)
        captured = {}

        async def spy_extract(source, stored_points, stray_cat=None, gen=None, llm=None, stored_count=None,
                              document_ids=None, collection_name=None, chat_id=None):
            captured["source"] = source
            captured["stored_points"] = list(stored_points)
            captured["stored_count"] = stored_count
            captured["document_ids"] = list(document_ids or [])
            return await original_extract(source, stored_points, stray_cat=stray_cat, gen=gen, llm=llm,
                                          stored_count=stored_count, document_ids=document_ids,
                                          collection_name=collection_name, chat_id=chat_id)

        original_extract = handler._extract_concept_relations
        handler._extract_concept_relations = spy_extract
        with patch.object(graphrag_handler, "StructuredLLM", SpyStructuredLLM):
            outcome = await run_phase(handler, source="bin.pdf")

        all_ids = sorted(pid for pid, _content, _metadata in points)
        assert outcome["status"] == "done", outcome
        assert captured["stored_points"] == [], captured
        assert captured["stored_count"] == 2, captured
        assert captured["document_ids"] == all_ids, (captured["document_ids"], all_ids)
        assert store.page_reads, "no page read recorded"
        assert all(limit is not None for limit, _o, _v, _m in store.page_reads), store.page_reads
        assert all(with_vectors is False for _l, _o, with_vectors, _m in store.page_reads), store.page_reads
        print("PASS all-binary phase passes all document_ids")

    async def test_recompute_provenance_document_ids_include_all_source_points():
        reset_llm()
        SpyStructuredLLM.behavior = product_behavior
        points = multi_chunk_points() + [
            ("u1", "Sourceless prose one.", {"chunk_index": 0}),
            ("u2", "%PDF-1.5\n\x00 binary", {"chunk_index": 1}),
            ("u3", "Sourceless prose two.", {"chunk_index": 2}),
        ]
        store = seed_store(points)
        handler = make_handler(store)
        stored = []

        async def capture_store(tenant_id, relations, source=None, document_ids=None, concept_gen=None):
            stored.append((source, list(document_ids or [])))

        handler._store_concept_relations = capture_store

        async def fake_sources(collection_name, limit=None, offset=None):
            pairs = [("a.pdf", None)] if collection_name == DECLARATIVE else []
            skip = int(offset) if offset and str(offset).isdigit() else 0
            if limit is None:
                return pairs[skip:], None
            page = pairs[skip:skip + limit]
            return page, (str(skip + len(page)) if len(page) == limit else None)

        async def fake_sourceless_chat_ids(collection_name):
            return [None] if collection_name == DECLARATIVE else []

        async def fake_sourceless_points(collection_name, chat_id=None, page_size=None):
            limit = page_size or 256
            rows = [
                types.SimpleNamespace(
                    id=pid,
                    payload={"id": pid, "page_content": doc["content"],
                             "metadata": dict(doc["metadata"])},
                    vector=None,
                )
                for pid, doc in sorted(store.docs.items())
                if doc["collection"] == collection_name
                and not doc["metadata"].get("source")
                and doc["metadata"].get("chat_id") == chat_id
            ]
            for start in range(0, len(rows), limit):
                yield rows[start:start + limit]

        handler.get_all_tenant_sources = fake_sources
        handler._sourceless_chat_ids = fake_sourceless_chat_ids
        handler._iter_sourceless_points = fake_sourceless_points
        with patch.object(graphrag_handler, "StructuredLLM", SpyStructuredLLM):
            await handler.recompute_concept_relations(
                types.SimpleNamespace(large_language_model=object()), gen="gen-1"
            )

        by_source = {source: ids for source, ids in stored}
        known_all = sorted(pid for pid, _c, meta in points if meta.get("source") == "a.pdf")
        unknown_all = sorted(pid for pid, _c, meta in points if not meta.get("source"))
        assert set(by_source) == {"a.pdf", "unknown"}, by_source
        assert by_source["a.pdf"] == known_all, (by_source["a.pdf"], known_all)
        assert by_source["unknown"] == unknown_all, (by_source["unknown"], unknown_all)
        assert len(by_source["a.pdf"]) == 26, len(by_source["a.pdf"])
        assert len(by_source["unknown"]) == 3, len(by_source["unknown"])
        assert store.page_reads, "no page read recorded"
        assert all(limit is not None for limit, _o, _v, _m in store.page_reads), store.page_reads
        assert all(with_vectors is False for _l, _o, with_vectors, _m in store.page_reads), store.page_reads
        print("PASS recompute provenance document_ids include all source points")

    async def test_concept_write_batch_size_constant():
        assert graphrag_handler.CONCEPT_WRITE_BATCH_SIZE == 200, getattr(
            graphrag_handler, "CONCEPT_WRITE_BATCH_SIZE", None
        )
        print("PASS CONCEPT_WRITE_BATCH_SIZE == 200")

    async def test_store_concept_relations_batches_concepts_and_relations():
        concepts = [
            {"type": "CONCEPT", "text": f"Concept {i}", "_norm": f"concept {i}"}
            for i in range(250)
        ]
        relations = [
            {
                "type": "CAUSES",
                "origin": f"Concept {i}",
                "destination": f"Concept {(i + 1) % 250}",
                "text": f"rel {i}",
            }
            for i in range(250)
        ]
        graph = ConceptGraph()
        handler = make_handler(FakeStore())
        await store_concepts(
            handler, graph, {"concepts": concepts, "relations": relations},
            source="big.pdf", document_ids=("d1",), concept_gen="gen-1",
        )
        assert graph.transactions == [200, 50, 200, 50], graph.transactions
        assert all(items <= 200 for items in graph.transactions), graph.transactions
        assert len(graph.entities) == 250, len(graph.entities)
        assert len(graph.relations) == 250, len(graph.relations)
        assert len(graph.provenance) == 250, len(graph.provenance)
        print("PASS concept/relation writes batched at 200 items per transaction")

    async def test_store_concept_relations_batch_failure_propagates_and_retry_idempotent():
        concepts = [
            {"type": "CONCEPT", "text": f"Concept {i}", "_norm": f"concept {i}"}
            for i in range(450)
        ]
        relations = [
            {
                "type": "CAUSES",
                "origin": f"Concept {i}",
                "destination": f"Concept {(i + 1) % 450}",
                "text": f"rel {i}",
            }
            for i in range(450)
        ]
        payload = {"concepts": concepts, "relations": relations}

        clean = ConceptGraph()
        clean_handler = make_handler(FakeStore())
        await store_concepts(
            clean_handler, clean, payload, source="big.pdf",
            document_ids=("d1",), concept_gen="gen-1",
        )
        assert clean.transactions == [200, 200, 50, 200, 200, 50], clean.transactions

        graph = ConceptGraph()
        handler = make_handler(FakeStore())
        graph.fail_on_item = (2, 5)  # fail inside the second concept batch
        try:
            await store_concepts(
                handler, graph, payload, source="big.pdf",
                document_ids=("d1",), concept_gen="gen-1",
            )
            raise AssertionError("the batch failure did not propagate")
        except RuntimeError as exc:
            assert "item 5 of batch 2" in str(exc), exc
        assert graph.transactions == [200], graph.transactions  # batch 1 committed, batch 2 rolled back
        assert len(graph.entities) == 200, len(graph.entities)

        graph.fail_on_item = None
        graph.reset_counters()
        await store_concepts(
            handler, graph, payload, source="big.pdf",
            document_ids=("d1",), concept_gen="gen-1",
        )
        assert graph.transactions == [200, 200, 50, 200, 200, 50], graph.transactions
        assert graph.dump() == clean.dump(), "retry did not converge to the clean graph"
        print("PASS batch failure propagates and retry is idempotent (MERGE)")

    BASELINE_TESTS = [
        test_baseline_selected_text_and_prompt_on_multi_chunk_fixture,
        test_baseline_cutoff_includes_crossing_chunk_without_hardcoded_truncation,
        test_baseline_concept_store_final_graph,
        test_baseline_llm_error_mapping_unchanged,
        test_baseline_all_binary_source_done_with_empty_warning,
    ]
    NEW_BEHAVIOR_TESTS = [
        test_select_source_text_prefix_pages_with_finite_limits,
        test_select_source_text_prefix_matches_previous_selection_on_fixtures,
        test_llm_phase_uses_selector_no_get_source_points_no_vectors,
        test_llm_phase_all_binary_uses_bounded_count_pass,
        test_llm_phase_provenance_document_ids_include_all_source_points,
        test_llm_phase_all_binary_passes_all_document_ids,
        test_recompute_provenance_document_ids_include_all_source_points,
        test_concept_write_batch_size_constant,
        test_store_concept_relations_batches_concepts_and_relations,
        test_store_concept_relations_batch_failure_propagates_and_retry_idempotent,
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
        print(f"\ntest_llm_prefix_streaming: {len(tests) - failed}/{len(tests)} passed")
        return failed

    async def manual_qa():
        """Print the selected prefix, page read limits, transaction counts and graph equality."""
        old = os.environ.get("CAT_INGESTION_POINT_BATCH_SIZE")
        try:
            os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = "4"
            points = multi_chunk_points()
            store = seed_store(points)
            handler = make_handler(store)
            selected = await handler.select_source_text_prefix(DECLARATIVE, "a.pdf")
            expected_ids, expected_combined = reference_selection(points)
            print("MANUAL QA scenario A (multi-chunk fixture, CAT_INGESTION_POINT_BATCH_SIZE=4)")
            print(f"  selected_ids={[p.id for p in selected]}")
            print(f"  selected_ids_equal_reference={[p.id for p in selected] == expected_ids}")
            selected_text = "\n\n".join(p.payload["page_content"] for p in selected)
            print(f"  selected_text={selected_text!r}")
            print(f"  combined_text_equal_reference={selected_text == expected_combined}")
            print(f"  page_read_limits={[(limit, o, v) for limit, o, v, _m in store.page_reads]}")
            print(f"  all_reads_finite={all(limit is not None for limit, _o, _v, _m in store.page_reads)}")
            print(f"  all_reads_no_vectors={all(v is False for _l, _o, v, _m in store.page_reads)}")

            reset_llm()
            SpyStructuredLLM.behavior = product_behavior
            store2 = seed_store(points)
            handler2 = make_handler(store2)
            handler2._store_concept_relations = _noop_store
            with patch.object(graphrag_handler, "StructuredLLM", SpyStructuredLLM):
                outcome = await run_phase(handler2)
            print("MANUAL QA scenario B (LLM phase prompt)")
            print(f"  result={outcome}")
            print(f"  llm_calls={SpyStructuredLLM.calls}")
            print(
                "  stage1_prompt_ends_with_reference="
                f"{SpyStructuredLLM.prompts[0].endswith(expected_combined)}"
            )
            print(
                "  stage2_prompt_contains_reference="
                f"{expected_combined in SpyStructuredLLM.prompts[1]}"
            )
            print(f"  page_read_limits={[(limit, o, v) for limit, o, v, _m in store2.page_reads]}")

            graph = ConceptGraph()
            handler3 = make_handler(FakeStore())
            await store_concepts(handler3, graph, concept_fixture())
            print("MANUAL QA scenario C (concept writes)")
            print(f"  transactions={graph.transactions}")
            print(f"  max_items_per_transaction={max(graph.transactions)}")
            print(f"  final_graph_equal_expected={graph.dump() == expected_concept_dump()}")

            concepts = [
                {"type": "CONCEPT", "text": f"Concept {i}", "_norm": f"concept {i}"}
                for i in range(450)
            ]
            relations = [
                {
                    "type": "CAUSES",
                    "origin": f"Concept {i}",
                    "destination": f"Concept {(i + 1) % 450}",
                    "text": f"rel {i}",
                }
                for i in range(450)
            ]
            graph_big = ConceptGraph()
            handler4 = make_handler(FakeStore())
            await store_concepts(
                handler4, graph_big, {"concepts": concepts, "relations": relations},
                source="big.pdf", document_ids=("d1",), concept_gen="gen-1",
            )
            print("MANUAL QA scenario D (450 concepts + 450 relations)")
            print(f"  transactions={graph_big.transactions}")
            print(f"  transaction_count={len(graph_big.transactions)}")
            print(f"  max_items_per_transaction={max(graph_big.transactions)}")
            print(f"  entities={len(graph_big.entities)} relations={len(graph_big.relations)} provenance={len(graph_big.provenance)}")

            store_bin = seed_store(binary_only_points())
            handler_bin = make_handler(store_bin)
            reset_llm()
            with patch.object(graphrag_handler, "StructuredLLM", SpyStructuredLLM):
                outcome_bin = await run_phase(handler_bin, source="bin.pdf")
            print("MANUAL QA scenario E (all-binary source)")
            print(f"  result={outcome_bin}")
            print(f"  llm_calls={SpyStructuredLLM.calls}")
            print(f"  page_read_limits={[(limit, o, v) for limit, o, v, _m in store_bin.page_reads]}")

            reset_llm()
            SpyStructuredLLM.behavior = product_behavior
            store_prov = seed_store(points)
            handler_prov = make_handler(store_prov)
            captured_prov = []

            async def capture_store(tenant_id, relations, source=None, document_ids=None, concept_gen=None):
                captured_prov.append((source, list(document_ids or [])))

            handler_prov._store_concept_relations = capture_store
            with patch.object(graphrag_handler, "StructuredLLM", SpyStructuredLLM):
                outcome_prov = await run_phase(handler_prov)
            expected_ids, _ = reference_selection(points)
            all_ids = sorted(pid for pid, _c, _m in points)
            print("MANUAL QA scenario F (provenance document_ids vs LLM prefix)")
            print(f"  result={outcome_prov}")
            print(f"  prefix_count={len(expected_ids)}")
            print(f"  document_ids_count={len(captured_prov[0][1]) if captured_prov else 0}")
            print(f"  document_ids_equal_all_source={bool(captured_prov) and captured_prov[0][1] == all_ids}")
            print(f"  page_read_limits={[(limit, o, v) for limit, o, v, _m in store_prov.page_reads]}")

            reset_llm()
            SpyStructuredLLM.behavior = product_behavior
            points_r = multi_chunk_points() + [
                ("u1", "Sourceless prose one.", {"chunk_index": 0}),
                ("u2", "%PDF-1.5\n\x00 binary", {"chunk_index": 1}),
                ("u3", "Sourceless prose two.", {"chunk_index": 2}),
            ]
            store_r = seed_store(points_r)
            handler_r = make_handler(store_r)
            captured_r = []

            async def capture_store_r(tenant_id, relations, source=None, document_ids=None, concept_gen=None):
                captured_r.append((source, list(document_ids or [])))

            handler_r._store_concept_relations = capture_store_r

            async def fake_sources_r(collection_name, limit=None, offset=None):
                pairs = [("a.pdf", None)] if collection_name == DECLARATIVE else []
                skip = int(offset) if offset and str(offset).isdigit() else 0
                if limit is None:
                    return pairs[skip:], None
                page = pairs[skip:skip + limit]
                return page, (str(skip + len(page)) if len(page) == limit else None)

            async def fake_sourceless_chat_ids_r(collection_name):
                return [None] if collection_name == DECLARATIVE else []

            async def fake_sourceless_points_r(collection_name, chat_id=None, page_size=None):
                limit = page_size or 256
                rows = [
                    types.SimpleNamespace(
                        id=pid,
                        payload={"id": pid, "page_content": doc["content"],
                                 "metadata": dict(doc["metadata"])},
                        vector=None,
                    )
                    for pid, doc in sorted(store_r.docs.items())
                    if doc["collection"] == collection_name
                    and not doc["metadata"].get("source")
                    and doc["metadata"].get("chat_id") == chat_id
                ]
                for start in range(0, len(rows), limit):
                    yield rows[start:start + limit]

            handler_r.get_all_tenant_sources = fake_sources_r
            handler_r._sourceless_chat_ids = fake_sourceless_chat_ids_r
            handler_r._iter_sourceless_points = fake_sourceless_points_r
            with patch.object(graphrag_handler, "StructuredLLM", SpyStructuredLLM):
                await handler_r.recompute_concept_relations(
                    types.SimpleNamespace(large_language_model=object()), gen="gen-1"
                )
            by_source_r = {source: ids for source, ids in captured_r}
            print("MANUAL QA scenario G (recompute provenance document_ids)")
            print(f"  known_prefix_count={len(reference_selection(points)[0])}")
            print(f"  known_document_ids_count={len(by_source_r.get('a.pdf', []))}")
            print(f"  unknown_document_ids_count={len(by_source_r.get('unknown', []))}")
            print(
                "  known_document_ids_equal_all_source="
                f"{by_source_r.get('a.pdf') == sorted(pid for pid, _c, m in points_r if m.get('source') == 'a.pdf')}"
            )
            print(
                "  unknown_document_ids_equal_all_source="
                f"{by_source_r.get('unknown') == sorted(pid for pid, _c, m in points_r if not m.get('source'))}"
            )

            reset_llm()
            SpyStructuredLLM.behavior = product_behavior
            store_bin2 = seed_store(binary_only_points())
            handler_bin2 = make_handler(store_bin2)
            captured_bin = {}

            async def spy_extract_bin(source, stored_points, stray_cat=None, gen=None, llm=None,
                                      stored_count=None, document_ids=None, collection_name=None,
                                      chat_id=None):
                captured_bin["document_ids"] = list(document_ids or [])
                return await original_extract_bin(
                    source, stored_points, stray_cat=stray_cat, gen=gen, llm=llm,
                    stored_count=stored_count, document_ids=document_ids,
                    collection_name=collection_name, chat_id=chat_id,
                )

            original_extract_bin = handler_bin2._extract_concept_relations
            handler_bin2._extract_concept_relations = spy_extract_bin
            with patch.object(graphrag_handler, "StructuredLLM", SpyStructuredLLM):
                outcome_bin2 = await run_phase(handler_bin2, source="bin.pdf")
            print("MANUAL QA scenario H (all-binary provenance document_ids)")
            print(f"  result={outcome_bin2}")
            print(f"  document_ids={captured_bin.get('document_ids')}")
            print(f"  document_ids_count={len(captured_bin.get('document_ids', []))}")
        finally:
            if old is None:
                os.environ.pop("CAT_INGESTION_POINT_BATCH_SIZE", None)
            else:
                os.environ["CAT_INGESTION_POINT_BATCH_SIZE"] = old

    async def adversarial():
        """Probe malformed input, stale state and misleading success output."""
        print("ADVERSARIAL malformed input: all binary/card chunks")
        store = seed_store(binary_only_points())
        handler = make_handler(store)
        reset_llm()
        with patch.object(graphrag_handler, "StructuredLLM", SpyStructuredLLM):
            outcome = await run_phase(handler, source="bin.pdf")
        print(f"  result={outcome}")
        print(f"  llm_calls={SpyStructuredLLM.calls}")

        print("ADVERSARIAL malformed input: invalid LLM output")
        reset_llm()
        SpyStructuredLLM.behavior = lambda: (_ for _ in ()).throw(
            StructuredLLMError("unparsable", "not json at all")
        )
        handler_inv = make_handler(seed_store(multi_chunk_points()))
        handler_inv._store_concept_relations = _noop_store
        with patch.object(graphrag_handler, "StructuredLLM", SpyStructuredLLM):
            first = await run_phase(handler_inv)
            second = await run_phase(handler_inv)
        print(f"  first={first}")
        print(f"  second={second}")

        print("ADVERSARIAL malformed input: valid empty LLM output")
        reset_llm()
        SpyStructuredLLM.behavior = lambda: _LLMResult(
            {"concepts": [], "relations": []}, '{"concepts": [], "relations": []}'
        )
        handler_empty = make_handler(seed_store(multi_chunk_points()))
        handler_empty._store_concept_relations = _noop_store
        with patch.object(graphrag_handler, "StructuredLLM", SpyStructuredLLM):
            empty = await run_phase(handler_empty)
        print(f"  result={empty}")

        print("ADVERSARIAL stale state: retry after batch failure")
        concepts = [
            {"type": "CONCEPT", "text": f"Concept {i}", "_norm": f"concept {i}"}
            for i in range(450)
        ]
        relations = [
            {
                "type": "CAUSES",
                "origin": f"Concept {i}",
                "destination": f"Concept {(i + 1) % 450}",
                "text": f"rel {i}",
            }
            for i in range(450)
        ]
        payload = {"concepts": concepts, "relations": relations}
        clean = ConceptGraph()
        await store_concepts(make_handler(FakeStore()), clean, payload, source="big.pdf",
                             document_ids=("d1",), concept_gen="gen-1")
        graph = ConceptGraph()
        handler_f = make_handler(FakeStore())
        graph.fail_on_transaction = 2
        try:
            await store_concepts(handler_f, graph, payload, source="big.pdf",
                                 document_ids=("d1",), concept_gen="gen-1")
            print("  first_attempt=unexpected-success")
        except RuntimeError as exc:
            print(f"  first_attempt=error:{exc}")
        graph.fail_on_transaction = None
        graph.reset_counters()
        await store_concepts(handler_f, graph, payload, source="big.pdf",
                             document_ids=("d1",), concept_gen="gen-1")
        print(f"  retry_transactions={graph.transactions}")
        print(f"  retry_graph_equal_clean={graph.dump() == clean.dump()}")

        print("ADVERSARIAL stale state: idempotent re-run (MERGE)")
        graph_i = ConceptGraph()
        handler_i = make_handler(FakeStore())
        await store_concepts(handler_i, graph_i, concept_fixture())
        first_dump = graph_i.dump()
        await store_concepts(handler_i, graph_i, concept_fixture())
        print(f"  rerun_graph_equal={graph_i.dump() == first_dump}")
        print(f"  entities={len(graph_i.entities)} relations={len(graph_i.relations)} provenance={len(graph_i.provenance)}")

        print("ADVERSARIAL misleading success output: actual outputs")
        print(f"  empty_extraction_is_done_with_warning={empty['status'] == 'done' and bool(empty.get('warnings'))}")
        print(f"  invalid_output_is_not_done={first['status'] != 'done' and second['status'] != 'done'}")
        print("ADVERSARIAL long-running: none (no long-running operation in this todo)")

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
