"""Deterministic extraction batch planning and settings-driven selector budget (Todo 2).

Pins the Todo 2 contract of the llm-concept-relation-batching plan:

- ``_plan_extraction_batches`` splits ordered extraction points deterministically
  into stable 0-based batches with ``text`` and ``point_refs`` preserving point
  id + chunk/page metadata;
- greedy windows include the crossing chunk and treat an oversized single point
  as its own batch;
- overlap seeds a new batch with trailing points from the previous batch within
  the overlap budget, never duplicates a point within a batch and always makes
  forward progress;
- max-batches truncation returns only budgeted batches, sets ``truncated`` and
  logs a warning with source/point/char counts;
- empty/blank points and one-chunk sources behave deterministically;
- ``select_source_text_prefix`` / ``_select_text_prefix_from_pages`` default to
  the settings-driven budget ``batch_chars * max_batches`` while an explicit
  ``max_chars`` still overrides it;
- ``_extract_concept_relations`` uses the planner (no hardcoded 12k loop or
  truncation), dedupes overlap points by id/arrival and preserves the
  empty/blank/all-filtered paths.

Standalone script (plugin rules): the host imports every ``.py`` under the
plugin folder, so the ENTIRE body lives inside ``if __name__ == "__main__":``
and importing this file executes zero code. Run it as a plain script from the
host checkout:

    cd ../grinning-cat-core
    .venv/bin/python /path/to/cat-graphrag/tests/test_batch_planning.py
"""


if __name__ == "__main__":
    import asyncio
    import importlib
    import importlib.util
    import os
    import sys
    import traceback
    import types
    from unittest.mock import patch

    TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
    REPO_ROOT = os.path.dirname(TESTS_DIR)

    def _load_kg_harness():
        """Reuse the import-safe stub set from the sibling standalone test."""
        path = os.path.join(TESTS_DIR, "test_kg_master_switch.py")
        spec = importlib.util.spec_from_file_location("_kg_stub_harness_batchplan", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module._install_stubs()
        return module

    _load_kg_harness()

    _pkg = types.ModuleType("catgraphrag_batchplantest")
    _pkg.__path__ = [REPO_ROOT]
    sys.modules["catgraphrag_batchplantest"] = _pkg
    graphrag_handler = importlib.import_module("catgraphrag_batchplantest.graphrag_handler")
    from cat.services.memory.models import VectorMemoryType

    DECLARATIVE = str(VectorMemoryType.DECLARATIVE)
    AGENT = "agent_batchplan"

    class LogRecorder:
        def __init__(self):
            self.warnings = []

        def info(self, *args, **kwargs):
            pass

        def debug(self, *args, **kwargs):
            pass

        def warning(self, message, *args, **kwargs):
            self.warnings.append(str(message))

        def error(self, *args, **kwargs):
            pass

    def make_handler(**overrides):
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
        return handler

    def make_point(pid, content, metadata=None):
        return types.SimpleNamespace(
            id=pid,
            payload={"id": pid, "page_content": content, "metadata": dict(metadata or {})},
            vector=None,
        )

    def make_iter_source_points(points):
        async def iter_source_points(
            collection_name, source, chat_id=None, with_vectors=True, page_size=None
        ):
            yield [
                types.SimpleNamespace(
                    id=pid,
                    payload={"id": pid, "page_content": content, "metadata": dict(metadata)},
                    vector=None,
                )
                for pid, content, metadata in points
            ]

        return iter_source_points

    async def test_planner_deterministic_split_stable_indexes_and_metadata():
        handler = make_handler(
            concept_extraction_batch_chars=100,
            concept_extraction_max_batches=10,
            concept_extraction_batch_overlap_chars=0,
        )
        points = [
            make_point("p0", "a" * 40, {"start_index": 0, "chunk_index": 0, "page": 1, "source": "s.pdf"}),
            make_point("p1", "b" * 40, {"start_index": 40, "chunk_index": 1, "page": 1, "source": "s.pdf"}),
            make_point("p2", "c" * 40, {"start_index": 80, "chunk_index": 2, "page": 2, "source": "s.pdf"}),
            make_point("p3", "d" * 40, {"start_index": 120, "chunk_index": 3, "page": 2, "source": "s.pdf"}),
            make_point("p4", "e" * 40, {"start_index": 160, "chunk_index": 4, "page": 3, "source": "s.pdf"}),
        ]
        plan = handler._plan_extraction_batches(points, source="s.pdf")
        assert plan["truncated"] is False
        assert plan["total_points"] == 5 and plan["planned_points"] == 5
        assert plan["total_chars"] == 200 and plan["planned_chars"] == 200
        assert [b["batch_index"] for b in plan["batches"]] == [0, 1]
        assert [r["id"] for r in plan["batches"][0]["point_refs"]] == ["p0", "p1", "p2"]
        assert [r["id"] for r in plan["batches"][1]["point_refs"]] == ["p3", "p4"]
        assert plan["batches"][0]["text"] == "\n\n".join(["a" * 40, "b" * 40, "c" * 40])
        assert plan["batches"][1]["text"] == "\n\n".join(["d" * 40, "e" * 40])
        ref = plan["batches"][0]["point_refs"][2]
        assert ref["id"] == "p2"
        assert ref["metadata"] == {
            "start_index": 80, "chunk_index": 2, "page": 2, "source": "s.pdf"
        }
        assert ref["content_len"] == 40
        assert ref["start_index"] == 80
        assert ref["chunk_index"] == 2
        assert ref["page"] == 2
        assert ref["arrival_index"] == 2
        assert handler._plan_extraction_batches(points, source="s.pdf") == plan
        print("PASS planner deterministic split, stable indexes and metadata")

    async def test_planner_crossing_chunk_and_oversized_single_point():
        handler = make_handler(
            concept_extraction_batch_chars=100,
            concept_extraction_max_batches=10,
            concept_extraction_batch_overlap_chars=0,
        )
        points = [
            make_point("p0", "a" * 60),
            make_point("p1", "b" * 60),
            make_point("p2", "c" * 250),
            make_point("p3", "d" * 30),
            make_point("p4", "e" * 30),
        ]
        plan = handler._plan_extraction_batches(points)
        assert [[r["id"] for r in b["point_refs"]] for b in plan["batches"]] == [
            ["p0", "p1"], ["p2"], ["p3", "p4"]
        ]
        assert plan["batches"][0]["text"] == "a" * 60 + "\n\n" + "b" * 60
        assert plan["batches"][1]["text"] == "c" * 250
        assert plan["truncated"] is False

        # Exact boundary: 50 + 50 == 100 does not close; the next point crosses and closes.
        boundary = [
            make_point("q0", "x" * 50),
            make_point("q1", "y" * 50),
            make_point("q2", "z" * 50),
        ]
        plan_boundary = handler._plan_extraction_batches(boundary)
        assert [[r["id"] for r in b["point_refs"]] for b in plan_boundary["batches"]] == [
            ["q0", "q1", "q2"]
        ]
        print("PASS planner crossing-chunk inclusion and oversized single point")

    async def test_planner_overlap_seeds_trailing_points_and_makes_progress():
        handler = make_handler(
            concept_extraction_batch_chars=100,
            concept_extraction_max_batches=10,
            concept_extraction_batch_overlap_chars=50,
        )
        points = [
            make_point(f"p{i}", chr(ord("a") + i) * 40, {"chunk_index": i})
            for i in range(5)
        ]
        plan = handler._plan_extraction_batches(points)
        assert [[r["id"] for r in b["point_refs"]] for b in plan["batches"]] == [
            ["p0", "p1", "p2"], ["p2", "p3", "p4"]
        ]
        for batch in plan["batches"]:
            ids = [r["id"] for r in batch["point_refs"]]
            assert len(ids) == len(set(ids)), ids
        assert plan["batches"][1]["point_refs"][0]["id"] == "p2"
        assert plan["batches"][1]["point_refs"][0]["chunk_index"] == 2
        assert plan["batches"][1]["text"].startswith("c" * 40 + "\n\n")

        # Overlap >= batch_chars: the whole previous batch is seeded, but at least
        # one new point advances (forward progress) and no point repeats in a batch.
        wide = make_handler(
            concept_extraction_batch_chars=100,
            concept_extraction_max_batches=10,
            concept_extraction_batch_overlap_chars=500,
        )
        points4 = [
            make_point(f"q{i}", chr(ord("a") + i) * 40, {"chunk_index": i})
            for i in range(4)
        ]
        plan4 = wide._plan_extraction_batches(points4)
        assert [[r["id"] for r in b["point_refs"]] for b in plan4["batches"]] == [
            ["q0", "q1", "q2"], ["q0", "q1", "q2", "q3"]
        ]
        for batch in plan4["batches"]:
            ids = [r["id"] for r in batch["point_refs"]]
            assert len(ids) == len(set(ids)), ids
        assert plan4["truncated"] is False

        # Overlap 0: no trailing seed.
        no_overlap = make_handler(
            concept_extraction_batch_chars=100,
            concept_extraction_max_batches=10,
            concept_extraction_batch_overlap_chars=0,
        )
        plan0 = no_overlap._plan_extraction_batches(points)
        assert [[r["id"] for r in b["point_refs"]] for b in plan0["batches"]] == [
            ["p0", "p1", "p2"], ["p3", "p4"]
        ]
        print("PASS planner overlap seeds trailing points and makes forward progress")

    async def test_planner_max_batches_truncation_and_warning():
        handler = make_handler(
            concept_extraction_batch_chars=100,
            concept_extraction_max_batches=2,
            concept_extraction_batch_overlap_chars=0,
        )
        points = [
            make_point(f"p{i}", chr(ord("a") + i) * 40, {"chunk_index": i})
            for i in range(10)
        ]
        recorder = LogRecorder()
        with patch.object(graphrag_handler, "log", recorder):
            plan = handler._plan_extraction_batches(points, source="big.pdf")
        assert plan["truncated"] is True
        assert len(plan["batches"]) == 2
        assert [b["batch_index"] for b in plan["batches"]] == [0, 1]
        assert [[r["id"] for r in b["point_refs"]] for b in plan["batches"]] == [
            ["p0", "p1", "p2"], ["p3", "p4", "p5"]
        ]
        assert plan["total_points"] == 10 and plan["planned_points"] == 6
        assert plan["total_chars"] == 400 and plan["planned_chars"] == 240
        assert len(recorder.warnings) == 1, recorder.warnings
        warning = recorder.warnings[0]
        assert "big.pdf" in warning and "6/10" in warning and "240/400" in warning, warning

        # Exact budget with no remaining points is not truncated and logs no warning.
        exact = [make_point(f"e{i}", "x" * 40, {"chunk_index": i}) for i in range(6)]
        recorder2 = LogRecorder()
        with patch.object(graphrag_handler, "log", recorder2):
            plan_exact = handler._plan_extraction_batches(exact, source="exact.pdf")
        assert plan_exact["truncated"] is False
        assert len(plan_exact["batches"]) == 2
        assert recorder2.warnings == [], recorder2.warnings
        print("PASS planner max-batches truncation and warning")

    async def test_planner_empty_blank_and_one_chunk():
        handler = make_handler(
            concept_extraction_batch_chars=100,
            concept_extraction_max_batches=4,
            concept_extraction_batch_overlap_chars=0,
        )
        empty = handler._plan_extraction_batches([])
        assert empty["batches"] == [] and empty["truncated"] is False
        assert empty["total_points"] == 0 and empty["total_chars"] == 0

        blanks = [make_point("b0", ""), make_point("b1", "   \n\t ")]
        blank_plan = handler._plan_extraction_batches(blanks)
        assert blank_plan["batches"] == [] and blank_plan["truncated"] is False
        assert blank_plan["total_points"] == 0

        mixed = [
            make_point("blank", "  "),
            make_point("one", "Hello world", {"chunk_index": 0, "page": 4}),
        ]
        mixed_plan = handler._plan_extraction_batches(mixed)
        assert len(mixed_plan["batches"]) == 1
        batch = mixed_plan["batches"][0]
        assert batch["batch_index"] == 0
        assert batch["text"] == "Hello world"
        assert [r["id"] for r in batch["point_refs"]] == ["one"]
        assert batch["point_refs"][0]["arrival_index"] == 1
        assert batch["point_refs"][0]["page"] == 4
        assert mixed_plan["truncated"] is False

        one = handler._plan_extraction_batches(
            [make_point("solo", "Only chunk", {"chunk_index": 0})]
        )
        assert len(one["batches"]) == 1
        assert one["batches"][0]["text"] == "Only chunk"
        assert one["batches"][0]["point_refs"][0]["id"] == "solo"
        print("PASS planner empty/blank points and one-chunk source")

    async def test_selector_budget_from_settings_and_explicit_override():
        handler = make_handler(
            concept_extraction_batch_chars=250,
            concept_extraction_max_batches=2,
            concept_extraction_batch_overlap_chars=0,
        )
        assert handler._extraction_text_budget_chars() == 500
        points = [
            (f"p{i}", f"{i:02d}" + "x" * 98, {"source": "s.pdf", "chunk_index": i})
            for i in range(10)
        ]
        handler.iter_source_points = make_iter_source_points(points)
        selected = await handler.select_source_text_prefix(DECLARATIVE, "s.pdf")
        assert [p.id for p in selected] == ["p0", "p1", "p2", "p3", "p4", "p5"], [
            p.id for p in selected
        ]
        explicit = await handler.select_source_text_prefix(DECLARATIVE, "s.pdf", max_chars=200)
        assert [p.id for p in explicit] == ["p0", "p1", "p2"], [p.id for p in explicit]

        def pages_factory():
            async def gen():
                yield [
                    types.SimpleNamespace(
                        id=pid,
                        payload={"id": pid, "page_content": content, "metadata": dict(metadata)},
                        vector=None,
                    )
                    for pid, content, metadata in points
                ]

            return gen()

        paged = await handler._select_text_prefix_from_pages(pages_factory)
        assert [p.id for p in paged] == ["p0", "p1", "p2", "p3", "p4", "p5"], [
            p.id for p in paged
        ]
        paged_explicit = await handler._select_text_prefix_from_pages(
            pages_factory, max_chars=200
        )
        assert [p.id for p in paged_explicit] == ["p0", "p1", "p2"], [
            p.id for p in paged_explicit
        ]
        print("PASS selector budget from settings and explicit override")

    async def test_phase_selector_uses_settings_budget():
        handler = make_handler(
            concept_extraction_batch_chars=250,
            concept_extraction_max_batches=2,
            concept_extraction_batch_overlap_chars=0,
        )
        points = [
            (f"p{i}", f"{i:02d}" + "x" * 98, {"source": "s.pdf", "chunk_index": i})
            for i in range(10)
        ]
        handler.iter_source_points = make_iter_source_points(points)

        async def purge(*args, **kwargs):
            return 0

        handler.purge_source_graph_artifacts = purge
        captured = {}

        async def fake_extract(
            source, stored_points, stray_cat=None, gen=None, llm=None,
            stored_count=None, document_ids=None, collection_name=None,
            chat_id=None,
        ):
            captured["ids"] = [p.id for p in stored_points]
            return {"status": "done", "processed": 0}

        handler._extract_concept_relations = fake_extract
        outcome = await handler.run_llm_extraction_phase(
            "s.pdf", DECLARATIVE, None, types.SimpleNamespace(large_language_model=object())
        )
        assert outcome == {"status": "done", "processed": 0}, outcome
        assert captured["ids"] == ["p0", "p1", "p2", "p3", "p4", "p5"], captured
        print("PASS phase selector uses settings-driven budget")

    async def test_phase_selector_logs_budget_cap_warning():
        handler = make_handler(
            concept_extraction_batch_chars=250,
            concept_extraction_max_batches=2,
            concept_extraction_batch_overlap_chars=0,
        )
        points = [
            (f"p{i}", f"{i:02d}" + "x" * 98, {"source": "s.pdf", "chunk_index": i})
            for i in range(10)
        ]
        handler.iter_source_points = make_iter_source_points(points)

        async def purge(*args, **kwargs):
            return 0

        handler.purge_source_graph_artifacts = purge

        async def fake_extract(
            source, stored_points, stray_cat=None, gen=None, llm=None,
            stored_count=None, document_ids=None, collection_name=None,
            chat_id=None,
        ):
            return {"status": "done", "processed": 0}

        handler._extract_concept_relations = fake_extract
        recorder = LogRecorder()
        with patch.object(graphrag_handler, "log", recorder):
            outcome = await handler.run_llm_extraction_phase(
                "s.pdf", DECLARATIVE, None, types.SimpleNamespace(large_language_model=object())
            )
        assert outcome == {"status": "done", "processed": 0}, outcome
        assert any(
            "Extraction text selection for 's.pdf' capped at 500 char(s): "
            "selected 6/10 point(s), 600/1000 char(s)" in warning
            for warning in recorder.warnings
        ), recorder.warnings
        print("PASS phase selector logs budget cap warning with source/points/chars")

    async def test_extract_concept_relations_uses_planner_and_no_hardcoded_12k():
        # Settings budget > 12k: 5 x 4000-char points must all reach the LLM (no 12k truncation).
        handler = make_handler(
            concept_extraction_batch_chars=5000,
            concept_extraction_max_batches=4,
            concept_extraction_batch_overlap_chars=0,
        )
        points = [
            make_point(f"p{i}", f"{i}" + "x" * 3999, {"source": "big.pdf", "chunk_index": i})
            for i in range(5)
        ]
        captured_texts = []

        async def fake_concepts(text, **kwargs):
            captured_texts.append(text)
            return {
                "status": "done",
                "concepts": [{"type": "CONCEPT", "text": "X"}],
                "relations": [],
            }

        async def fake_relations(concepts, batches, **kwargs):
            return {
                "status": "done",
                "concepts": [],
                "relations": [],
                "processed": 0,
            }

        async def fake_store(*args, **kwargs):
            return None

        handler._llm_extract_concepts_batch = fake_concepts
        handler._extract_relations_in_groups = fake_relations
        handler._store_concept_relations = fake_store
        outcome = await handler._extract_concept_relations("big.pdf", points, llm=object())
        assert outcome["status"] == "done", outcome
        expected = "\n\n".join(p.payload["page_content"] for p in points)
        joined = "\n\n".join(captured_texts)
        assert joined == expected
        assert len(joined) == 5 * 4000 + 4 * 2
        assert " [truncated]" not in joined
        assert all(p.payload["page_content"] in joined for p in points)

        # Settings-driven max-batches truncation: only planned batches reach the LLM and a warning is logged.
        small = make_handler(
            concept_extraction_batch_chars=100,
            concept_extraction_max_batches=2,
            concept_extraction_batch_overlap_chars=0,
        )
        small_points = [
            make_point(f"q{i}", chr(ord("a") + i) * 40, {"source": "small.pdf", "chunk_index": i})
            for i in range(10)
        ]
        captured_small_texts = []

        async def fake_concepts_small(text, **kwargs):
            captured_small_texts.append(text)
            return {
                "status": "done",
                "concepts": [{"type": "CONCEPT", "text": "X"}],
                "relations": [],
            }

        small._llm_extract_concepts_batch = fake_concepts_small
        small._extract_relations_in_groups = fake_relations
        small._store_concept_relations = fake_store
        recorder = LogRecorder()
        with patch.object(graphrag_handler, "log", recorder):
            outcome_small = await small._extract_concept_relations(
                "small.pdf", small_points, llm=object()
            )
        assert outcome_small["status"] == "done", outcome_small
        expected_small = "\n\n".join(p.payload["page_content"] for p in small_points[:6])
        joined_small = "\n\n".join(captured_small_texts)
        assert joined_small == expected_small
        assert "g" * 40 not in joined_small
        assert any(
            "small.pdf" in w and "6/10" in w and "240/400" in w for w in recorder.warnings
        ), recorder.warnings
        print("PASS _extract_concept_relations uses planner and no hardcoded 12k")

    async def test_extract_concept_relations_overlap_batches_and_global_dedupe():
        handler = make_handler(
            concept_extraction_batch_chars=100,
            concept_extraction_max_batches=10,
            concept_extraction_batch_overlap_chars=50,
        )
        points = [
            make_point(f"p{i}", chr(ord("a") + i) * 40, {"source": "s.pdf", "chunk_index": i})
            for i in range(5)
        ]
        captured_texts = []
        stored = []

        async def fake_concepts(text, **kwargs):
            captured_texts.append(text)
            return {
                "status": "done",
                "concepts": [{"type": "CONCEPT", "text": "X"}],
                "relations": [],
            }

        async def fake_relations(concepts, batches, **kwargs):
            return {
                "status": "done",
                "concepts": [],
                "relations": [],
                "processed": 0,
            }

        async def fake_store(tenant_id, relations, **kwargs):
            stored.append(relations)

        handler._llm_extract_concepts_batch = fake_concepts
        handler._extract_relations_in_groups = fake_relations
        handler._store_concept_relations = fake_store
        outcome = await handler._extract_concept_relations("s.pdf", points, llm=object())
        assert outcome["status"] == "done", outcome
        # The planner emits two overlapping batches; each batch is extracted
        # separately and the global concept merge dedupes the repeated concept.
        assert captured_texts == [
            "\n\n".join(p.payload["page_content"] for p in points[:3]),
            "\n\n".join(p.payload["page_content"] for p in points[2:]),
        ], captured_texts
        assert captured_texts[0].count("c" * 40) == 1
        assert captured_texts[1].count("c" * 40) == 1
        assert len(stored) == 1 and [c["text"] for c in stored[0]["concepts"]] == ["X"], stored

        # id-less points are planned by arrival index the same way.
        idless = [
            types.SimpleNamespace(
                id=None,
                payload={
                    "id": None,
                    "page_content": chr(ord("a") + i) * 40,
                    "metadata": {"chunk_index": i},
                },
                vector=None,
            )
            for i in range(5)
        ]
        captured_idless = []

        async def fake_concepts_idless(text, **kwargs):
            captured_idless.append(text)
            return {
                "status": "done",
                "concepts": [{"type": "CONCEPT", "text": "X"}],
                "relations": [],
            }

        handler._llm_extract_concepts_batch = fake_concepts_idless
        outcome_idless = await handler._extract_concept_relations(
            "idless.pdf", idless, llm=object()
        )
        assert outcome_idless["status"] == "done", outcome_idless
        assert captured_idless == [
            "\n\n".join(p.payload["page_content"] for p in idless[:3]),
            "\n\n".join(p.payload["page_content"] for p in idless[2:]),
        ], captured_idless
        print("PASS _extract_concept_relations overlap batches and global dedupe")

    async def test_extract_concept_relations_empty_blank_and_filtered_paths_unchanged():
        handler = make_handler()
        called = []

        async def fake_llm(*args, **kwargs):
            called.append(True)
            return {"status": "done", "concepts": [], "relations": []}

        handler._llm_extract_relations = fake_llm

        empty = await handler._extract_concept_relations("empty.pdf", [], llm=object())
        assert empty == {"status": "done", "processed": 0}, empty

        blank = await handler._extract_concept_relations(
            "blank.pdf", [make_point("b", "   \n\t ")], llm=object()
        )
        assert blank["status"] == "done" and blank["processed"] == 0, blank
        assert blank["warnings"][0]["code"] == "empty-extraction", blank
        assert blank["warnings"][0]["message"] == "no usable text in 1 point(s) for 'blank.pdf'", blank

        filtered = await handler._extract_concept_relations(
            "filtered.pdf",
            [
                make_point("img", "[Image] scan.pdf", {"image": True}),
                make_point("bin", "%PDF-1.5\n\x00 binary"),
                make_point("card", "# CATALOGUE CARD\nCARD BODY"),
            ],
            llm=object(),
        )
        assert filtered["status"] == "done" and filtered["processed"] == 0, filtered
        assert filtered["warnings"][0]["code"] == "empty-extraction", filtered
        assert (
            filtered["warnings"][0]["message"]
            == "no usable text in 3 point(s) for 'filtered.pdf'"
        ), filtered
        assert called == [], called
        print("PASS _extract_concept_relations empty/blank/filtered paths unchanged")

    TESTS = [
        test_planner_deterministic_split_stable_indexes_and_metadata,
        test_planner_crossing_chunk_and_oversized_single_point,
        test_planner_overlap_seeds_trailing_points_and_makes_progress,
        test_planner_max_batches_truncation_and_warning,
        test_planner_empty_blank_and_one_chunk,
        test_selector_budget_from_settings_and_explicit_override,
        test_phase_selector_uses_settings_budget,
        test_phase_selector_logs_budget_cap_warning,
        test_extract_concept_relations_uses_planner_and_no_hardcoded_12k,
        test_extract_concept_relations_overlap_batches_and_global_dedupe,
        test_extract_concept_relations_empty_blank_and_filtered_paths_unchanged,
    ]

    failed = 0
    for test in TESTS:
        try:
            asyncio.run(test())
        except Exception as exc:  # noqa: BLE001 - report every failure
            failed += 1
            traceback.print_exc()
            print(f"FAIL {test.__name__}: {exc}")
    print(f"\ntest_batch_planning: {len(TESTS) - failed}/{len(TESTS)} passed")
    raise SystemExit(1 if failed else 0)
