"""Stage 2 relation groups over all global concepts, merge and final store (Todo 6).

Pins the Todo 6 contract of the llm-concept-relation-batching plan:

- ``_plan_relation_groups`` builds deterministic sliding groups of
  ``concept_relation_group_concepts`` with
  ``concept_relation_group_overlap`` over the global concepts in importance
  order, covering every concept when the required groups fit within
  ``concept_relation_max_calls``; when they exceed it, the first/top-importance
  groups are selected, a warning reports selected/total groups and the
  uncovered concept count, and metadata records the truncation;
- ``_select_relation_text_snippets`` prefers batches mentioning group concepts
  (case-insensitive), fills in batch order, caps the joined snippets at
  ``concept_relation_text_chars`` and returns snippets suitable for the
  splitter;
- ``_llm_extract_relations_group`` renders
  ``RELATION_GROUP_EXTRACTION_TEMPLATE`` with ``.replace()``, uses
  ``_build_llm_output_model("relations")`` and the shared structured-call
  fallbacks, applies native/lenient parsing, dropped-item rules, the
  per-call relation cap in importance order with a warning, and returns
  ``length_limit`` for provider length limits;
- ``_extract_relations_in_groups`` processes groups sequentially, reuses
  ``_run_extraction_batch_with_split`` with a relations-only ``extract_fn``,
  merges/dedupes relations against the global concepts and propagates
  ``not_ready``/``error`` without storing;
- ``_merge_relations`` normalizes endpoints with ``_normalize_entity_name``,
  maps them to the canonical global concept text/type, drops and counts
  unknown endpoints before the store (no fallback ``CONCEPT`` node), dedupes
  by normalized ``(origin, destination, type)`` preserving first/importance
  order, and sets ``_norm_origin``/``_norm_destination`` to canonical casefold
  text for ``_store_concept_relations``;
- ``_extract_concept_relations`` runs the default two-stage pipeline
  (concepts per batch -> relations over all global concepts -> merge -> store
  once), runs a custom prompt one-stage per planned batch with the same
  normalization and no injected item caps, preserves the empty/blank/filtered
  paths and empty-extraction warning, and returns a truthful ``error`` outcome
  when the store raises so a retry calls the store again.

Standalone script (plugin rules): the host imports every ``.py`` under the
plugin folder, so the ENTIRE body lives inside ``if __name__ == "__main__":``
and importing this file executes zero code. Run it as a plain script from the
host checkout:

    cd ../grinning-cat-core
    .venv/bin/python /path/to/cat-graphrag/tests/test_relation_group_stage.py
"""


if __name__ == "__main__":
    import os

    # the real core refuses to load without these secrets: test-only values, never a running Cat's
    os.environ.setdefault("CAT_CRYPTO_KEY", "test_only_crypto_key_0123456789abcdef")
    os.environ.setdefault("CAT_CRYPTO_SALT", "test_only_crypto_salt_0123456789")
    os.environ.setdefault("CAT_JWT_SECRET", "test_only_jwt_secret_0123456789_abcdefghij")

    import asyncio
    import importlib
    import json
    import sys
    import traceback
    import types
    from pathlib import Path
    from typing import Any
    from unittest.mock import patch

    PLUGIN_DIR = Path(__file__).resolve().parent.parent
    PACKAGE = "_mygraph_relation_group_stage"

    def _load_handler_module():
        module = sys.modules.get(PACKAGE)
        if module is None:
            package = types.ModuleType(PACKAGE)
            package.__path__ = [str(PLUGIN_DIR)]
            sys.modules[PACKAGE] = package
        return importlib.import_module(PACKAGE + ".graphrag_handler")

    class LogRecorder:
        def __init__(self):
            self.warnings = []
            self.errors = []
            self.infos = []

        def info(self, message, *args, **kwargs):
            self.infos.append(str(message))

        def debug(self, *args, **kwargs):
            pass

        def warning(self, message, *args, **kwargs):
            self.warnings.append(str(message))

        def error(self, message, *args, **kwargs):
            self.errors.append(str(message))

    class FakeResult:
        def __init__(self, model, text):
            self.model = model
            self.text = text

    class FakeLLM:
        """ChatOpenAI-like LLM recording the per-call structured kwargs."""

        streaming = True
        extra_body = None
        reasoning = None
        model_fields = {"extra_body": None, "reasoning": None}
        openai_api_base = "https://openrouter.ai/api/v1"

        def with_structured_output(self, output_model, **kwargs):
            return self

        def bind(self, **kwargs):
            return self

    class FakeStructuredLLM:
        behavior: Any = None
        calls = 0
        prompts = []
        output_models = []
        views = []

        async def run(self, prompt, llm, output_model):
            type(self).calls += 1
            type(self).prompts.append(prompt)
            type(self).output_models.append(output_model)
            type(self).views.append(llm)
            return type(self).behavior(prompt, llm, output_model)

    def reset_fake():
        FakeStructuredLLM.behavior = None
        FakeStructuredLLM.calls = 0
        FakeStructuredLLM.prompts = []
        FakeStructuredLLM.output_models = []
        FakeStructuredLLM.views = []

    def _make_handler(**overrides):
        handler_mod = _load_handler_module()
        kwargs = dict(
            neo4j_uri="bolt://fake",
            neo4j_user="u",
            neo4j_password="p",
            enable_entity_extraction=True,
            enable_concept_relations=True,
            concept_definitions="ALPHA: first\nBETA: second",
            relation_definitions="LINKS: connects\nCAUSES: causes",
        )
        kwargs.update(overrides)
        handler = handler_mod.GraphRAGHandler(**kwargs)
        handler.agent_id = "agent_relation_group"
        return handler

    def make_point(pid, content, metadata=None):
        return types.SimpleNamespace(
            id=pid,
            payload={
                "id": pid,
                "page_content": content,
                "metadata": dict(metadata or {}),
            },
            vector=None,
        )

    def make_batches(handler, points):
        plan = handler._plan_extraction_batches(points, source="src.pdf")
        return plan["batches"]

    def _concept(text, ctype="ALPHA"):
        return {"type": ctype, "text": text, "_norm": text.casefold()}

    def _relation(origin, destination, rtype="LINKS", text="rel"):
        return {
            "type": rtype,
            "origin": origin,
            "destination": destination,
            "text": text,
        }

    def _fake_result(product):
        return FakeResult(product, json.dumps(product))

    # ------------------------------------------------------------------
    # Relation group planner
    # ------------------------------------------------------------------

    def test_plan_relation_groups_covers_all_concepts_and_slides_deterministically():
        handler = _make_handler(
            concept_relation_group_concepts=4,
            concept_relation_group_overlap=2,
            concept_relation_max_calls=10,
        )
        concepts = [_concept(f"C{i}") for i in range(10)]
        plan = handler._plan_relation_groups(concepts, source="src.pdf")
        assert plan == handler._plan_relation_groups(concepts, source="src.pdf")
        assert plan["total_concepts"] == 10
        assert plan["total_groups"] == 4, plan
        assert plan["selected_groups"] == 4, plan
        assert plan["truncated"] is False, plan
        assert plan["uncovered_concepts"] == 0, plan
        assert plan["group_concepts"] == 4
        assert plan["overlap"] == 2
        assert plan["max_calls"] == 10
        group_texts = [
            [c["text"] for c in group["concepts"]] for group in plan["groups"]
        ]
        assert group_texts == [
            ["C0", "C1", "C2", "C3"],
            ["C2", "C3", "C4", "C5"],
            ["C4", "C5", "C6", "C7"],
            ["C6", "C7", "C8", "C9"],
        ], group_texts
        covered = {text for texts in group_texts for text in texts}
        assert covered == {f"C{i}" for i in range(10)}

        empty = handler._plan_relation_groups([], source="empty.pdf")
        assert empty["groups"] == []
        assert empty["total_groups"] == 0
        assert empty["selected_groups"] == 0
        assert empty["uncovered_concepts"] == 0
        assert empty["truncated"] is False

        small = handler._plan_relation_groups(
            [_concept("A"), _concept("B")], source="small.pdf"
        )
        assert small["total_groups"] == 1
        assert [c["text"] for c in small["groups"][0]["concepts"]] == ["A", "B"]
        assert small["uncovered_concepts"] == 0
        print("PASS relation group planner covers all concepts and slides deterministically")

    def test_plan_relation_groups_overflow_selects_top_groups_and_warns():
        handler = _make_handler(
            concept_relation_group_concepts=4,
            concept_relation_group_overlap=2,
            concept_relation_max_calls=2,
        )
        concepts = [_concept(f"C{i}") for i in range(10)]
        recorder = LogRecorder()
        with patch.object(_load_handler_module(), "log", recorder):
            plan = handler._plan_relation_groups(concepts, source="overflow.pdf")
        assert plan["truncated"] is True, plan
        assert plan["total_groups"] == 4, plan
        assert plan["selected_groups"] == 2, plan
        assert plan["uncovered_concepts"] == 4, plan
        assert [
            [c["text"] for c in group["concepts"]] for group in plan["groups"]
        ] == [
            ["C0", "C1", "C2", "C3"],
            ["C2", "C3", "C4", "C5"],
        ], plan["groups"]
        assert len(recorder.warnings) == 1, recorder.warnings
        warning = recorder.warnings[0]
        assert "overflow.pdf" in warning, warning
        assert "2/4" in warning, warning
        assert "4 concept(s) uncovered" in warning, warning

        # No warning when the plan fits within max calls.
        fits = _make_handler(
            concept_relation_group_concepts=4,
            concept_relation_group_overlap=2,
            concept_relation_max_calls=10,
        )
        recorder2 = LogRecorder()
        with patch.object(_load_handler_module(), "log", recorder2):
            fits._plan_relation_groups(concepts, source="fits.pdf")
        assert recorder2.warnings == [], recorder2.warnings
        print("PASS relation group overflow selects top groups and warns")

    # ------------------------------------------------------------------
    # Relevant text snippet selection
    # ------------------------------------------------------------------

    def test_select_relation_text_snippets_prefers_relevant_and_caps():
        handler = _make_handler(concept_relation_text_chars=200)
        batch0 = "filler " + "x" * 80
        batch1 = "ALPHA appears here " + "y" * 60
        batch2 = "beta appears here " + "z" * 60
        batch3 = "more filler " + "w" * 80
        batches = [
            {"batch_index": 0, "text": batch0},
            {"batch_index": 1, "text": batch1},
            {"batch_index": 2, "text": batch2},
            {"batch_index": 3, "text": batch3},
        ]
        group_concepts = [_concept("Alpha"), _concept("Beta")]
        snippets = handler._select_relation_text_snippets(batches, group_concepts)
        assert snippets[0] == batch1, snippets
        assert snippets[1] == batch2, snippets
        assert snippets[2] == batch0[:39], snippets
        assert len("\n\n".join(snippets)) == 200, len("\n\n".join(snippets))

        # A cap smaller than the first relevant snippet truncates it.
        tiny = _make_handler(concept_relation_text_chars=20)
        tiny_snippets = tiny._select_relation_text_snippets(batches, group_concepts)
        assert tiny_snippets == [batch1[:20]], tiny_snippets
        assert len("\n\n".join(tiny_snippets)) <= 20

        # No group concepts: fill in batch order.
        wide = _make_handler(concept_relation_text_chars=1000)
        ordered = wide._select_relation_text_snippets(batches, [])
        assert ordered == [batch0, batch1, batch2, batch3], ordered

        # Normalized concept name without a leading article still matches.
        article_batches = [{"batch_index": 0, "text": "the cell membrane"}]
        article_snippets = wide._select_relation_text_snippets(
            article_batches, [_concept("The Cell")]
        )
        assert article_snippets == ["the cell membrane"], article_snippets

        assert wide._select_relation_text_snippets([], group_concepts) == []
        print("PASS relation text snippets prefer relevant batches and cap total chars")

    # ------------------------------------------------------------------
    # Relations-only LLM helper
    # ------------------------------------------------------------------

    async def test_llm_extract_relations_group_prompt_model_cap_and_warnings():
        reset_fake()
        handler_mod = _load_handler_module()
        handler = _make_handler(
            concept_relation_max_per_call=2,
            relation_importance_guidance="REL_IMPORTANCE_MARKER: causal first.",
        )
        product = {
            "relations": [
                _relation("A", "B", "LINKS", "r1"),
                _relation("B", "C", "CAUSES", "r2"),
                _relation("C", "A", "LINKS", "r3"),
            ]
        }
        FakeStructuredLLM.behavior = lambda prompt, llm, output_model: _fake_result(
            product
        )
        recorder = LogRecorder()
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM), patch.object(
            handler_mod, "log", recorder
        ):
            outcome = await handler._llm_extract_relations_group(
                "snippet text",
                group_concepts="Alpha (ALPHA)\nBeta (BETA)",
                group_scope="group 1 of 2",
                llm=FakeLLM(),
                attempt=1,
                source="src-rel",
            )
        assert outcome["status"] == "done", outcome
        assert [r["text"] for r in outcome["relations"]] == ["r1", "r2"], outcome
        assert any(
            "Truncating" in w and "relations" in w and "src-rel" in w
            for w in recorder.warnings
        ), recorder.warnings
        prompt = FakeStructuredLLM.prompts[0]
        assert "ALPHA: first" in prompt and "LINKS: connects" in prompt
        assert "REL_IMPORTANCE_MARKER: causal first." in prompt
        assert "at most 2 relations" in prompt
        assert "Alpha (ALPHA)" in prompt and "Beta (BETA)" in prompt
        assert "snippet text" in prompt
        assert "group 1 of 2" in prompt
        assert FakeStructuredLLM.output_models[0].__name__ == "RelationGroupOutput"
        assert (
            FakeStructuredLLM.output_models[0].model_json_schema()["properties"][
                "relations"
            ]["maxItems"]
            == 2
        )
        assert (
            FakeStructuredLLM.views[0].call_kwargs.get("max_tokens")
            == handler._concept_extraction_max_output_tokens
        )

        # Lenient path: over-cap relations are truncated in order with a warning.
        reset_fake()
        raw = json.dumps(product)
        FakeStructuredLLM.behavior = lambda prompt, llm, output_model: (
            _ for _ in ()
        ).throw(handler_mod.StructuredLLMError("schema validation failed", raw))
        recorder = LogRecorder()
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM), patch.object(
            handler_mod, "log", recorder
        ):
            lenient = await handler._llm_extract_relations_group(
                "snippet text",
                group_concepts="Alpha (ALPHA)",
                group_scope="group 1 of 1",
                llm=FakeLLM(),
                attempt=1,
                source="src-rel-lenient",
            )
        assert lenient["status"] == "done", lenient
        assert [r["text"] for r in lenient["relations"]] == ["r1", "r2"], lenient
        assert any(
            "Truncating" in w and "relations" in w and "src-rel-lenient" in w
            for w in recorder.warnings
        ), recorder.warnings

        # Provider length limit is returned for the splitter.
        reset_fake()
        FakeStructuredLLM.behavior = lambda prompt, llm, output_model: (
            _ for _ in ()
        ).throw(handler_mod.StructuredLLMError("output length limit exceeded", ""))
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM):
            limited = await handler._llm_extract_relations_group(
                "snippet text", llm=FakeLLM(), attempt=1, source="src-rel-limit"
            )
        assert limited["status"] == "length_limit", limited
        assert "length limit" in (limited.get("reason") or "").lower(), limited

        # Native blank relation text is dropped and counted as a partial extraction.
        reset_fake()
        blank_product = {
            "relations": [
                _relation("A", "B", "LINKS", "good"),
                _relation("B", "C", "LINKS", "   "),
            ]
        }
        FakeStructuredLLM.behavior = lambda prompt, llm, output_model: _fake_result(
            blank_product
        )
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM):
            partial = await handler._llm_extract_relations_group(
                "snippet text", llm=FakeLLM(), attempt=1, source="src-rel-blank"
            )
        assert partial["status"] == "error", partial
        assert "dropped=1" in (partial.get("reason") or ""), partial

        # Valid empty relations is a done empty result.
        reset_fake()
        FakeStructuredLLM.behavior = lambda prompt, llm, output_model: _fake_result(
            {"relations": []}
        )
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM):
            empty = await handler._llm_extract_relations_group(
                "snippet text", llm=FakeLLM(), attempt=1, source="src-rel-empty"
            )
        assert empty["status"] == "done", empty
        assert empty["relations"] == [], empty
        print("PASS relations-only helper prompt, model, cap, warnings and length limit")

    # ------------------------------------------------------------------
    # Relation merge/dedupe and endpoint mapping
    # ------------------------------------------------------------------

    def test_merge_relations_dedupes_normalizes_and_drops_unknown():
        handler_mod = _load_handler_module()
        handler = _make_handler()
        concepts = [
            {"type": "ALPHA", "text": "The Cell", "_norm": "the cell"},
            {"type": "BETA", "text": "Nucleus", "_norm": "nucleus"},
        ]
        incoming = [
            _relation("cell", "nucleus", "LINKS", "first"),
            _relation("The Cell", "Nucleus", "LINKS", "duplicate"),
            _relation("Cell", "Nucleus", "CAUSES", "different type"),
            _relation("Cell", "Unknown", "LINKS", "unknown dest"),
            _relation("Ghost", "Nucleus", "LINKS", "unknown origin"),
        ]
        merged = []
        recorder = LogRecorder()
        with patch.object(handler_mod, "log", recorder):
            dropped = handler._merge_relations(
                merged, incoming, concepts, source="src-merge"
            )
        assert dropped == 2, dropped
        assert len(merged) == 2, merged
        first, second = merged
        assert first["type"] == "LINKS", first
        assert first["origin"] == "The Cell", first
        assert first["destination"] == "Nucleus", first
        assert first["text"] == "first", first
        assert first["_norm_origin"] == "the cell", first
        assert first["_norm_destination"] == "nucleus", first
        assert first["_norm_origin"] == concepts[0]["_norm"], first
        assert concepts[0]["type"] == "ALPHA"
        assert second["type"] == "CAUSES", second
        assert second["text"] == "different type", second
        assert all(
            r["origin"] != "Ghost" and r["destination"] != "Unknown" for r in merged
        ), merged
        assert any(
            "Dropped 2 relation(s)" in w and "src-merge" in w
            for w in recorder.warnings
        ), recorder.warnings
        print("PASS relation merge dedupes, normalizes endpoints and drops unknown")

    # ------------------------------------------------------------------
    # Stage 2 group extraction
    # ------------------------------------------------------------------

    async def test_extract_relations_in_groups_cross_batch_relation_once_and_no_store():
        reset_fake()
        handler_mod = _load_handler_module()
        handler = _make_handler(
            concept_relation_group_concepts=3,
            concept_relation_group_overlap=2,
            concept_relation_max_calls=10,
            concept_relation_text_chars=6000,
        )
        concepts = [
            _concept("Alpha", "ALPHA"),
            _concept("Beta", "BETA"),
            _concept("Gamma", "ALPHA"),
            _concept("Delta", "BETA"),
        ]
        batches = [
            {"batch_index": 0, "text": "Alpha and Beta are discussed in batch one."},
            {"batch_index": 1, "text": "Gamma and Delta are discussed in batch two."},
        ]
        store_calls = []

        async def fake_store(*args, **kwargs):
            store_calls.append((args, kwargs))

        handler._store_concept_relations = fake_store

        def behavior(prompt, llm, output_model):
            if "Alpha (ALPHA)" in prompt:
                return _fake_result(
                    {
                        "relations": [
                            _relation("Alpha", "Beta", "LINKS", "alpha-beta"),
                            _relation("Beta", "Gamma", "CAUSES", "beta-gamma"),
                        ]
                    }
                )
            if "Delta (BETA)" in prompt:
                return _fake_result(
                    {
                        "relations": [
                            _relation("Beta", "Gamma", "CAUSES", "beta-gamma-dup"),
                            _relation("Gamma", "Delta", "LINKS", "gamma-delta"),
                        ]
                    }
                )
            raise AssertionError("unexpected group prompt")

        FakeStructuredLLM.behavior = behavior
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM):
            outcome = await handler._extract_relations_in_groups(
                concepts, batches, llm=FakeLLM(), attempt=1, source="src-groups"
            )
        assert outcome["status"] == "done", outcome
        assert [r["text"] for r in outcome["relations"]] == [
            "alpha-beta",
            "beta-gamma",
            "gamma-delta",
        ], outcome
        assert outcome["dropped_unknown_endpoints"] == 0, outcome
        assert store_calls == [], store_calls
        assert FakeStructuredLLM.calls == 2, FakeStructuredLLM.calls
        first_prompt, second_prompt = FakeStructuredLLM.prompts
        assert "group 1 of 2" in first_prompt, first_prompt
        assert "Alpha (ALPHA)" in first_prompt and "Beta (BETA)" in first_prompt
        assert "Gamma (ALPHA)" in first_prompt
        assert "Alpha and Beta are discussed in batch one." in first_prompt
        assert "Gamma and Delta are discussed in batch two." in first_prompt
        assert "group 2 of 2" in second_prompt, second_prompt
        assert "Beta (BETA)" in second_prompt and "Gamma (ALPHA)" in second_prompt
        assert "Delta (BETA)" in second_prompt
        assert all(
            model.__name__ == "RelationGroupOutput"
            for model in FakeStructuredLLM.output_models
        )
        print("PASS Stage 2 groups extract cross-batch relation once and never store")

    async def test_extract_relations_in_groups_propagates_failure_without_store():
        reset_fake()
        handler_mod = _load_handler_module()
        handler = _make_handler(
            concept_relation_group_concepts=2,
            concept_relation_group_overlap=0,
            concept_relation_max_calls=10,
        )
        concepts = [_concept("Alpha"), _concept("Beta"), _concept("Gamma")]
        batches = [{"batch_index": 0, "text": "Alpha Beta Gamma"}]
        store_calls = []

        async def fake_store(*args, **kwargs):
            store_calls.append((args, kwargs))

        handler._store_concept_relations = fake_store

        def not_ready_behavior(prompt, llm, output_model):
            if "Alpha (ALPHA)" in prompt:
                return _fake_result(
                    {"relations": [_relation("Alpha", "Beta", "LINKS", "a-b")]}
                )
            raise handler_mod.StructuredLLMError("connection reset", "")

        FakeStructuredLLM.behavior = not_ready_behavior
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM):
            not_ready = await handler._extract_relations_in_groups(
                concepts, batches, llm=FakeLLM(), attempt=1, source="src-nr"
            )
        assert not_ready["status"] == "not_ready", not_ready
        assert store_calls == [], store_calls

        reset_fake()

        def error_behavior(prompt, llm, output_model):
            if "Alpha (ALPHA)" in prompt:
                return _fake_result(
                    {"relations": [_relation("Alpha", "Beta", "LINKS", "a-b")]}
                )
            raise handler_mod.StructuredLLMError(
                "schema validation failed", "not json at all"
            )

        FakeStructuredLLM.behavior = error_behavior
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM):
            error = await handler._extract_relations_in_groups(
                concepts, batches, llm=FakeLLM(), attempt=2, source="src-err"
            )
        assert error["status"] == "error", error
        assert "unparsable" in (error.get("reason") or ""), error
        assert store_calls == [], store_calls
        print("PASS Stage 2 propagates not_ready/error without storing")

    async def test_extract_relations_in_groups_length_limit_split():
        reset_fake()
        handler_mod = _load_handler_module()
        handler = _make_handler(
            concept_extraction_min_split_chars=5,
            concept_extraction_max_split_depth=4,
            concept_relation_group_concepts=2,
            concept_relation_group_overlap=0,
            concept_relation_max_calls=10,
        )
        concepts = [_concept("Alpha"), _concept("Beta")]
        batches = [
            {"batch_index": 0, "text": "ALPHA_MARKER text"},
            {"batch_index": 1, "text": "BETA_MARKER text"},
        ]

        def behavior(prompt, llm, output_model):
            has_alpha = "ALPHA_MARKER" in prompt
            has_beta = "BETA_MARKER" in prompt
            if has_alpha and has_beta:
                raise handler_mod.StructuredLLMError(
                    "output length limit exceeded", ""
                )
            if has_alpha:
                return _fake_result(
                    {"relations": [_relation("Alpha", "Beta", "LINKS", "alpha-beta")]}
                )
            if has_beta:
                return _fake_result(
                    {"relations": [_relation("Beta", "Alpha", "LINKS", "beta-alpha")]}
                )
            raise AssertionError("unexpected prompt")

        FakeStructuredLLM.behavior = behavior
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM):
            outcome = await handler._extract_relations_in_groups(
                concepts, batches, llm=FakeLLM(), attempt=1, source="src-split"
            )
        assert outcome["status"] == "done", outcome
        assert [r["text"] for r in outcome["relations"]] == [
            "alpha-beta",
            "beta-alpha",
        ], outcome
        assert FakeStructuredLLM.calls == 3, FakeStructuredLLM.calls
        print("PASS Stage 2 reuses the split runner on provider length limits")

    # ------------------------------------------------------------------
    # Custom prompt one-stage per-batch path
    # ------------------------------------------------------------------

    async def test_custom_prompt_one_stage_per_batch_merge_and_store_once_no_caps():
        reset_fake()
        handler_mod = _load_handler_module()
        handler = _make_handler(
            concept_relations_prompt=(
                "CUSTOM_PROMPT {concept_definitions} {relation_definitions} {text}"
            ),
            concept_extraction_batch_chars=30,
            concept_extraction_max_batches=4,
            concept_extraction_batch_overlap_chars=0,
            concept_extraction_max_concepts_per_batch=1,
            concept_relation_max_per_call=1,
            concept_extraction_max_output_tokens=1234,
            concept_importance_guidance="CONCEPT_IMPORTANCE_MARKER",
            relation_importance_guidance="REL_IMPORTANCE_MARKER",
        )
        points = [
            make_point("p0", "BATCH_ONE_MARKER " + "x" * 40, {"chunk_index": 0}),
            make_point("p1", "BATCH_TWO_MARKER " + "y" * 40, {"chunk_index": 1}),
        ]
        batches = make_batches(handler, points)
        assert len(batches) == 2, batches
        stored = []

        async def fake_store(tenant_id, relations, **kwargs):
            stored.append(relations)

        handler._store_concept_relations = fake_store

        def behavior(prompt, llm, output_model):
            if "BATCH_ONE_MARKER" in prompt:
                return _fake_result(
                    {
                        "concepts": [
                            {"type": "ALPHA", "text": "Alpha"},
                            {"type": "BETA", "text": "Beta"},
                        ],
                        "relations": [
                            _relation("Alpha", "Beta", "LINKS", "alpha-beta"),
                            _relation("Alpha", "Gamma", "CAUSES", "alpha-gamma"),
                        ],
                    }
                )
            if "BATCH_TWO_MARKER" in prompt:
                return _fake_result(
                    {
                        "concepts": [
                            {"type": "BETA", "text": "Beta"},
                            {"type": "ALPHA", "text": "Gamma"},
                        ],
                        "relations": [
                            _relation("Beta", "Gamma", "LINKS", "beta-gamma"),
                            _relation("Gamma", "Unknown", "CAUSES", "gamma-unknown"),
                        ],
                    }
                )
            raise AssertionError("unexpected prompt")

        FakeStructuredLLM.behavior = behavior
        recorder = LogRecorder()
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM), patch.object(
            handler_mod, "log", recorder
        ):
            outcome = await handler._extract_concept_relations(
                "custom.pdf", points, llm=FakeLLM(), gen="gen-custom"
            )
        assert outcome["status"] == "done", outcome
        assert outcome["processed"] == 3, outcome
        assert len(stored) == 1, stored
        stored_product = stored[0]
        assert [c["text"] for c in stored_product["concepts"]] == [
            "Alpha",
            "Beta",
            "Gamma",
        ], stored_product
        assert [r["text"] for r in stored_product["relations"]] == [
            "alpha-beta",
            "alpha-gamma",
            "beta-gamma",
        ], stored_product
        assert all(
            r["_norm_origin"] == r["origin"].casefold()
            and r["_norm_destination"] == r["destination"].casefold()
            for r in stored_product["relations"]
        ), stored_product
        assert FakeStructuredLLM.calls == 2, FakeStructuredLLM.calls
        for prompt in FakeStructuredLLM.prompts:
            assert prompt.startswith("CUSTOM_PROMPT"), prompt[:80]
            assert "at most 1 concepts" not in prompt, prompt
            assert "at most 1 relations" not in prompt, prompt
            assert "CONCEPT_IMPORTANCE_MARKER" not in prompt, prompt
            assert "REL_IMPORTANCE_MARKER" not in prompt, prompt
        assert "BATCH_ONE_MARKER" in FakeStructuredLLM.prompts[0]
        assert "BATCH_TWO_MARKER" in FakeStructuredLLM.prompts[1]
        assert all(
            model.__name__ == "ExtractionResult"
            for model in FakeStructuredLLM.output_models
        )
        assert all(
            "maxItems"
            not in model.model_json_schema()["properties"]["concepts"]
            and "maxItems" not in model.model_json_schema()["properties"]["relations"]
            for model in FakeStructuredLLM.output_models
        )
        assert all(
            view.call_kwargs.get("max_tokens") == 1234
            for view in FakeStructuredLLM.views
        )
        assert any(
            "Dropped 1 relation(s)" in w and "custom.pdf" in w
            for w in recorder.warnings
        ), recorder.warnings
        print("PASS custom prompt one-stage per-batch merge, no caps, store once")

    # ------------------------------------------------------------------
    # Store failure and retry
    # ------------------------------------------------------------------

    async def test_store_failure_returns_truthful_error_and_retry_calls_store_again():
        reset_fake()
        handler_mod = _load_handler_module()
        handler = _make_handler(
            concept_extraction_batch_chars=3000,
            concept_extraction_max_batches=4,
            concept_relation_group_concepts=2,
            concept_relation_group_overlap=0,
            concept_relation_max_calls=10,
        )
        points = [make_point("p0", "Alpha and Beta are related.", {"chunk_index": 0})]
        store_calls = []

        async def fake_store(tenant_id, relations, **kwargs):
            store_calls.append(relations)
            if len(store_calls) == 1:
                raise RuntimeError("neo4j down")

        handler._store_concept_relations = fake_store

        def behavior(prompt, llm, output_model):
            if output_model.__name__ == "ConceptBatchOutput":
                return _fake_result(
                    {
                        "concepts": [
                            {"type": "ALPHA", "text": "Alpha"},
                            {"type": "BETA", "text": "Beta"},
                        ]
                    }
                )
            if output_model.__name__ == "RelationGroupOutput":
                return _fake_result(
                    {"relations": [_relation("Alpha", "Beta", "LINKS", "alpha-beta")]}
                )
            raise AssertionError("unexpected output model")

        FakeStructuredLLM.behavior = behavior
        recorder = LogRecorder()
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM), patch.object(
            handler_mod, "log", recorder
        ):
            first = await handler._extract_concept_relations(
                "store.pdf", points, llm=FakeLLM(), gen="gen-store"
            )
        assert first["status"] == "error", first
        assert "failed to store concept relations" in (first.get("reason") or ""), first
        assert "neo4j down" in (first.get("reason") or ""), first
        assert len(store_calls) == 1, store_calls
        assert handler._concept_attempts == {}, handler._concept_attempts
        assert handler._concept_timeout_factors == {}, handler._concept_timeout_factors

        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM):
            second = await handler._extract_concept_relations(
                "store.pdf", points, llm=FakeLLM(), gen="gen-store"
            )
        assert second["status"] == "done", second
        assert second["processed"] == 1, second
        assert len(store_calls) == 2, store_calls
        assert [c["text"] for c in store_calls[1]["concepts"]] == ["Alpha", "Beta"]
        assert [r["text"] for r in store_calls[1]["relations"]] == ["alpha-beta"]
        assert handler._concept_attempts == {}, handler._concept_attempts
        assert handler._concept_timeout_factors == {}, handler._concept_timeout_factors
        print("PASS store failure returns truthful error and retry calls store again")

    # ------------------------------------------------------------------
    # Default two-stage end-to-end
    # ------------------------------------------------------------------

    async def test_default_two_stage_end_to_end_fake_llm_store_once():
        reset_fake()
        handler_mod = _load_handler_module()
        handler = _make_handler(
            concept_extraction_batch_chars=30,
            concept_extraction_max_batches=4,
            concept_extraction_batch_overlap_chars=0,
            concept_extraction_max_concepts_per_batch=5,
            concept_relation_group_concepts=2,
            concept_relation_group_overlap=1,
            concept_relation_max_calls=10,
            concept_relation_text_chars=6000,
            concept_extraction_known_concepts_max=10,
            concept_importance_guidance="CONCEPT_IMPORTANCE_MARKER: central first.",
            relation_importance_guidance="REL_IMPORTANCE_MARKER: causal first.",
        )
        points = [
            make_point("p0", "BATCH_ONE_MARKER " + "x" * 40, {"chunk_index": 0}),
            make_point("p1", "BATCH_TWO_MARKER " + "y" * 40, {"chunk_index": 1}),
        ]
        batches = make_batches(handler, points)
        assert len(batches) == 2, batches
        stored = []

        async def fake_store(tenant_id, relations, **kwargs):
            stored.append(relations)

        handler._store_concept_relations = fake_store

        def behavior(prompt, llm, output_model):
            if output_model.__name__ == "ConceptBatchOutput":
                if "BATCH_ONE_MARKER" in prompt:
                    return _fake_result(
                        {
                            "concepts": [
                                {"type": "ALPHA", "text": "Alpha"},
                                {"type": "BETA", "text": "Beta"},
                            ]
                        }
                    )
                if "BATCH_TWO_MARKER" in prompt:
                    return _fake_result(
                        {
                            "concepts": [
                                {"type": "BETA", "text": "Beta"},
                                {"type": "ALPHA", "text": "Gamma"},
                            ]
                        }
                    )
                raise AssertionError("unexpected Stage 1 prompt")
            if output_model.__name__ == "RelationGroupOutput":
                if "Alpha (ALPHA)" in prompt:
                    return _fake_result(
                        {
                            "relations": [
                                _relation("Alpha", "Beta", "LINKS", "alpha-beta")
                            ]
                        }
                    )
                if "Gamma (ALPHA)" in prompt:
                    return _fake_result(
                        {
                            "relations": [
                                _relation("Beta", "Gamma", "LINKS", "beta-gamma"),
                                _relation("Beta", "Gamma", "LINKS", "beta-gamma-dup"),
                            ]
                        }
                    )
                raise AssertionError("unexpected Stage 2 prompt")
            raise AssertionError("unexpected output model")

        FakeStructuredLLM.behavior = behavior
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM):
            outcome = await handler._extract_concept_relations(
                "two-stage.pdf", points, llm=FakeLLM(), gen="gen-two"
            )
        assert outcome["status"] == "done", outcome
        assert outcome["processed"] == 2, outcome
        assert len(stored) == 1, stored
        stored_product = stored[0]
        assert [c["text"] for c in stored_product["concepts"]] == [
            "Alpha",
            "Beta",
            "Gamma",
        ], stored_product
        assert [r["text"] for r in stored_product["relations"]] == [
            "alpha-beta",
            "beta-gamma",
        ], stored_product
        assert all(
            r["_norm_origin"] == r["origin"].casefold()
            and r["_norm_destination"] == r["destination"].casefold()
            for r in stored_product["relations"]
        ), stored_product
        assert FakeStructuredLLM.calls == 4, FakeStructuredLLM.calls
        assert [
            model.__name__ for model in FakeStructuredLLM.output_models
        ] == [
            "ConceptBatchOutput",
            "ConceptBatchOutput",
            "RelationGroupOutput",
            "RelationGroupOutput",
        ]
        first_stage1, second_stage1, first_stage2, second_stage2 = (
            FakeStructuredLLM.prompts
        )
        assert "CONCEPT_IMPORTANCE_MARKER: central first." in first_stage1
        assert "at most 5 concepts" in first_stage1
        assert "batch 1 of 2" in first_stage1
        assert "(none)" in first_stage1
        assert "BATCH_ONE_MARKER" in first_stage1
        assert "Alpha (ALPHA)" in second_stage1
        assert "Beta (BETA)" in second_stage1
        assert "batch 2 of 2" in second_stage1
        assert "BATCH_TWO_MARKER" in second_stage1
        assert "REL_IMPORTANCE_MARKER: causal first." in first_stage2
        assert "at most 50 relations" in first_stage2
        assert "group 1 of 2" in first_stage2
        assert "Alpha (ALPHA)" in first_stage2 and "Beta (BETA)" in first_stage2
        assert "BATCH_ONE_MARKER" in first_stage2
        assert "BATCH_TWO_MARKER" in first_stage2
        assert "group 2 of 2" in second_stage2
        assert "Beta (BETA)" in second_stage2 and "Gamma (ALPHA)" in second_stage2
        assert all(
            view.call_kwargs.get("max_tokens")
            == handler._concept_extraction_max_output_tokens
            for view in FakeStructuredLLM.views
        )
        print("PASS default two-stage end-to-end fake LLM stores once")

    async def test_default_two_stage_unknown_endpoint_dropped_before_store():
        reset_fake()
        handler_mod = _load_handler_module()
        handler = _make_handler(
            concept_extraction_batch_chars=3000,
            concept_extraction_max_batches=4,
            concept_relation_group_concepts=2,
            concept_relation_group_overlap=0,
            concept_relation_max_calls=10,
        )
        points = [make_point("p0", "Alpha and Beta are related.", {"chunk_index": 0})]
        stored = []

        async def fake_store(tenant_id, relations, **kwargs):
            stored.append(relations)

        handler._store_concept_relations = fake_store

        def behavior(prompt, llm, output_model):
            if output_model.__name__ == "ConceptBatchOutput":
                return _fake_result(
                    {
                        "concepts": [
                            {"type": "ALPHA", "text": "Alpha"},
                            {"type": "BETA", "text": "Beta"},
                        ]
                    }
                )
            if output_model.__name__ == "RelationGroupOutput":
                return _fake_result(
                    {
                        "relations": [
                            _relation("Alpha", "Beta", "LINKS", "known"),
                            _relation("Alpha", "Unknown", "LINKS", "unknown"),
                        ]
                    }
                )
            raise AssertionError("unexpected output model")

        FakeStructuredLLM.behavior = behavior
        recorder = LogRecorder()
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM), patch.object(
            handler_mod, "log", recorder
        ):
            outcome = await handler._extract_concept_relations(
                "unknown.pdf", points, llm=FakeLLM(), gen="gen-unknown"
            )
        assert outcome["status"] == "done", outcome
        assert outcome["processed"] == 1, outcome
        assert len(stored) == 1, stored
        assert [r["text"] for r in stored[0]["relations"]] == ["known"], stored[0]
        assert all(
            r["destination"] != "Unknown" for r in stored[0]["relations"]
        ), stored[0]
        assert any(
            "Dropped 1 relation(s)" in w and "unknown.pdf" in w
            for w in recorder.warnings
        ), recorder.warnings
        print("PASS default two-stage drops unknown endpoints before store")

    async def test_default_two_stage_empty_extraction_warning_and_no_store():
        reset_fake()
        handler_mod = _load_handler_module()
        handler = _make_handler()
        points = [make_point("p0", "some readable text", {"chunk_index": 0})]
        store_calls = []

        async def fake_store(*args, **kwargs):
            store_calls.append((args, kwargs))

        handler._store_concept_relations = fake_store
        FakeStructuredLLM.behavior = lambda prompt, llm, output_model: _fake_result(
            {"concepts": []}
        )
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM):
            outcome = await handler._extract_concept_relations(
                "empty.pdf", points, llm=FakeLLM(), gen="gen-empty"
            )
        assert outcome["status"] == "done", outcome
        assert outcome["processed"] == 0, outcome
        warnings = outcome.get("warnings") or []
        assert len(warnings) == 1, outcome
        assert warnings[0]["code"] == "empty-extraction", warnings
        assert "chars" in warnings[0]["message"], warnings
        assert "empty.pdf" in warnings[0]["message"], warnings
        assert store_calls == [], store_calls
        assert FakeStructuredLLM.calls == 1, FakeStructuredLLM.calls
        print("PASS default two-stage empty extraction warns and never stores")

    TESTS = [
        test_plan_relation_groups_covers_all_concepts_and_slides_deterministically,
        test_plan_relation_groups_overflow_selects_top_groups_and_warns,
        test_select_relation_text_snippets_prefers_relevant_and_caps,
        test_llm_extract_relations_group_prompt_model_cap_and_warnings,
        test_merge_relations_dedupes_normalizes_and_drops_unknown,
        test_extract_relations_in_groups_cross_batch_relation_once_and_no_store,
        test_extract_relations_in_groups_propagates_failure_without_store,
        test_extract_relations_in_groups_length_limit_split,
        test_custom_prompt_one_stage_per_batch_merge_and_store_once_no_caps,
        test_store_failure_returns_truthful_error_and_retry_calls_store_again,
        test_default_two_stage_end_to_end_fake_llm_store_once,
        test_default_two_stage_unknown_endpoint_dropped_before_store,
        test_default_two_stage_empty_extraction_warning_and_no_store,
    ]

    failed = 0
    for test in TESTS:
        try:
            result = test()
            if asyncio.iscoroutine(result):
                asyncio.run(result)
            print(f"PASS {test.__name__}")
        except Exception as exc:  # noqa: BLE001 - report every failure
            failed += 1
            traceback.print_exc()
            print(f"FAIL {test.__name__}: {exc}")
    print(f"\ntest_relation_group_stage: {len(TESTS) - failed}/{len(TESTS)} passed")
    raise SystemExit(1 if failed else 0)
