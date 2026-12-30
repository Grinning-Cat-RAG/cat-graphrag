"""Stage 1 concept-batch extraction with known-concept feedback, importance truncation and global merge (Todo 5).

Pins the Todo 5 contract of the llm-concept-relation-batching plan:

- ``_extract_concepts_in_batches`` processes planned batches sequentially,
  passing the compact known-concept list from previously merged concepts
  (importance order, ``name (TYPE)``, capped at
  ``concept_extraction_known_concepts_max``, ``(none)`` when empty) and asking
  only for new concepts with canonical-name/synonym reuse;
- ``_llm_extract_concepts_batch`` renders ``CONCEPT_BATCH_EXTRACTION_TEMPLATE``
  with ``.replace()``, uses ``_build_llm_output_model("concepts")`` and the
  shared structured-call fallbacks, returns ``length_limit`` for provider
  length limits, maps ``not_ready``/``error`` truthfully, enforces the
  per-batch concept cap in importance order with a warning, and applies the
  existing blank/invalid dropped-item rules;
- ``_run_extraction_batch_with_split`` accepts an optional ``extract_fn`` so
  concepts-only calls reuse the recursive length-limit splitter while existing
  combined callers stay unchanged;
- concepts merge globally by ``_normalize_entity_name`` (store identity), not
  casefold alone: first appearance fixes importance order, a specific
  whitelisted type replaces the ``CONCEPT`` fallback, the longest
  definition/description is kept, and batch provenance accumulates without
  breaking ``_store_concept_relations``;
- Stage 1 never writes Neo4j: a batch failure returns ``not_ready``/``error``
  and leaves no partial store.

Standalone script (plugin rules): the host imports every ``.py`` under the
plugin folder, so the ENTIRE body lives inside ``if __name__ == "__main__":``
and importing this file executes zero code. Run it as a plain script from the
host checkout:

    cd ../grinning-cat-core
    .venv/bin/python /path/to/cat-graphrag/tests/test_concept_batch_stage.py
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
    PACKAGE = "_mygraph_concept_batch_stage"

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
            concept_definitions="CONCEPT: generic\nALPHA: first\nBETA: second",
            relation_definitions="LINKS: connects\nCAUSES: causes",
        )
        kwargs.update(overrides)
        handler = handler_mod.GraphRAGHandler(**kwargs)
        handler.agent_id = "agent_concept_batch"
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

    def _fake_result(concepts):
        product = {"concepts": concepts}
        return FakeResult(product, json.dumps(product))

    # ------------------------------------------------------------------
    # Sequential batches, known-concept feedback and ordered merge
    # ------------------------------------------------------------------

    async def test_batch1_then_batch2_known_feedback_and_ordered_merge():
        reset_fake()
        handler_mod = _load_handler_module()
        handler = _make_handler(
            concept_extraction_batch_chars=30,
            concept_extraction_max_batches=4,
            concept_extraction_batch_overlap_chars=0,
            concept_extraction_max_concepts_per_batch=5,
            concept_extraction_known_concepts_max=10,
            concept_importance_guidance="IMPORTANCE_MARKER: central concepts first.",
        )
        points = [
            make_point("p0", "BATCH_ONE_MARKER " + "x" * 40, {"chunk_index": 0}),
            make_point("p1", "BATCH_TWO_MARKER " + "y" * 40, {"chunk_index": 1}),
        ]
        batches = make_batches(handler, points)
        assert len(batches) == 2, batches
        store_calls = []

        async def fake_store(*args, **kwargs):
            store_calls.append((args, kwargs))

        handler._store_concept_relations = fake_store

        def behavior(prompt, llm, output_model):
            if "BATCH_ONE_MARKER" in prompt:
                return _fake_result(
                    [
                        {"type": "ALPHA", "text": "Alpha"},
                        {"type": "BETA", "text": "Beta"},
                    ]
                )
            if "BATCH_TWO_MARKER" in prompt:
                return _fake_result(
                    [
                        {"type": "BETA", "text": "The Beta"},
                        {"type": "ALPHA", "text": "Gamma"},
                    ]
                )
            raise AssertionError("unexpected prompt")

        FakeStructuredLLM.behavior = behavior
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM):
            outcome = await handler._extract_concepts_in_batches(
                batches, points, llm=FakeLLM(), attempt=1, source="src.pdf"
            )
        assert outcome["status"] == "done", outcome
        assert [c["text"] for c in outcome["concepts"]] == [
            "Alpha",
            "Beta",
            "Gamma",
        ], outcome
        assert [c["type"] for c in outcome["concepts"]] == [
            "ALPHA",
            "BETA",
            "ALPHA",
        ], outcome
        assert outcome["concepts"][0]["batch_indices"] == [0]
        assert outcome["concepts"][1]["batch_indices"] == [0, 1]
        assert outcome["concepts"][2]["batch_indices"] == [1]
        assert store_calls == [], store_calls
        assert FakeStructuredLLM.calls == 2, FakeStructuredLLM.calls

        first_prompt, second_prompt = FakeStructuredLLM.prompts
        assert "IMPORTANCE_MARKER: central concepts first." in first_prompt
        assert "at most 5 concepts" in first_prompt
        assert "batch 1 of 2" in first_prompt
        assert "(none)" in first_prompt
        assert "ONLY NEW concepts" in first_prompt
        assert "canonical name" in first_prompt and "synonym" in first_prompt
        assert "CONCEPT: generic" in first_prompt
        assert "BATCH_ONE_MARKER" in first_prompt
        assert "batch 2 of 2" in second_prompt
        assert "Alpha (ALPHA)" in second_prompt
        assert "Beta (BETA)" in second_prompt
        assert "BATCH_TWO_MARKER" in second_prompt
        assert FakeStructuredLLM.output_models[0].__name__ == "ConceptBatchOutput"
        assert (
            FakeStructuredLLM.output_models[0].model_json_schema()["properties"][
                "concepts"
            ]["maxItems"]
            == 5
        )
        assert (
            FakeStructuredLLM.views[0].call_kwargs.get("max_tokens")
            == handler._concept_extraction_max_output_tokens
        )
        print("PASS batch1 concepts then batch2 known feedback and ordered merge")

    async def test_known_concepts_capped_in_importance_order():
        reset_fake()
        handler_mod = _load_handler_module()
        handler = _make_handler(
            concept_extraction_batch_chars=30,
            concept_extraction_max_batches=4,
            concept_extraction_batch_overlap_chars=0,
            concept_extraction_max_concepts_per_batch=5,
            concept_extraction_known_concepts_max=2,
        )
        points = [
            make_point("p0", "BATCH_ONE_MARKER " + "x" * 40, {"chunk_index": 0}),
            make_point("p1", "BATCH_TWO_MARKER " + "y" * 40, {"chunk_index": 1}),
        ]
        batches = make_batches(handler, points)

        def behavior(prompt, llm, output_model):
            if "BATCH_ONE_MARKER" in prompt:
                return _fake_result(
                    [
                        {"type": "ALPHA", "text": "First"},
                        {"type": "ALPHA", "text": "Second"},
                        {"type": "ALPHA", "text": "Third"},
                    ]
                )
            return _fake_result([])

        FakeStructuredLLM.behavior = behavior
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM):
            outcome = await handler._extract_concepts_in_batches(
                batches, points, llm=FakeLLM(), attempt=1, source="src.pdf"
            )
        assert outcome["status"] == "done", outcome
        second_prompt = FakeStructuredLLM.prompts[1]
        assert "First (ALPHA)" in second_prompt
        assert "Second (ALPHA)" in second_prompt
        assert "Third (ALPHA)" not in second_prompt
        assert second_prompt.index("First (ALPHA)") < second_prompt.index(
            "Second (ALPHA)"
        )
        print("PASS known concepts capped in importance order")

    # ------------------------------------------------------------------
    # Global merge by store identity
    # ------------------------------------------------------------------

    def test_merge_aliases_type_resolution_longest_definition_provenance():
        handler = _make_handler()
        merged = []
        handler._merge_concepts(
            merged,
            [{"type": "CONCEPT", "text": "The Cell", "definition": "short"}],
            batch_index=0,
        )
        handler._merge_concepts(
            merged,
            [
                {
                    "type": "ALPHA",
                    "text": "Cell",
                    "definition": "a much longer definition",
                },
                {
                    "type": "BETA",
                    "text": "A Cell",
                    "description": "long description",
                },
            ],
            batch_index=1,
        )
        handler._merge_concepts(
            merged,
            [{"type": "CONCEPT", "text": "Cell"}],
            batch_index=2,
        )
        assert len(merged) == 1, merged
        cell = merged[0]
        assert cell["text"] == "The Cell", cell
        assert cell["type"] == "ALPHA", cell
        assert cell["definition"] == "a much longer definition", cell
        assert cell["description"] == "long description", cell
        assert cell["batch_indices"] == [0, 1, 2], cell
        assert cell["_norm"] == "the cell", cell

        handler._merge_concepts(
            merged,
            [{"type": "BOGUS", "text": "Mystery"}],
            batch_index=3,
        )
        assert merged[1]["text"] == "Mystery"
        assert merged[1]["type"] == "CONCEPT"
        assert merged[1]["batch_indices"] == [3]

        handler._merge_concepts(
            merged,
            [{"type": "ALPHA", "text": "Mystery"}],
            batch_index=4,
        )
        assert merged[1]["type"] == "ALPHA"
        assert merged[1]["batch_indices"] == [3, 4]
        print("PASS merge aliases, type resolution, longest definition and provenance")

    # ------------------------------------------------------------------
    # Importance truncation and dropped-item rules
    # ------------------------------------------------------------------

    async def test_importance_truncation_preserves_order_and_warns():
        reset_fake()
        handler_mod = _load_handler_module()
        handler = _make_handler(concept_extraction_max_concepts_per_batch=2)
        concepts = [
            {"type": "ALPHA", "text": "First"},
            {"type": "ALPHA", "text": "Second"},
            {"type": "ALPHA", "text": "Third"},
        ]
        FakeStructuredLLM.behavior = lambda prompt, llm, output_model: _fake_result(
            concepts
        )
        recorder = LogRecorder()
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM), patch.object(
            handler_mod, "log", recorder
        ):
            outcome = await handler._llm_extract_concepts_batch(
                "some text", llm=FakeLLM(), attempt=1, source="src-native"
            )
        assert outcome["status"] == "done", outcome
        assert [c["text"] for c in outcome["concepts"]] == [
            "First",
            "Second",
        ], outcome
        assert any(
            "Truncating" in w and "concepts" in w and "src-native" in w
            for w in recorder.warnings
        ), recorder.warnings

        reset_fake()
        raw = json.dumps({"concepts": concepts})
        FakeStructuredLLM.behavior = lambda prompt, llm, output_model: (
            _ for _ in ()
        ).throw(handler_mod.StructuredLLMError("schema validation failed", raw))
        recorder = LogRecorder()
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM), patch.object(
            handler_mod, "log", recorder
        ):
            lenient = await handler._llm_extract_concepts_batch(
                "some text", llm=FakeLLM(), attempt=1, source="src-lenient"
            )
        assert lenient["status"] == "done", lenient
        assert [c["text"] for c in lenient["concepts"]] == [
            "First",
            "Second",
        ], lenient
        assert any(
            "Truncating" in w and "concepts" in w and "src-lenient" in w
            for w in recorder.warnings
        ), recorder.warnings
        print("PASS importance truncation preserves order and warns")

    async def test_blank_and_invalid_items_follow_existing_rules():
        reset_fake()
        handler_mod = _load_handler_module()
        handler = _make_handler()

        # Native: a blank concept text is dropped and counted as a partial extraction.
        FakeStructuredLLM.behavior = lambda prompt, llm, output_model: _fake_result(
            [
                {"type": "ALPHA", "text": "Good"},
                {"type": "ALPHA", "text": "   "},
            ]
        )
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM):
            partial = await handler._llm_extract_concepts_batch(
                "some text", llm=FakeLLM(), attempt=1, source="src-blank"
            )
        assert partial["status"] == "error", partial
        assert "dropped=1" in (partial.get("reason") or ""), partial

        # Native: all-blank is a valid empty result (done, no concepts).
        reset_fake()
        FakeStructuredLLM.behavior = lambda prompt, llm, output_model: _fake_result(
            [{"type": "ALPHA", "text": "   "}]
        )
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM):
            empty = await handler._llm_extract_concepts_batch(
                "some text", llm=FakeLLM(), attempt=1, source="src-allblank"
            )
        assert empty["status"] == "done", empty
        assert empty["concepts"] == [], empty

        # Lenient: an unknown type falls back to CONCEPT (not dropped).
        reset_fake()
        raw = json.dumps({"concepts": [{"type": "BOGUS", "text": "Fallback"}]})
        FakeStructuredLLM.behavior = lambda prompt, llm, output_model: (
            _ for _ in ()
        ).throw(handler_mod.StructuredLLMError("schema validation failed", raw))
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM):
            fallback = await handler._llm_extract_concepts_batch(
                "some text", llm=FakeLLM(), attempt=1, source="src-fallback"
            )
        assert fallback["status"] == "done", fallback
        assert fallback["concepts"][0]["type"] == "CONCEPT", fallback

        # Lenient: a blank concept text is dropped and counted as partial.
        reset_fake()
        raw = json.dumps(
            {
                "concepts": [
                    {"type": "ALPHA", "text": "Good"},
                    {"type": "ALPHA", "text": ""},
                ]
            }
        )
        FakeStructuredLLM.behavior = lambda prompt, llm, output_model: (
            _ for _ in ()
        ).throw(handler_mod.StructuredLLMError("schema validation failed", raw))
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM):
            lenient_partial = await handler._llm_extract_concepts_batch(
                "some text", llm=FakeLLM(), attempt=1, source="src-lenient-blank"
            )
        assert lenient_partial["status"] == "error", lenient_partial
        assert "dropped=1" in (lenient_partial.get("reason") or ""), lenient_partial
        print("PASS blank and invalid items follow existing rules")

    # ------------------------------------------------------------------
    # Length-limit split and failure/no-store behavior
    # ------------------------------------------------------------------

    async def test_concepts_batch_returns_length_limit_status():
        reset_fake()
        handler_mod = _load_handler_module()
        handler = _make_handler()
        FakeStructuredLLM.behavior = lambda prompt, llm, output_model: (
            _ for _ in ()
        ).throw(handler_mod.StructuredLLMError("output length limit exceeded", ""))
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM):
            outcome = await handler._llm_extract_concepts_batch(
                "some text", llm=FakeLLM(), attempt=1, source="src-limit"
            )
        assert outcome["status"] == "length_limit", outcome
        assert "length limit" in (outcome.get("reason") or "").lower(), outcome
        print("PASS concepts batch returns length_limit status")

    async def test_length_limit_split_for_concepts_only():
        reset_fake()
        handler_mod = _load_handler_module()
        handler = _make_handler(
            concept_extraction_min_split_chars=5,
            concept_extraction_max_split_depth=4,
            concept_extraction_batch_chars=3000,
            concept_extraction_max_batches=4,
        )
        points = [
            make_point("p0", "ALPHA_MARKER text", {"chunk_index": 0}),
            make_point("p1", "BETA_MARKER text", {"chunk_index": 1}),
        ]
        batches = make_batches(handler, points)
        assert len(batches) == 1, batches
        calls = []

        def behavior(prompt, llm, output_model):
            calls.append(prompt)
            has_alpha = "ALPHA_MARKER" in prompt
            has_beta = "BETA_MARKER" in prompt
            if has_alpha and has_beta:
                raise handler_mod.StructuredLLMError(
                    "output length limit exceeded", ""
                )
            if has_alpha:
                return _fake_result([{"type": "ALPHA", "text": "Alpha"}])
            if has_beta:
                return _fake_result([{"type": "BETA", "text": "Beta"}])
            raise AssertionError("unexpected prompt")

        FakeStructuredLLM.behavior = behavior
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM):
            outcome = await handler._extract_concepts_in_batches(
                batches, points, llm=FakeLLM(), attempt=1, source="src-split"
            )
        assert outcome["status"] == "done", outcome
        assert [c["text"] for c in outcome["concepts"]] == [
            "Alpha",
            "Beta",
        ], outcome
        assert len(calls) == 3, calls
        assert handler._concept_timeout_factors == {}, handler._concept_timeout_factors
        print("PASS length-limit split for concepts-only")

    async def test_split_runner_uses_extract_fn_recursively():
        handler = _make_handler(
            concept_extraction_min_split_chars=2,
            concept_extraction_max_split_depth=4,
        )
        calls = []

        async def extract_fn(text, *, llm, attempt=1, source=None):
            calls.append(text)
            if text == "left\n\nright":
                return {"status": "length_limit", "reason": "length limit"}
            return {
                "status": "done",
                "concepts": [{"type": "ALPHA", "text": text}],
                "relations": [],
            }

        outcome = await handler._run_extraction_batch_with_split(
            ["left", "right"],
            llm=object(),
            attempt=1,
            source="src-fn",
            extract_fn=extract_fn,
        )
        assert outcome["status"] == "done", outcome
        assert calls == ["left\n\nright", "left", "right"], calls
        assert [c["text"] for c in outcome["concepts"]] == [
            "left",
            "right",
        ], outcome
        print("PASS split runner uses extract_fn recursively")

    async def test_no_store_call_and_batch_failure_no_partial_store():
        reset_fake()
        handler_mod = _load_handler_module()
        handler = _make_handler(
            concept_extraction_batch_chars=30,
            concept_extraction_max_batches=4,
            concept_extraction_batch_overlap_chars=0,
        )
        points = [
            make_point("p0", "BATCH_ONE_MARKER " + "x" * 40, {"chunk_index": 0}),
            make_point("p1", "BATCH_TWO_MARKER " + "y" * 40, {"chunk_index": 1}),
        ]
        batches = make_batches(handler, points)
        assert len(batches) == 2, batches
        store_calls = []

        async def fake_store(*args, **kwargs):
            store_calls.append((args, kwargs))

        handler._store_concept_relations = fake_store

        # Batch 2 transient failure -> not_ready, no store.
        def not_ready_behavior(prompt, llm, output_model):
            if "BATCH_ONE_MARKER" in prompt:
                return _fake_result([{"type": "ALPHA", "text": "Alpha"}])
            raise handler_mod.StructuredLLMError("connection reset", "")

        FakeStructuredLLM.behavior = not_ready_behavior
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM):
            not_ready = await handler._extract_concepts_in_batches(
                batches, points, llm=FakeLLM(), attempt=1, source="src-nr"
            )
        assert not_ready["status"] == "not_ready", not_ready
        assert store_calls == [], store_calls

        # Batch 2 terminal unparsable failure (attempt 2) -> error, no store.
        reset_fake()

        def error_behavior(prompt, llm, output_model):
            if "BATCH_ONE_MARKER" in prompt:
                return _fake_result([{"type": "ALPHA", "text": "Alpha"}])
            raise handler_mod.StructuredLLMError(
                "schema validation failed", "not json at all"
            )

        FakeStructuredLLM.behavior = error_behavior
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM):
            error = await handler._extract_concepts_in_batches(
                batches, points, llm=FakeLLM(), attempt=2, source="src-err"
            )
        assert error["status"] == "error", error
        assert "unparsable" in (error.get("reason") or ""), error
        assert store_calls == [], store_calls
        print("PASS no store call and batch failure leaves no partial store")

    TESTS = [
        test_batch1_then_batch2_known_feedback_and_ordered_merge,
        test_known_concepts_capped_in_importance_order,
        test_merge_aliases_type_resolution_longest_definition_provenance,
        test_importance_truncation_preserves_order_and_warns,
        test_blank_and_invalid_items_follow_existing_rules,
        test_concepts_batch_returns_length_limit_status,
        test_length_limit_split_for_concepts_only,
        test_split_runner_uses_extract_fn_recursively,
        test_no_store_call_and_batch_failure_no_partial_store,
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
    print(f"\ntest_concept_batch_stage: {len(TESTS) - failed}/{len(TESTS)} passed")
    raise SystemExit(1 if failed else 0)
