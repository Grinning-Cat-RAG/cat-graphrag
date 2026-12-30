"""Provider length-limit detection and recursive batch splitting (Todo 4).

Pins the Todo 4 contract of the llm-concept-relation-batching plan:

- ``_is_length_limit_error`` detects provider length-limit signals from error
  messages, error attributes (``finish_reason``/usage/completion tokens) and
  truncated concepts/relations JSON raw text, while never classifying timeouts,
  arbitrary malformed non-length JSON or ``max_tokens``-unsupported rejections;
- ``_llm_extract_relations_impl`` returns the internal ``length_limit`` status
  before the empty-raw/lenient branches and before timeout/transient mapping;
- ``_llm_extract_relations`` never clears or increments the per-source timeout
  factor on ``length_limit``;
- ``_run_extraction_batch_with_split`` splits at point, paragraph, sentence and
  character boundaries, respects min-split-chars/max-split-depth, merges
  successful children in order and never exposes ``length_limit`` to the phase
  boundary (terminal -> ``error``, child ``not_ready``/``error`` propagate);
- ``_extract_concept_relations`` uses the split-aware runner, merges the halves
  and stores once; a single chunk below min/depth is a truthful error;
- malformed non-length JSON follows the existing not_ready/error mapping.

Standalone script (plugin rules): the host imports every ``.py`` under the
plugin folder, so the ENTIRE body lives inside ``if __name__ == "__main__":``
and importing this file executes zero code. Run it as a plain script from the
host checkout:

    cd ../grinning-cat-core
    .venv/bin/python /path/to/cat-graphrag/tests/test_length_limit_split.py
"""


if __name__ == "__main__":
    import asyncio
    import importlib
    import importlib.util
    import json
    import os
    import sys
    import traceback
    import types
    from typing import Any
    from unittest.mock import patch

    TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
    REPO_ROOT = os.path.dirname(TESTS_DIR)

    def _load_kg_harness():
        """Reuse the import-safe stub set from the sibling standalone test."""
        path = os.path.join(TESTS_DIR, "test_kg_master_switch.py")
        spec = importlib.util.spec_from_file_location(
            "_kg_stub_harness_lengthlimit", path
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module._install_stubs()
        return module

    _load_kg_harness()

    _pkg = types.ModuleType("catgraphrag_lengthlimittest")
    _pkg.__path__ = [REPO_ROOT]
    sys.modules["catgraphrag_lengthlimittest"] = _pkg
    graphrag_handler = importlib.import_module(
        "catgraphrag_lengthlimittest.graphrag_handler"
    )
    StructuredLLMError = graphrag_handler.StructuredLLMError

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
        handler.agent_id = "agent_lengthlimit"
        handler._generation = "v1"
        handler._names = handler._versioned_names("v1", "agent_lengthlimit")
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

    class FakeResult:
        def __init__(self, model, text):
            self.model = model
            self.text = text

    class FakeStructuredLLM:
        behavior: Any = None
        calls = 0
        prompts = []

        async def run(self, prompt, llm, output_model, system_prompt=None):
            type(self).calls += 1
            type(self).prompts.append(prompt)
            return type(self).behavior(prompt, llm, output_model)

    def reset_fake():
        FakeStructuredLLM.behavior = None
        FakeStructuredLLM.calls = 0
        FakeStructuredLLM.prompts = []

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def test_is_length_limit_error_true_cases():
        class FinishLengthError(Exception):
            finish_reason = "length"

        class UsageError(Exception):
            usage = {"completion_tokens": 8192}

        class CompletionTokensError(Exception):
            completion_tokens = 4096

        class NestedResponseError(Exception):
            response = {"finish_reason": "length"}

        true_errors = [
            StructuredLLMError("output length limit exceeded", ""),
            StructuredLLMError("length limit was reached", ""),
            StructuredLLMError("maximum context length is 128000 tokens", ""),
            StructuredLLMError("context length exceeded", ""),
            StructuredLLMError("token limit reached", ""),
            StructuredLLMError("too many tokens", ""),
            StructuredLLMError("max_tokens exceeded", ""),
            StructuredLLMError("max tokens reached", ""),
            StructuredLLMError("max_completion_tokens reached", ""),
            StructuredLLMError("completion tokens exceeded", ""),
            StructuredLLMError("finish_reason=length", ""),
            StructuredLLMError("finish_reason: length", ""),
            StructuredLLMError("response truncated", ""),
            StructuredLLMError("incomplete response", ""),
            StructuredLLMError(
                "Failed to parse LLM output as structured JSON",
                '{"concepts": [{"type": "CONCEPT", "text": "A"}], "relations": [',
            ),
            StructuredLLMError(
                "Failed to parse LLM output as structured JSON",
                '[{"subject": "A", "relation_type": "LINKS", "object": "B"',
            ),
            FinishLengthError("provider stopped"),
            UsageError("provider error"),
            CompletionTokensError("provider error"),
            NestedResponseError("provider error"),
            ValueError("max_tokens limit exceeded"),
        ]
        for error in true_errors:
            assert graphrag_handler._is_length_limit_error(error) is True, (
                type(error).__name__,
                str(error),
                getattr(error, "raw_text", ""),
            )
        print("PASS _is_length_limit_error true cases")

    def test_is_length_limit_error_false_cases():
        class FinishStopError(Exception):
            finish_reason = "stop"

        class ZeroUsageError(Exception):
            usage = {"completion_tokens": 0}

        false_errors = [
            StructuredLLMError("not json at all", "not json at all"),
            StructuredLLMError("schema validation failed", "not json at all"),
            StructuredLLMError("connection reset", ""),
            StructuredLLMError("rate limit exceeded", ""),
            StructuredLLMError("parse failed", '{"concepts": [1, 2,]}'),
            StructuredLLMError("parse failed", '{"foo": "bar"'),
            StructuredLLMError("parse failed", '{"concepts": []}'),
            StructuredLLMError(
                "Unsupported parameter: 'max_tokens' is not supported with this "
                "model. Use 'max_completion_tokens' instead.",
                "",
            ),
            StructuredLLMError("max_tokens is not supported", ""),
            TypeError("unexpected keyword argument 'max_tokens'"),
            TimeoutError("deadline exceeded"),
            TimeoutError("output length limit exceeded"),
            asyncio.TimeoutError(),
            FinishStopError("provider stopped"),
            ZeroUsageError("provider error"),
        ]
        for error in false_errors:
            assert graphrag_handler._is_length_limit_error(error) is False, (
                type(error).__name__,
                str(error),
                getattr(error, "raw_text", ""),
            )
        print("PASS _is_length_limit_error false cases")

    # ------------------------------------------------------------------
    # _llm_extract_relations_impl mapping
    # ------------------------------------------------------------------

    async def test_impl_returns_length_limit_before_not_ready_and_lenient():
        handler = make_handler()

        async def run_with_error(error, attempt=1, source="src-impl"):
            reset_fake()

            def behavior(prompt, llm, output_model):
                raise error

            FakeStructuredLLM.behavior = behavior
            with patch.object(graphrag_handler, "StructuredLLM", FakeStructuredLLM):
                return await handler._llm_extract_relations_impl(
                    "some text", llm=object(), attempt=attempt, source=source
                )

        empty_raw = await run_with_error(
            StructuredLLMError("output length limit exceeded", "")
        )
        assert empty_raw["status"] == "length_limit", empty_raw
        assert "length limit" in (empty_raw.get("reason") or "").lower(), empty_raw

        partial_json = await run_with_error(
            StructuredLLMError(
                "Failed to parse LLM output as structured JSON",
                '{"concepts": [{"type": "CONCEPT", "text": "A"}], "relations": [',
            )
        )
        assert partial_json["status"] == "length_limit", partial_json

        class ProviderLengthError(Exception):
            finish_reason = "length"

        generic = await run_with_error(
            ProviderLengthError("provider stopped"), source="src-generic"
        )
        assert generic["status"] == "length_limit", generic

        malformed = await run_with_error(
            StructuredLLMError("schema validation failed", "not json at all"),
            source="src-malformed",
        )
        assert malformed["status"] == "not_ready", malformed
        malformed_second = await run_with_error(
            StructuredLLMError("schema validation failed", "not json at all"),
            attempt=2,
            source="src-malformed",
        )
        assert malformed_second["status"] == "error", malformed_second
        assert "unparsable" in (malformed_second.get("reason") or ""), malformed_second

        timeout = await run_with_error(
            TimeoutError("deadline exceeded"), source="src-timeout"
        )
        assert timeout["status"] == "not_ready", timeout
        print("PASS impl maps length limits before not_ready/lenient/timeout")

    # ------------------------------------------------------------------
    # Recursive splitting
    # ------------------------------------------------------------------

    async def test_split_at_point_boundary():
        handler = make_handler(
            concept_extraction_min_split_chars=5,
            concept_extraction_max_split_depth=4,
        )
        calls = []

        async def fake_llm(text, llm=None, attempt=None, source=None):
            calls.append(text)
            if text == "point one\n\npoint two":
                return {"status": "length_limit", "reason": "length limit"}
            if text == "point one":
                return {
                    "status": "done",
                    "concepts": [{"type": "CONCEPT", "text": "One"}],
                    "relations": [
                        {
                            "type": "LINKS",
                            "origin": "One",
                            "destination": "Two",
                            "text": "r1",
                        }
                    ],
                }
            if text == "point two":
                return {
                    "status": "done",
                    "concepts": [{"type": "CONCEPT", "text": "Two"}],
                    "relations": [
                        {
                            "type": "LINKS",
                            "origin": "Two",
                            "destination": "One",
                            "text": "r2",
                        }
                    ],
                }
            raise AssertionError(f"unexpected text: {text!r}")

        handler._llm_extract_relations = fake_llm
        outcome = await handler._run_extraction_batch_with_split(
            ["point one", "point two"], llm=object(), attempt=1, source="src-point"
        )
        assert outcome["status"] == "done", outcome
        assert calls == ["point one\n\npoint two", "point one", "point two"], calls
        assert [c["text"] for c in outcome["concepts"]] == ["One", "Two"], outcome
        assert [r["text"] for r in outcome["relations"]] == ["r1", "r2"], outcome
        print("PASS split at point boundary")

    async def _run_single_text_split(text, expected_children):
        handler = make_handler(
            concept_extraction_min_split_chars=2,
            concept_extraction_max_split_depth=4,
        )
        calls = []

        async def fake_llm(candidate, llm=None, attempt=None, source=None):
            calls.append(candidate)
            if candidate == text:
                return {"status": "length_limit", "reason": "length limit"}
            return {
                "status": "done",
                "concepts": [{"type": "CONCEPT", "text": candidate}],
                "relations": [],
            }

        handler._llm_extract_relations = fake_llm
        outcome = await handler._run_extraction_batch_with_split(
            [text], llm=object(), attempt=1, source="src-split"
        )
        assert outcome["status"] == "done", outcome
        assert calls == [text] + list(expected_children), calls
        assert [c["text"] for c in outcome["concepts"]] == list(
            expected_children
        ), outcome

    async def test_split_at_paragraph_sentence_char():
        await _run_single_text_split(
            "alpha paragraph\n\nbeta paragraph",
            ["alpha paragraph", "beta paragraph"],
        )
        await _run_single_text_split(
            "First sentence. Second sentence.",
            ["First sentence.", "Second sentence."],
        )
        await _run_single_text_split(
            "First! Second?",
            ["First!", "Second?"],
        )
        await _run_single_text_split(
            "First? Second!",
            ["First?", "Second!"],
        )
        await _run_single_text_split(
            "line one\nline two",
            ["line one", "line two"],
        )
        await _run_single_text_split(
            "abcdefghij",
            ["abcde", "fghij"],
        )
        print("PASS split at paragraph/sentence/char")

    async def test_recursive_success():
        handler = make_handler(
            concept_extraction_min_split_chars=2,
            concept_extraction_max_split_depth=4,
        )
        points = ["AAAA", "BBBB", "CCCC", "DDDD"]
        full = "\n\n".join(points)
        first_half = "\n\n".join(points[:2])
        calls = []

        async def fake_llm(text, llm=None, attempt=None, source=None):
            calls.append(text)
            if text in (full, first_half):
                return {"status": "length_limit", "reason": "length limit"}
            concepts = [
                {"type": "CONCEPT", "text": marker}
                for marker in points
                if marker in text
            ]
            return {"status": "done", "concepts": concepts, "relations": []}

        handler._llm_extract_relations = fake_llm
        outcome = await handler._run_extraction_batch_with_split(
            points, llm=object(), attempt=1, source="src-recursive"
        )
        assert outcome["status"] == "done", outcome
        assert calls == [
            full,
            first_half,
            "AAAA",
            "BBBB",
            "CCCC\n\nDDDD",
        ], calls
        assert [c["text"] for c in outcome["concepts"]] == [
            "AAAA",
            "BBBB",
            "CCCC",
            "DDDD",
        ], outcome
        print("PASS recursive split success merges in order")

    async def test_min_chars_and_max_depth_terminal_error():
        handler = make_handler(
            concept_extraction_min_split_chars=50,
            concept_extraction_max_split_depth=4,
        )
        calls = []

        async def always_length_limit(text, llm=None, attempt=None, source=None):
            calls.append(text)
            return {"status": "length_limit", "reason": "length limit"}

        handler._llm_extract_relations = always_length_limit
        short_text = "x" * 40
        outcome = await handler._run_extraction_batch_with_split(
            [short_text], llm=object(), attempt=1, source="src-min"
        )
        assert outcome["status"] == "error", outcome
        assert outcome["status"] != "length_limit", outcome
        assert "min_split_chars=50" in (outcome.get("reason") or ""), outcome
        assert calls == [short_text], calls

        depth_handler = make_handler(
            concept_extraction_min_split_chars=1,
            concept_extraction_max_split_depth=1,
        )
        depth_calls = []

        async def depth_length_limit(text, llm=None, attempt=None, source=None):
            depth_calls.append(text)
            return {"status": "length_limit", "reason": "length limit"}

        depth_handler._llm_extract_relations = depth_length_limit
        depth_outcome = await depth_handler._run_extraction_batch_with_split(
            ["abcdefghij"], llm=object(), attempt=1, source="src-depth"
        )
        assert depth_outcome["status"] == "error", depth_outcome
        assert "max_split_depth=1" in (depth_outcome.get("reason") or ""), depth_outcome
        assert depth_calls == ["abcdefghij", "abcde"], depth_calls

        zero_handler = make_handler(
            concept_extraction_min_split_chars=1,
            concept_extraction_max_split_depth=0,
        )
        zero_calls = []

        async def zero_length_limit(text, llm=None, attempt=None, source=None):
            zero_calls.append(text)
            return {"status": "length_limit", "reason": "length limit"}

        zero_handler._llm_extract_relations = zero_length_limit
        zero_outcome = await zero_handler._run_extraction_batch_with_split(
            ["abcdefghij"], llm=object(), attempt=1, source="src-zero"
        )
        assert zero_outcome["status"] == "error", zero_outcome
        assert zero_calls == ["abcdefghij"], zero_calls
        print("PASS min chars and max depth terminal error")

    async def test_no_timeout_factor_increment():
        handler = make_handler()
        handler._concept_timeout_factors["src-limit"] = 2

        def behavior(prompt, llm, output_model):
            raise StructuredLLMError("output length limit exceeded", "")

        reset_fake()
        FakeStructuredLLM.behavior = behavior
        with patch.object(graphrag_handler, "StructuredLLM", FakeStructuredLLM):
            outcome = await handler._llm_extract_relations(
                "some text", llm=object(), attempt=1, source="src-limit"
            )
        assert outcome["status"] == "length_limit", outcome
        assert handler._concept_timeout_factors.get("src-limit") == 2, (
            handler._concept_timeout_factors
        )

        reset_fake()
        FakeStructuredLLM.behavior = behavior
        with patch.object(graphrag_handler, "StructuredLLM", FakeStructuredLLM):
            fresh = await handler._llm_extract_relations(
                "some text", llm=object(), attempt=1, source="src-fresh"
            )
        assert fresh["status"] == "length_limit", fresh
        assert "src-fresh" not in handler._concept_timeout_factors, (
            handler._concept_timeout_factors
        )
        print("PASS length limit never increments or clears timeout factor")

    async def test_internal_status_mapped_to_error_or_not_ready():
        handler = make_handler(
            concept_extraction_min_split_chars=2,
            concept_extraction_max_split_depth=4,
        )

        async def child_not_ready(text, llm=None, attempt=None, source=None):
            if text == "left\n\nright":
                return {"status": "length_limit", "reason": "length limit"}
            return {"status": "not_ready", "reason": "transient", "retry_after": 5}

        handler._llm_extract_relations = child_not_ready
        not_ready = await handler._run_extraction_batch_with_split(
            ["left", "right"], llm=object(), attempt=1, source="src-nr"
        )
        assert not_ready["status"] == "not_ready", not_ready
        assert not_ready["status"] != "length_limit", not_ready

        async def child_error(text, llm=None, attempt=None, source=None):
            if text == "left\n\nright":
                return {"status": "length_limit", "reason": "length limit"}
            return {"status": "error", "reason": "child failed"}

        handler._llm_extract_relations = child_error
        error = await handler._run_extraction_batch_with_split(
            ["left", "right"], llm=object(), attempt=1, source="src-err"
        )
        assert error["status"] == "error", error
        assert error["status"] != "length_limit", error
        assert "child failed" in (error.get("reason") or ""), error
        print("PASS internal length_limit maps to not_ready/error")

    # ------------------------------------------------------------------
    # _extract_concept_relations integration
    # ------------------------------------------------------------------

    async def test_extract_concept_relations_length_limit_then_success_merged_store_once():
        handler = make_handler(
            concept_extraction_min_split_chars=5,
            concept_extraction_max_split_depth=4,
            concept_extraction_batch_chars=3000,
            concept_extraction_max_batches=4,
        )
        points = [
            make_point("p0", "ALPHA_MARKER text", {"chunk_index": 0}),
            make_point("p1", "BETA_MARKER text", {"chunk_index": 1}),
        ]
        store_calls = []

        async def fake_store(*args, **kwargs):
            store_calls.append((args, kwargs))

        handler._store_concept_relations = fake_store

        def behavior(prompt, llm, output_model):
            has_alpha = "ALPHA_MARKER" in prompt
            has_beta = "BETA_MARKER" in prompt
            if has_alpha and has_beta:
                raise StructuredLLMError("output length limit exceeded", "")
            if has_alpha:
                product = {
                    "concepts": [{"type": "CONCEPT", "text": "Alpha"}],
                    "relations": [
                        {
                            "type": "LINKS",
                            "origin": "Alpha",
                            "destination": "Beta",
                            "text": "alpha-beta",
                        }
                    ],
                }
            elif has_beta:
                product = {
                    "concepts": [{"type": "CONCEPT", "text": "Beta"}],
                    "relations": [
                        {
                            "type": "LINKS",
                            "origin": "Beta",
                            "destination": "Alpha",
                            "text": "beta-alpha",
                        }
                    ],
                }
            else:
                raise AssertionError("unexpected prompt")
            return FakeResult(product, json.dumps(product))

        reset_fake()
        FakeStructuredLLM.behavior = behavior
        with patch.object(graphrag_handler, "StructuredLLM", FakeStructuredLLM):
            outcome = await handler._extract_concept_relations(
                "src.pdf", points, llm=object(), gen="gen-test"
            )
        assert outcome["status"] == "done", outcome
        assert outcome["processed"] == 2, outcome
        assert len(store_calls) == 1, store_calls
        stored = store_calls[0][0][1]
        assert [c["text"] for c in stored["concepts"]] == ["Alpha", "Beta"], stored
        assert [r["text"] for r in stored["relations"]] == [
            "alpha-beta",
            "beta-alpha",
        ], stored
        # Two-stage default path: Stage 1 splits the concept batch (1 + 2
        # children) and Stage 2 splits the relation group (1 + 2 children).
        assert FakeStructuredLLM.calls == 6, FakeStructuredLLM.calls
        assert handler._concept_timeout_factors == {}, handler._concept_timeout_factors
        print("PASS _extract_concept_relations splits, merges and stores once")

    async def test_extract_concept_relations_single_chunk_below_min_is_truthful_error():
        handler = make_handler(
            concept_extraction_min_split_chars=1000,
            concept_extraction_max_split_depth=4,
        )
        points = [make_point("p0", "short text", {"chunk_index": 0})]
        store_calls = []

        async def fake_store(*args, **kwargs):
            store_calls.append((args, kwargs))

        handler._store_concept_relations = fake_store

        def behavior(prompt, llm, output_model):
            raise StructuredLLMError("output length limit exceeded", "")

        reset_fake()
        FakeStructuredLLM.behavior = behavior
        with patch.object(graphrag_handler, "StructuredLLM", FakeStructuredLLM):
            outcome = await handler._extract_concept_relations(
                "short.pdf", points, llm=object(), gen="gen-test"
            )
        assert outcome["status"] == "error", outcome
        assert outcome["status"] != "length_limit", outcome
        assert "min_split_chars=1000" in (outcome.get("reason") or ""), outcome
        assert store_calls == [], store_calls
        assert FakeStructuredLLM.calls == 1, FakeStructuredLLM.calls
        print("PASS single chunk below min split is truthful error")

    async def test_extract_concept_relations_malformed_non_length_json_follows_existing_mapping():
        handler = make_handler()
        points = [make_point("p0", "some readable text", {"chunk_index": 0})]
        store_calls = []

        async def fake_store(*args, **kwargs):
            store_calls.append((args, kwargs))

        handler._store_concept_relations = fake_store

        def behavior(prompt, llm, output_model):
            raise StructuredLLMError("schema validation failed", "not json at all")

        reset_fake()
        FakeStructuredLLM.behavior = behavior
        with patch.object(graphrag_handler, "StructuredLLM", FakeStructuredLLM):
            first = await handler._extract_concept_relations(
                "bad.pdf", points, llm=object(), gen="gen-test"
            )
            second = await handler._extract_concept_relations(
                "bad.pdf", points, llm=object(), gen="gen-test"
            )
        assert first["status"] == "not_ready", first
        assert second["status"] == "error", second
        assert "not json at all" in (second.get("reason") or ""), second
        assert store_calls == [], store_calls
        print("PASS malformed non-length JSON follows existing mapping")

    TESTS = [
        test_is_length_limit_error_true_cases,
        test_is_length_limit_error_false_cases,
        test_impl_returns_length_limit_before_not_ready_and_lenient,
        test_split_at_point_boundary,
        test_split_at_paragraph_sentence_char,
        test_recursive_success,
        test_min_chars_and_max_depth_terminal_error,
        test_no_timeout_factor_increment,
        test_internal_status_mapped_to_error_or_not_ready,
        test_extract_concept_relations_length_limit_then_success_merged_store_once,
        test_extract_concept_relations_single_chunk_below_min_is_truthful_error,
        test_extract_concept_relations_malformed_non_length_json_follows_existing_mapping,
    ]

    failed = 0
    for test in TESTS:
        try:
            result = test()
            if asyncio.iscoroutine(result):
                asyncio.run(result)
        except Exception as exc:  # noqa: BLE001 - report every failure
            failed += 1
            traceback.print_exc()
            print(f"FAIL {test.__name__}: {exc}")
    print(f"\ntest_length_limit_split: {len(TESTS) - failed}/{len(TESTS)} passed")
    raise SystemExit(1 if failed else 0)
