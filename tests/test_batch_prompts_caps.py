"""Batch extraction prompts, capped output models, importance ordering and max_tokens guard (Todo 3).

Pins the Todo 3 contract of the llm-concept-relation-batching plan:

- ``CONCEPT_BATCH_EXTRACTION_TEMPLATE`` carries concept definitions, importance
  guidance, the explicit max-concepts cap, batch scope, descending-importance
  order and the known-concepts list with the only-new/canonical-name rule;
- ``RELATION_GROUP_EXTRACTION_TEMPLATE`` carries concept/relation definitions,
  importance guidance, the explicit max-relations cap, group concepts, bounded
  text snippets, group scope and descending-importance order;
- ``CONCEPT_RELATIONS_DEFAULT_TEMPLATES`` + prompt-mode helpers treat
  None/empty/known default templates as ``"default"`` and any other prompt as
  ``"custom"`` (whitespace-normalized);
- ``_build_llm_output_model(kind=...)`` builds capped concepts-only and
  relations-only models whose JSON schema exposes ``maxItems`` while the
  combined model stays unbounded;
- post-parse cap enforcement truncates in order with a warning on BOTH the
  native and lenient paths for default prompt mode, and does NOT item-cap a
  custom prompt;
- the per-call ``max_tokens`` guard reaches the actual LLM kwargs without
  mutating the agent's global LLM, and a provider rejection retries once
  without the guard (or returns a truthful error);
- the concept fingerprint moves when the prompt changes.

Standalone script (plugin rules): the host imports every ``.py`` under the
plugin folder, so the ENTIRE body lives inside ``if __name__ == "__main__":``
and importing this file executes zero code. Run it as a plain script from the
host checkout:

    cd ../grinning-cat-core
    .venv/bin/python /path/to/cat-graphrag/tests/test_batch_prompts_caps.py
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

    from pydantic import ValidationError

    PLUGIN_DIR = Path(__file__).resolve().parent.parent
    PACKAGE = "_mygraph_batch_prompts_caps"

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

        def __init__(self, reject_max_tokens=False):
            self.reject_max_tokens = reject_max_tokens
            self.structured_kwargs = None
            self.bind_kwargs = None
            self.structured_calls = []

        def with_structured_output(self, output_model, **kwargs):
            self.structured_calls.append(dict(kwargs))
            if self.reject_max_tokens and "max_tokens" in kwargs:
                raise TypeError("unexpected keyword argument 'max_tokens'")
            self.structured_kwargs = kwargs
            return self

        def bind(self, **kwargs):
            self.bind_kwargs = kwargs
            if self.reject_max_tokens and "max_tokens" in kwargs:
                raise TypeError("unexpected keyword argument 'max_tokens'")
            return self

    class FakeStructuredLLM:
        behavior: Any = None
        calls = 0
        prompts = []
        views = []

        async def run(self, prompt, llm, output_model):
            type(self).calls += 1
            type(self).prompts.append(prompt)
            type(self).views.append(llm)
            return type(self).behavior(llm, output_model)

    def reset_fake():
        FakeStructuredLLM.behavior = None
        FakeStructuredLLM.calls = 0
        FakeStructuredLLM.prompts = []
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
        handler.agent_id = "agent_test"
        return handler

    def _product(n_concepts=3, n_relations=2):
        concepts = [
            {"type": "ALPHA", "text": f"Concept{i}"}
            for i in range(1, n_concepts + 1)
        ]
        relations = [
            {
                "type": "LINKS",
                "origin": f"Concept{i}",
                "destination": f"Concept{i + 1}",
                "text": f"Relation {i}",
            }
            for i in range(1, n_relations + 1)
        ]
        return {"concepts": concepts, "relations": relations}

    def _fixed_llm(handler, identity):
        async def _identity():
            return identity

        handler._resolve_agent_llm_identity = _identity
        return handler

    # ------------------------------------------------------------------
    # Prompt templates
    # ------------------------------------------------------------------

    def test_concept_batch_template_contract():
        handler_mod = _load_handler_module()
        template = handler_mod.CONCEPT_BATCH_EXTRACTION_TEMPLATE
        for placeholder in (
            "{concept_definitions}",
            "{importance_guidance}",
            "{max_concepts}",
            "{known_concepts}",
            "{batch_scope}",
            "{text}",
        ):
            assert placeholder in template, placeholder
        lowered = template.lower()
        assert "descending importance" in lowered
        assert "at most {max_concepts}" in lowered
        assert "batch scope" in lowered
        assert "only new concepts" in lowered
        assert "canonical name" in lowered and "synonym" in lowered
        rendered = (
            template.replace("{concept_definitions}", "DEFINITION: a defined term")
            .replace("{importance_guidance}", "Importance: central concepts first.")
            .replace("{max_concepts}", "25")
            .replace("{known_concepts}", "Algebra (DEFINITION)")
            .replace("{batch_scope}", "batch 1 of 4")
            .replace("{text}", "Some batch text.")
        )
        assert "DEFINITION: a defined term" in rendered
        assert "Importance: central concepts first." in rendered
        assert "25" in rendered
        assert "Algebra (DEFINITION)" in rendered
        assert "batch 1 of 4" in rendered
        assert "Some batch text." in rendered
        print("PASS concept batch template contract")

    def test_relation_group_template_contract():
        handler_mod = _load_handler_module()
        template = handler_mod.RELATION_GROUP_EXTRACTION_TEMPLATE
        for placeholder in (
            "{concept_definitions}",
            "{relation_definitions}",
            "{importance_guidance}",
            "{max_relations}",
            "{group_concepts}",
            "{text_snippets}",
            "{group_scope}",
        ):
            assert placeholder in template, placeholder
        lowered = template.lower()
        assert "descending importance" in lowered
        assert "at most {max_relations}" in lowered
        assert "group scope" in lowered
        assert "concepts in this group" in lowered
        assert "text snippets" in lowered
        rendered = (
            template.replace("{concept_definitions}", "DEFINITION: a defined term")
            .replace("{relation_definitions}", "LINKS: connects two concepts")
            .replace("{importance_guidance}", "Importance: causal relations first.")
            .replace("{max_relations}", "50")
            .replace("{group_concepts}", "Algebra (DEFINITION)")
            .replace("{text_snippets}", "Bounded snippet text.")
            .replace("{group_scope}", "group 1 of 3")
        )
        assert "DEFINITION: a defined term" in rendered
        assert "LINKS: connects two concepts" in rendered
        assert "Importance: causal relations first." in rendered
        assert "50" in rendered
        assert "Algebra (DEFINITION)" in rendered
        assert "Bounded snippet text." in rendered
        assert "group 1 of 3" in rendered
        print("PASS relation group template contract")

    # ------------------------------------------------------------------
    # Output models
    # ------------------------------------------------------------------

    def test_output_models_carry_caps_and_max_items():
        handler = _make_handler(
            concept_extraction_max_concepts_per_batch=7,
            concept_relation_max_per_call=9,
        )
        concepts_model = handler._build_llm_output_model("concepts")
        relations_model = handler._build_llm_output_model("relations")
        combined_model = handler._build_llm_output_model()
        assert concepts_model.__name__ == "ConceptBatchOutput"
        assert relations_model.__name__ == "RelationGroupOutput"
        assert combined_model.__name__ == "ExtractionResult"

        concepts_schema = concepts_model.model_json_schema()
        relations_schema = relations_model.model_json_schema()
        combined_schema = combined_model.model_json_schema()
        assert concepts_schema["properties"]["concepts"]["maxItems"] == 7
        assert relations_schema["properties"]["relations"]["maxItems"] == 9
        assert "maxItems" not in combined_schema["properties"]["concepts"]
        assert "maxItems" not in combined_schema["properties"]["relations"]

        concepts_model(concepts=[{"type": "ALPHA", "text": "A"}])
        relations_model(
            relations=[
                {
                    "type": "LINKS",
                    "origin": "A",
                    "destination": "B",
                    "text": "A links B",
                }
            ]
        )
        try:
            concepts_model(
                concepts=[{"type": "ALPHA", "text": f"C{i}"} for i in range(8)]
            )
        except ValidationError:
            pass
        else:
            raise AssertionError("concepts model must reject more than max_length items")
        try:
            relations_model(
                relations=[
                    {
                        "type": "LINKS",
                        "origin": f"C{i}",
                        "destination": f"C{i + 1}",
                        "text": "link",
                    }
                    for i in range(10)
                ]
            )
        except ValidationError:
            pass
        else:
            raise AssertionError("relations model must reject more than max_length items")
        # The combined model stays unbounded for custom prompts.
        combined_model(
            concepts=[{"type": "ALPHA", "text": f"C{i}"} for i in range(8)],
            relations=[
                {
                    "type": "LINKS",
                    "origin": f"C{i}",
                    "destination": f"C{i + 1}",
                    "text": "link",
                }
                for i in range(10)
            ],
        )
        try:
            handler._build_llm_output_model("bogus")
        except ValueError:
            pass
        else:
            raise AssertionError("unknown output model kind must raise ValueError")
        print("PASS output models carry caps and maxItems")

    # ------------------------------------------------------------------
    # Post-parse cap enforcement
    # ------------------------------------------------------------------

    async def test_native_over_cap_truncates_in_order_with_warning():
        reset_fake()
        handler_mod = _load_handler_module()
        handler = _make_handler(
            concept_extraction_max_concepts_per_batch=2,
            concept_relation_max_per_call=1,
        )
        product = _product(3, 2)
        FakeStructuredLLM.behavior = lambda llm, output_model: FakeResult(
            product, json.dumps(product)
        )
        recorder = LogRecorder()
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM), patch.object(
            handler_mod, "log", recorder
        ):
            outcome = await handler._llm_extract_relations_impl(
                "some text", llm=FakeLLM(), attempt=1, source="src-native"
            )
        assert outcome["status"] == "done", outcome
        assert [c["text"] for c in outcome["concepts"]] == ["Concept1", "Concept2"]
        assert [r["origin"] for r in outcome["relations"]] == ["Concept1"]
        assert any(
            "Truncating" in w and "concepts" in w and "src-native" in w
            for w in recorder.warnings
        ), recorder.warnings
        assert any(
            "Truncating" in w and "relations" in w and "src-native" in w
            for w in recorder.warnings
        ), recorder.warnings
        print("PASS native over-cap output truncates in order with warning")

    async def test_lenient_over_cap_truncates_in_order_with_warning():
        reset_fake()
        handler_mod = _load_handler_module()
        handler = _make_handler(
            concept_extraction_max_concepts_per_batch=2,
            concept_relation_max_per_call=1,
        )
        product = _product(3, 2)
        raw = json.dumps(product)
        FakeStructuredLLM.behavior = lambda llm, output_model: (_ for _ in ()).throw(
            handler_mod.StructuredLLMError("schema validation failed", raw)
        )
        recorder = LogRecorder()
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM), patch.object(
            handler_mod, "log", recorder
        ):
            outcome = await handler._llm_extract_relations_impl(
                "some text", llm=FakeLLM(), attempt=1, source="src-lenient"
            )
        assert outcome["status"] == "done", outcome
        assert [c["text"] for c in outcome["concepts"]] == ["Concept1", "Concept2"]
        assert [r["origin"] for r in outcome["relations"]] == ["Concept1"]
        assert any(
            "Truncating" in w and "concepts" in w and "src-lenient" in w
            for w in recorder.warnings
        ), recorder.warnings
        assert any(
            "Truncating" in w and "relations" in w and "src-lenient" in w
            for w in recorder.warnings
        ), recorder.warnings
        print("PASS lenient over-cap output truncates in order with warning")

    async def test_known_default_prompt_uses_default_caps():
        reset_fake()
        handler_mod = _load_handler_module()
        handler = _make_handler(
            concept_relations_prompt=handler_mod.CONCEPT_RELATIONS_EXTRACTION_TEMPLATE,
            concept_extraction_max_concepts_per_batch=2,
            concept_relation_max_per_call=1,
        )
        product = _product(3, 2)
        FakeStructuredLLM.behavior = lambda llm, output_model: FakeResult(
            product, json.dumps(product)
        )
        recorder = LogRecorder()
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM), patch.object(
            handler_mod, "log", recorder
        ):
            outcome = await handler._llm_extract_relations_impl(
                "some text", llm=FakeLLM(), attempt=1, source="src-known-default"
            )
        assert outcome["status"] == "done", outcome
        assert len(outcome["concepts"]) == 2
        assert len(outcome["relations"]) == 1
        assert any("Truncating" in w for w in recorder.warnings), recorder.warnings
        print("PASS known default prompt uses default caps")

    async def test_custom_prompt_mode_does_not_item_cap():
        reset_fake()
        handler_mod = _load_handler_module()
        handler = _make_handler(
            concept_relations_prompt=(
                "Custom extraction prompt.\n{concept_definitions}\n"
                "{relation_definitions}\n{text}"
            ),
            concept_extraction_max_concepts_per_batch=2,
            concept_relation_max_per_call=1,
            concept_extraction_max_output_tokens=1234,
        )
        product = _product(3, 2)
        FakeStructuredLLM.behavior = lambda llm, output_model: FakeResult(
            product, json.dumps(product)
        )
        recorder = LogRecorder()
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM), patch.object(
            handler_mod, "log", recorder
        ):
            outcome = await handler._llm_extract_relations_impl(
                "some text", llm=FakeLLM(), attempt=1, source="src-custom"
            )
        assert outcome["status"] == "done", outcome
        assert len(outcome["concepts"]) == 3, outcome
        assert len(outcome["relations"]) == 2, outcome
        assert not any("Truncating" in w for w in recorder.warnings), recorder.warnings
        assert FakeStructuredLLM.prompts[0].startswith("Custom extraction prompt.")
        assert "some text" in FakeStructuredLLM.prompts[0]
        assert FakeStructuredLLM.views[0].call_kwargs.get("max_tokens") == 1234
        print("PASS custom prompt mode does not item-cap")

    # ------------------------------------------------------------------
    # max_tokens guard and provider fallback
    # ------------------------------------------------------------------

    def test_extraction_call_kwargs_and_without_streaming_carry_max_tokens():
        handler_mod = _load_handler_module()
        llm = FakeLLM()
        kwargs = handler_mod._extraction_call_kwargs(llm, max_tokens=4321)
        assert kwargs["stream"] is False
        assert kwargs["max_tokens"] == 4321
        assert kwargs["extra_body"] == {"reasoning": {"enabled": False}}
        assert handler_mod._extraction_call_kwargs(llm) == {
            "stream": False,
            "extra_body": {"reasoning": {"enabled": False}},
        }
        view = handler_mod._without_streaming(llm, max_tokens=4321)
        assert view.call_kwargs["max_tokens"] == 4321
        assert view.call_kwargs["stream"] is False
        assert llm.streaming is True
        assert llm.extra_body is None
        assert llm.reasoning is None

        class NonNativeLLM:
            streaming = True
            extra_body = None
            reasoning = None
            model_fields = {"extra_body": None, "reasoning": None}
            openai_api_base = "https://openrouter.ai/api/v1"

            def __init__(self):
                self.bind_kwargs = None

            def bind(self, **kwargs):
                self.bind_kwargs = kwargs
                return self

        non_native = NonNativeLLM()
        bound = handler_mod._without_streaming(non_native, max_tokens=4321)
        assert bound.bind_kwargs["max_tokens"] == 4321
        assert bound.bind_kwargs["stream"] is False
        assert non_native.extra_body is None
        print("PASS extraction call kwargs and without_streaming carry max_tokens")

    async def test_max_tokens_reaches_fake_llm_kwargs_without_mutating_global():
        reset_fake()
        handler_mod = _load_handler_module()
        handler = _make_handler(concept_extraction_max_output_tokens=1234)
        product = _product(1, 1)
        llm = FakeLLM()

        def behavior(view, output_model):
            view.with_structured_output(output_model)
            return FakeResult(product, json.dumps(product))

        FakeStructuredLLM.behavior = behavior
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM):
            outcome = await handler._llm_extract_relations_impl(
                "some text", llm=llm, attempt=1, source="src-guard"
            )
        assert outcome["status"] == "done", outcome
        assert llm.structured_kwargs is not None
        assert llm.structured_kwargs["max_tokens"] == 1234
        assert llm.structured_kwargs["stream"] is False
        assert llm.structured_kwargs["extra_body"] == {
            "reasoning": {"enabled": False}
        }
        assert llm.streaming is True, "global LLM was mutated"
        assert llm.extra_body is None, "global LLM extra_body was mutated"
        assert llm.reasoning is None, "global LLM reasoning was mutated"
        print("PASS max_tokens reaches fake LLM kwargs without mutating global LLM")

    async def test_provider_type_error_rejection_retries_once_without_guard():
        reset_fake()
        handler_mod = _load_handler_module()
        handler = _make_handler(concept_extraction_max_output_tokens=1234)
        product = _product(1, 1)
        llm = FakeLLM(reject_max_tokens=True)

        def behavior(view, output_model):
            view.with_structured_output(output_model)
            return FakeResult(product, json.dumps(product))

        FakeStructuredLLM.behavior = behavior
        recorder = LogRecorder()
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM), patch.object(
            handler_mod, "log", recorder
        ):
            outcome = await handler._llm_extract_relations_impl(
                "some text", llm=llm, attempt=1, source="src-reject-type"
            )
        assert outcome["status"] == "done", outcome
        assert FakeStructuredLLM.calls == 2, FakeStructuredLLM.calls
        assert FakeStructuredLLM.views[0].call_kwargs.get("max_tokens") == 1234
        assert "max_tokens" not in FakeStructuredLLM.views[1].call_kwargs
        assert any("max_tokens" in w for w in recorder.warnings), recorder.warnings
        assert llm.streaming is True
        print("PASS provider TypeError rejection retries once without max_tokens")

    async def test_provider_structured_error_rejection_retries_once_without_guard():
        reset_fake()
        handler_mod = _load_handler_module()
        handler = _make_handler(concept_extraction_max_output_tokens=1234)
        product = _product(1, 1)

        def behavior(view, output_model):
            if view.call_kwargs.get("max_tokens") is not None:
                raise handler_mod.StructuredLLMError(
                    "Native structured output failed: Unsupported parameter: "
                    "'max_tokens' is not supported with this model. "
                    "Use 'max_completion_tokens' instead.",
                    "",
                )
            return FakeResult(product, json.dumps(product))

        FakeStructuredLLM.behavior = behavior
        recorder = LogRecorder()
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM), patch.object(
            handler_mod, "log", recorder
        ):
            outcome = await handler._llm_extract_relations_impl(
                "some text", llm=FakeLLM(), attempt=1, source="src-reject-structured"
            )
        assert outcome["status"] == "done", outcome
        assert FakeStructuredLLM.calls == 2, FakeStructuredLLM.calls
        assert FakeStructuredLLM.views[0].call_kwargs.get("max_tokens") == 1234
        assert "max_tokens" not in FakeStructuredLLM.views[1].call_kwargs
        assert any("max_tokens" in w for w in recorder.warnings), recorder.warnings
        print("PASS provider StructuredLLMError rejection retries once without max_tokens")

    async def test_provider_rejection_retry_failure_is_truthful_error():
        reset_fake()
        handler_mod = _load_handler_module()
        handler = _make_handler(concept_extraction_max_output_tokens=1234)

        def behavior(view, output_model):
            if view.call_kwargs.get("max_tokens") is not None:
                raise handler_mod.StructuredLLMError(
                    "Native structured output failed: max_tokens is not supported",
                    "",
                )
            raise handler_mod.StructuredLLMError(
                "schema validation failed", "not json at all"
            )

        FakeStructuredLLM.behavior = behavior
        recorder = LogRecorder()
        with patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM), patch.object(
            handler_mod, "log", recorder
        ):
            outcome = await handler._llm_extract_relations_impl(
                "some text", llm=FakeLLM(), attempt=2, source="src-reject-fail"
            )
        assert outcome["status"] == "error", outcome
        assert outcome["status"] != "done", outcome
        assert "unparsable" in (outcome.get("reason") or ""), outcome
        assert FakeStructuredLLM.calls == 2, FakeStructuredLLM.calls
        assert FakeStructuredLLM.views[0].call_kwargs.get("max_tokens") == 1234
        assert "max_tokens" not in FakeStructuredLLM.views[1].call_kwargs
        print("PASS provider rejection retry failure returns truthful error")

    # ------------------------------------------------------------------
    # Prompt mode detection and fingerprint
    # ------------------------------------------------------------------

    def test_prompt_mode_detection_default_legacy_custom():
        handler_mod = _load_handler_module()
        default_template = handler_mod.CONCEPT_RELATIONS_EXTRACTION_TEMPLATE
        assert default_template in handler_mod.CONCEPT_RELATIONS_DEFAULT_TEMPLATES
        assert handler_mod._concept_relations_prompt_mode(None) == "default"
        assert handler_mod._concept_relations_prompt_mode("") == "default"
        assert handler_mod._concept_relations_prompt_mode("   \n\t ") == "default"
        assert handler_mod._concept_relations_prompt_mode(default_template) == "default"
        assert (
            handler_mod._concept_relations_prompt_mode(default_template + "\n\n")
            == "default"
        )
        whitespace_variant = "  " + default_template.replace("\n", "\n  ") + "  "
        assert handler_mod._concept_relations_prompt_mode(whitespace_variant) == "default"
        assert handler_mod._is_default_concept_relations_prompt(default_template) is True
        assert handler_mod._is_default_concept_relations_prompt(None) is True
        assert handler_mod._is_default_concept_relations_prompt("Extract the concepts.") is False
        assert handler_mod._concept_relations_prompt_mode("Extract the concepts.") == "custom"

        # A known legacy/alternate default template is recognized as default too.
        legacy = "Legacy default template {concept_definitions} {relation_definitions} {text}"
        original = handler_mod.CONCEPT_RELATIONS_DEFAULT_TEMPLATES
        try:
            setattr(
                handler_mod,
                "CONCEPT_RELATIONS_DEFAULT_TEMPLATES",
                (default_template, legacy),
            )
            assert handler_mod._is_default_concept_relations_prompt(legacy) is True
            assert handler_mod._concept_relations_prompt_mode(legacy) == "default"
            assert (
                handler_mod._concept_relations_prompt_mode(legacy + "\n")
                == "default"
            )
        finally:
            setattr(handler_mod, "CONCEPT_RELATIONS_DEFAULT_TEMPLATES", original)
        print("PASS prompt mode detection default/legacy/custom")

    def test_fingerprint_changes_when_prompt_changes():
        async def _run():
            base = _fixed_llm(_make_handler(), "LLM:model")
            custom = _fixed_llm(
                _make_handler(concept_relations_prompt="Extract the concepts differently."),
                "LLM:model",
            )
            same_custom = _fixed_llm(
                _make_handler(concept_relations_prompt="Extract the concepts differently."),
                "LLM:model",
            )
            base_fp = await base._concept_fingerprint()
            custom_fp = await custom._concept_fingerprint()
            assert custom_fp != base_fp
            assert await same_custom._concept_fingerprint() == custom_fp

        asyncio.run(_run())
        print("PASS fingerprint changes when prompt changes")

    TESTS = [
        test_concept_batch_template_contract,
        test_relation_group_template_contract,
        test_output_models_carry_caps_and_max_items,
        test_native_over_cap_truncates_in_order_with_warning,
        test_lenient_over_cap_truncates_in_order_with_warning,
        test_known_default_prompt_uses_default_caps,
        test_custom_prompt_mode_does_not_item_cap,
        test_extraction_call_kwargs_and_without_streaming_carry_max_tokens,
        test_max_tokens_reaches_fake_llm_kwargs_without_mutating_global,
        test_provider_type_error_rejection_retries_once_without_guard,
        test_provider_structured_error_rejection_retries_once_without_guard,
        test_provider_rejection_retry_failure_is_truthful_error,
        test_prompt_mode_detection_default_legacy_custom,
        test_fingerprint_changes_when_prompt_changes,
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
    print(f"\ntest_batch_prompts_caps: {len(TESTS) - failed}/{len(TESTS)} passed")
    raise SystemExit(1 if failed else 0)
