"""Deterministic fake-LLM manual QA for the batched concept/relation pipeline (Todo 8).

Exercises the end-to-end batched pipeline without any real LLM, Neo4j or
Redis:

- multi-batch concept extraction and global merge;
- known-concept feedback passed to later batches;
- importance-order truncation to the per-batch cap;
- recursive length-limit split with merged children;
- per-batch adaptive timeout escalation (1x -> 2x -> 4x);
- resume after a simulated restart (new handler, persisted progress);
- custom prompt one-stage per-batch fallback (no injected caps/guidance);
- relation-group coverage over all global deduplicated concepts.

Standalone script (plugin rules): the host imports every ``.py`` under the
plugin folder, so the ENTIRE body lives inside ``if __name__ == "__main__":``
and importing this file executes zero code. Run it as a plain script from the
host checkout:

    cd ../grinning-cat-core
    .venv/bin/python /path/to/cat-graphrag/tests/test_batch_pipeline_manual_qa.py
"""


if __name__ == "__main__":
    import os

    # the real core refuses to load without these secrets: test-only values, never a running Cat's
    os.environ.setdefault("CAT_CRYPTO_KEY", "test_only_crypto_key_0123456789abcdef")
    os.environ.setdefault("CAT_CRYPTO_SALT", "test_only_crypto_salt_0123456789")
    os.environ.setdefault("CAT_JWT_SECRET", "test_only_jwt_secret_0123456789_abcdefghij")

    import asyncio
    import copy
    import importlib
    import json
    import sys
    import traceback
    import types
    from pathlib import Path
    from typing import Any
    from unittest.mock import patch

    PLUGIN_DIR = Path(__file__).resolve().parent.parent
    PACKAGE = "_mygraph_batch_pipeline_manual_qa"

    def _load_handler_module():
        module = sys.modules.get(PACKAGE)
        if module is None:
            package = types.ModuleType(PACKAGE)
            package.__path__ = [str(PLUGIN_DIR)]
            sys.modules[PACKAGE] = package
        return importlib.import_module(PACKAGE + ".graphrag_handler")

    from cat.db import crud as core_crud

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

    class FakeProgressStore:
        """In-memory stand-in for the core ``cat.db.crud`` JSON helpers."""

        def __init__(self):
            self.data = {}
            self.expires = {}
            self.store_calls = []
            self.deletes = []

        async def read_json_or_legacy_string(self, key, path="$"):
            value = self.data.get(key)
            return (copy.deepcopy(value), False) if value is not None else (None, False)

        async def store_json(self, key, value, expire=None):
            stored = json.loads(json.dumps(value, sort_keys=True))
            self.data[key] = stored
            self.expires[key] = expire
            self.store_calls.append((key, stored, expire))
            return stored

        async def delete(self, key, path="$"):
            self.deletes.append(key)
            self.data.pop(key, None)

    def patched_crud(store):
        return patch.multiple(
            core_crud,
            read_json_or_legacy_string=store.read_json_or_legacy_string,
            store_json=store.store_json,
            delete=store.delete,
        )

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

    def make_handler(fingerprint="fp-manual-qa", **overrides):
        handler_mod = _load_handler_module()
        kwargs = dict(
            neo4j_uri="bolt://fake",
            neo4j_user="u",
            neo4j_password="p",
            enable_entity_extraction=True,
            enable_concept_relations=True,
            concept_definitions="ALPHA: first\nBETA: second\nCONCEPT: generic",
            relation_definitions="LINKS: connects\nCAUSES: causes",
        )
        kwargs.update(overrides)
        handler = handler_mod.GraphRAGHandler(**kwargs)
        handler.agent_id = "agent_manual_qa"

        async def _fingerprint():
            return fingerprint

        handler._concept_fingerprint = _fingerprint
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

    def concept(text, ctype="ALPHA"):
        return {"type": ctype, "text": text, "_norm": text.casefold()}

    def relation(origin, destination, rtype="LINKS", text="rel"):
        return {
            "type": rtype,
            "origin": origin,
            "destination": destination,
            "text": text,
        }

    def fake_result(product):
        return FakeResult(product, json.dumps(product))

    def install_store(handler):
        stored = []

        async def fake_store(tenant_id, relations, **kwargs):
            stored.append(relations)

        handler._store_concept_relations = fake_store
        return stored

    # ------------------------------------------------------------------
    # Scenarios
    # ------------------------------------------------------------------

    async def test_multi_batch_merge_and_known_concept_feedback():
        reset_fake()
        handler_mod = _load_handler_module()
        store = FakeProgressStore()
        handler = make_handler(
            concept_extraction_batch_chars=30,
            concept_extraction_max_batches=4,
            concept_extraction_batch_overlap_chars=0,
            concept_extraction_max_concepts_per_batch=5,
            concept_extraction_known_concepts_max=10,
            concept_relation_group_concepts=2,
            concept_relation_group_overlap=0,
            concept_relation_max_calls=10,
        )
        points = [
            make_point("p0", "BATCH_ONE_MARKER " + "x" * 40, {"chunk_index": 0}),
            make_point("p1", "BATCH_TWO_MARKER " + "y" * 40, {"chunk_index": 1}),
        ]
        stored = install_store(handler)

        def behavior(prompt, llm, output_model):
            if output_model.__name__ == "ConceptBatchOutput":
                if "BATCH_ONE_MARKER" in prompt:
                    return fake_result(
                        {
                            "concepts": [
                                concept("Alpha"),
                                concept("Beta", "BETA"),
                            ]
                        }
                    )
                if "BATCH_TWO_MARKER" in prompt:
                    return fake_result(
                        {
                            "concepts": [
                                concept("Beta", "BETA"),
                                concept("Gamma"),
                            ]
                        }
                    )
                raise AssertionError("unexpected Stage 1 prompt")
            if output_model.__name__ == "RelationGroupOutput":
                if "group 1 of 2" in prompt:
                    return fake_result(
                        {"relations": [relation("Alpha", "Beta", "LINKS", "alpha-beta")]}
                    )
                if "group 2 of 2" in prompt:
                    return fake_result(
                        {"relations": [relation("Beta", "Gamma", "LINKS", "beta-gamma")]}
                    )
                raise AssertionError("unexpected Stage 2 prompt")
            raise AssertionError("unexpected output model")

        FakeStructuredLLM.behavior = behavior
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ):
            outcome = await handler._extract_concept_relations(
                "multi.pdf", points, llm=FakeLLM(), gen="gen-qa"
            )
        assert outcome["status"] == "done", outcome
        assert len(stored) == 1, stored
        assert [c["text"] for c in stored[0]["concepts"]] == [
            "Alpha",
            "Beta",
            "Gamma",
        ], stored[0]
        assert [r["text"] for r in stored[0]["relations"]] == [
            "alpha-beta",
            "beta-gamma",
        ], stored[0]
        assert FakeStructuredLLM.calls == 4, FakeStructuredLLM.calls
        print("PASS multi-batch merge (concepts and cross-batch relations stored once)")

        stage1_prompts = [
            p
            for p, model in zip(
                FakeStructuredLLM.prompts, FakeStructuredLLM.output_models
            )
            if model.__name__ == "ConceptBatchOutput"
        ]
        assert len(stage1_prompts) == 2, stage1_prompts
        assert "(none)" in stage1_prompts[0], stage1_prompts[0]
        assert "Alpha (ALPHA)" in stage1_prompts[1], stage1_prompts[1]
        assert "Beta (BETA)" in stage1_prompts[1], stage1_prompts[1]
        assert "ONLY NEW concepts" in stage1_prompts[1], stage1_prompts[1]
        print("PASS known-concept feedback passed to later batches")

    async def test_importance_truncation():
        reset_fake()
        handler_mod = _load_handler_module()
        store = FakeProgressStore()
        handler = make_handler(
            concept_extraction_batch_chars=3000,
            concept_extraction_max_batches=4,
            concept_extraction_max_concepts_per_batch=2,
            concept_relation_group_concepts=25,
            concept_relation_group_overlap=0,
            concept_relation_max_calls=10,
        )
        points = [make_point("p0", "IMPORTANCE_MARKER text", {"chunk_index": 0})]
        stored = install_store(handler)
        recorder = LogRecorder()

        def behavior(prompt, llm, output_model):
            if output_model.__name__ == "ConceptBatchOutput":
                return fake_result(
                    {
                        "concepts": [
                            concept("Alpha"),
                            concept("Beta"),
                            concept("Gamma"),
                        ]
                    }
                )
            return fake_result(
                {"relations": [relation("Alpha", "Beta", "LINKS", "alpha-beta")]}
            )

        FakeStructuredLLM.behavior = behavior
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ), patch.object(handler_mod, "log", recorder):
            outcome = await handler._extract_concept_relations(
                "importance.pdf", points, llm=FakeLLM(), gen="gen-qa"
            )
        assert outcome["status"] == "done", outcome
        assert [c["text"] for c in stored[0]["concepts"]] == [
            "Alpha",
            "Beta",
        ], stored[0]
        assert any(
            "Truncating 3 concepts to 2" in w for w in recorder.warnings
        ), recorder.warnings
        print("PASS importance truncation keeps top-N order and warns")

    async def test_length_limit_split():
        reset_fake()
        handler_mod = _load_handler_module()
        store = FakeProgressStore()
        handler = make_handler(
            concept_extraction_batch_chars=3000,
            concept_extraction_max_batches=4,
            concept_extraction_batch_overlap_chars=0,
            concept_extraction_min_split_chars=2,
            concept_extraction_max_split_depth=4,
            concept_relation_group_concepts=25,
            concept_relation_group_overlap=0,
            concept_relation_max_calls=10,
        )
        points = [
            make_point("p0", "ALPHA_PART", {"chunk_index": 0}),
            make_point("p1", "BETA_PART", {"chunk_index": 1}),
        ]
        stored = install_store(handler)
        split_seen = {"count": 0}

        def behavior(prompt, llm, output_model):
            if output_model.__name__ == "ConceptBatchOutput":
                if "ALPHA_PART" in prompt and "BETA_PART" in prompt:
                    split_seen["count"] += 1
                    raise handler_mod.StructuredLLMError(
                        "output length limit exceeded", ""
                    )
                if "ALPHA_PART" in prompt:
                    return fake_result({"concepts": [concept("Alpha")]})
                if "BETA_PART" in prompt:
                    return fake_result({"concepts": [concept("Beta")]})
                raise AssertionError("unexpected Stage 1 prompt")
            return fake_result(
                {"relations": [relation("Alpha", "Beta", "LINKS", "alpha-beta")]}
            )

        FakeStructuredLLM.behavior = behavior
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ):
            outcome = await handler._extract_concept_relations(
                "split.pdf", points, llm=FakeLLM(), gen="gen-qa"
            )
        assert outcome["status"] == "done", outcome
        assert split_seen["count"] == 1, split_seen
        assert [c["text"] for c in stored[0]["concepts"]] == [
            "Alpha",
            "Beta",
        ], stored[0]
        assert [r["text"] for r in stored[0]["relations"]] == [
            "alpha-beta"
        ], stored[0]
        print("PASS length-limit split recursively splits and merges children")

    async def test_timeout_escalation():
        reset_fake()
        handler_mod = _load_handler_module()
        store = FakeProgressStore()
        handler = make_handler(
            concept_extraction_batch_chars=40,
            concept_extraction_max_batches=4,
            concept_extraction_batch_overlap_chars=0,
            concept_extraction_min_split_chars=2,
            concept_extraction_max_split_depth=3,
        )
        points = [
            make_point("p0", "BATCH_ONE_MARKER " + "x" * 40, {"chunk_index": 0}),
            make_point("p1", "BATCH_TWO_MARKER " + "y" * 40, {"chunk_index": 1}),
        ]
        batches = handler._plan_extraction_batches(points, source="timeout.pdf")[
            "batches"
        ]
        assert len(batches) == 2, batches
        script = {"batch_one_timeouts": 2}

        def behavior(prompt, llm, output_model):
            if "BATCH_ONE_MARKER" in prompt:
                if script["batch_one_timeouts"] > 0:
                    script["batch_one_timeouts"] -= 1
                    raise TimeoutError("deadline exceeded")
                return fake_result({"concepts": [concept("Alpha")]})
            if "BATCH_TWO_MARKER" in prompt:
                return fake_result({"concepts": [concept("Beta")]})
            raise AssertionError("unexpected prompt")

        FakeStructuredLLM.behavior = behavior
        recorded = []
        real_wait_for = handler_mod.asyncio.wait_for

        async def recording_wait_for(awaitable, timeout):
            recorded.append(timeout)
            return await real_wait_for(awaitable, timeout)

        old_timeout = os.environ.get("CAT_INGESTION_LLM_CALL_TIMEOUT_SECONDS")
        os.environ["CAT_INGESTION_LLM_CALL_TIMEOUT_SECONDS"] = "10"
        try:
            with patched_crud(store), patch.object(
                handler_mod.asyncio, "wait_for", recording_wait_for
            ), patch.object(handler_mod, "StructuredLLM", FakeStructuredLLM):
                first = await handler._extract_concepts_in_batches(
                    batches, points, llm=FakeLLM(), attempt=1, source="timeout.pdf"
                )
                assert first["status"] == "not_ready", first
                second = await handler._extract_concepts_in_batches(
                    batches, points, llm=FakeLLM(), attempt=2, source="timeout.pdf"
                )
                assert second["status"] == "not_ready", second
                third = await handler._extract_concepts_in_batches(
                    batches, points, llm=FakeLLM(), attempt=3, source="timeout.pdf"
                )
        finally:
            if old_timeout is None:
                os.environ.pop("CAT_INGESTION_LLM_CALL_TIMEOUT_SECONDS", None)
            else:
                os.environ["CAT_INGESTION_LLM_CALL_TIMEOUT_SECONDS"] = old_timeout
        assert third["status"] == "done", third
        assert recorded[:3] == [10.0, 20.0, 40.0], recorded
        assert all(value == 10.0 for value in recorded[3:]), recorded
        print("PASS timeout escalation 1x -> 2x -> 4x per batch, independent")

    async def test_resume_after_restart():
        reset_fake()
        handler_mod = _load_handler_module()
        store = FakeProgressStore()
        settings: dict[str, Any] = dict(
            concept_extraction_batch_chars=30,
            concept_extraction_max_batches=4,
            concept_extraction_batch_overlap_chars=0,
            concept_extraction_max_concepts_per_batch=5,
            concept_relation_group_concepts=2,
            concept_relation_group_overlap=0,
            concept_relation_max_calls=10,
        )
        points = [
            make_point("p0", "BATCH_ONE_MARKER " + "x" * 40, {"chunk_index": 0}),
            make_point("p1", "BATCH_TWO_MARKER " + "y" * 40, {"chunk_index": 1}),
        ]
        fail_batch_two = {"fail": True}

        def behavior(prompt, llm, output_model):
            if output_model.__name__ == "ConceptBatchOutput":
                if "BATCH_ONE_MARKER" in prompt:
                    return fake_result({"concepts": [concept("Alpha")]})
                if "BATCH_TWO_MARKER" in prompt:
                    if fail_batch_two["fail"]:
                        raise handler_mod.StructuredLLMError("connection reset", "")
                    return fake_result({"concepts": [concept("Gamma")]})
                raise AssertionError("unexpected Stage 1 prompt")
            return fake_result(
                {"relations": [relation("Alpha", "Gamma", "LINKS", "alpha-gamma")]}
            )

        FakeStructuredLLM.behavior = behavior
        first_handler = make_handler(**settings)
        install_store(first_handler)
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ):
            first = await first_handler._extract_concept_relations(
                "resume.pdf", points, llm=FakeLLM(), gen="gen-qa"
            )
        assert first["status"] == "not_ready", first
        saved = next(iter(store.data.values()))
        assert saved["completed_batches"] == [0], saved
        assert [c["text"] for c in saved["concepts"]] == ["Alpha"], saved

        # Simulated restart: a brand-new handler instance with the same
        # settings/fingerprint resumes from the persisted progress.
        fail_batch_two["fail"] = False
        FakeStructuredLLM.calls = 0
        FakeStructuredLLM.prompts = []
        FakeStructuredLLM.output_models = []
        second_handler = make_handler(**settings)
        stored = install_store(second_handler)
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ):
            second = await second_handler._extract_concept_relations(
                "resume.pdf", points, llm=FakeLLM(), gen="gen-qa"
            )
        assert second["status"] == "done", second
        assert len(stored) == 1, stored
        assert [c["text"] for c in stored[0]["concepts"]] == [
            "Alpha",
            "Gamma",
        ], stored[0]
        stage1_prompts = [
            p
            for p, model in zip(
                FakeStructuredLLM.prompts, FakeStructuredLLM.output_models
            )
            if model.__name__ == "ConceptBatchOutput"
        ]
        assert len(stage1_prompts) == 1, stage1_prompts
        assert "BATCH_ONE_MARKER" not in stage1_prompts[0], stage1_prompts[0]
        assert "BATCH_TWO_MARKER" in stage1_prompts[0], stage1_prompts[0]
        assert "Alpha (ALPHA)" in stage1_prompts[0], stage1_prompts[0]
        assert store.data == {}, store.data
        print("PASS resume after restart skips completed batches and restores known concepts")

    async def test_custom_prompt_one_stage():
        reset_fake()
        handler_mod = _load_handler_module()
        store = FakeProgressStore()
        handler = make_handler(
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
        stored = install_store(handler)

        def behavior(prompt, llm, output_model):
            if "BATCH_ONE_MARKER" in prompt:
                return fake_result(
                    {
                        "concepts": [
                            {"type": "ALPHA", "text": "Alpha"},
                            {"type": "BETA", "text": "Beta"},
                        ],
                        "relations": [
                            relation("Alpha", "Beta", "LINKS", "alpha-beta"),
                            relation("Alpha", "Gamma", "CAUSES", "alpha-gamma"),
                        ],
                    }
                )
            if "BATCH_TWO_MARKER" in prompt:
                return fake_result(
                    {
                        "concepts": [
                            {"type": "BETA", "text": "Beta"},
                            {"type": "ALPHA", "text": "Gamma"},
                        ],
                        "relations": [
                            relation("Beta", "Gamma", "LINKS", "beta-gamma"),
                            relation("Gamma", "Unknown", "CAUSES", "gamma-unknown"),
                        ],
                    }
                )
            raise AssertionError("unexpected prompt")

        FakeStructuredLLM.behavior = behavior
        recorder = LogRecorder()
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ), patch.object(handler_mod, "log", recorder):
            outcome = await handler._extract_concept_relations(
                "custom.pdf", points, llm=FakeLLM(), gen="gen-qa"
            )
        assert outcome["status"] == "done", outcome
        assert len(stored) == 1, stored
        assert [c["text"] for c in stored[0]["concepts"]] == [
            "Alpha",
            "Beta",
            "Gamma",
        ], stored[0]
        assert [r["text"] for r in stored[0]["relations"]] == [
            "alpha-beta",
            "alpha-gamma",
            "beta-gamma",
        ], stored[0]
        assert FakeStructuredLLM.calls == 2, FakeStructuredLLM.calls
        for prompt in FakeStructuredLLM.prompts:
            assert prompt.startswith("CUSTOM_PROMPT"), prompt[:80]
            assert "at most 1 concepts" not in prompt, prompt
            assert "at most 1 relations" not in prompt, prompt
            assert "CONCEPT_IMPORTANCE_MARKER" not in prompt, prompt
            assert "REL_IMPORTANCE_MARKER" not in prompt, prompt
        assert all(
            model.__name__ == "ExtractionResult"
            for model in FakeStructuredLLM.output_models
        )
        assert all(
            view.call_kwargs.get("max_tokens") == 1234
            for view in FakeStructuredLLM.views
        )
        assert any(
            "Dropped 1 relation(s)" in w for w in recorder.warnings
        ), recorder.warnings
        print("PASS custom prompt one-stage per batch, no injected caps, store once")

    async def test_relation_group_coverage():
        reset_fake()
        handler_mod = _load_handler_module()
        store = FakeProgressStore()
        handler = make_handler(
            concept_relation_group_concepts=4,
            concept_relation_group_overlap=2,
            concept_relation_max_calls=10,
            concept_relation_text_chars=6000,
        )
        concepts = [concept(f"C{i}") for i in range(10)]
        plan = handler._plan_relation_groups(concepts, source="coverage.pdf")
        assert plan["total_groups"] == 4, plan
        assert plan["selected_groups"] == 4, plan
        assert plan["uncovered_concepts"] == 0, plan
        assert plan["truncated"] is False, plan
        covered = {
            c["text"] for group in plan["groups"] for c in group["concepts"]
        }
        assert covered == {f"C{i}" for i in range(10)}, covered

        batches = handler._plan_extraction_batches(
            [make_point("p0", "C0 C1 C2 C3 C4 C5 C6 C7 C8 C9 text", {"chunk_index": 0})],
            source="coverage.pdf",
        )["batches"]
        group_relations = {
            "group 1 of 4": ("C0", "C1", "g1"),
            "group 2 of 4": ("C2", "C3", "g2"),
            "group 3 of 4": ("C4", "C5", "g3"),
            "group 4 of 4": ("C6", "C7", "g4"),
        }

        def behavior(prompt, llm, output_model):
            for marker, (origin, destination, text) in group_relations.items():
                if marker in prompt:
                    return fake_result(
                        {
                            "relations": [
                                relation(origin, destination, "LINKS", text)
                            ]
                        }
                    )
            raise AssertionError("unexpected relation group prompt")

        FakeStructuredLLM.behavior = behavior
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ):
            outcome = await handler._extract_relations_in_groups(
                concepts, batches, llm=FakeLLM(), source="coverage.pdf"
            )
        assert outcome["status"] == "done", outcome
        assert [r["text"] for r in outcome["relations"]] == [
            "g1",
            "g2",
            "g3",
            "g4",
        ], outcome
        assert FakeStructuredLLM.calls == 4, FakeStructuredLLM.calls
        for i in range(10):
            assert any(
                f"C{i} (ALPHA)" in prompt for prompt in FakeStructuredLLM.prompts
            ), f"C{i} missing from relation group prompts"
        print("PASS relation-group coverage over all global concepts")

    TESTS = [
        test_multi_batch_merge_and_known_concept_feedback,
        test_importance_truncation,
        test_length_limit_split,
        test_timeout_escalation,
        test_resume_after_restart,
        test_custom_prompt_one_stage,
        test_relation_group_coverage,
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
    print(f"\ntest_batch_pipeline_manual_qa: {len(TESTS) - failed}/{len(TESTS)} passed")
    raise SystemExit(1 if failed else 0)
