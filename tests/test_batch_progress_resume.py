"""Persistent per-batch progress, resume and phase-budget integration (Todo 7).

Pins the Todo 7 contract of the llm-concept-relation-batching plan:

- progress keys are deterministic, bounded and include agent, collection,
  chat, source, content hash, concept fingerprint and batch-plan hash;
- progress payloads are versioned, bounded, carry merged partial concepts /
  relations, completed batch/group indices, split-child state, per-batch
  timeout/attempt maps and fingerprint/plan metadata, never raw source text;
- progress helpers use the core ``cat.db.crud`` JSON helpers with the
  settings-driven TTL, and fall back to an in-memory dict (with a warning)
  when Redis/the import is unavailable so retries in the same process resume;
- Stage 1 / Stage 2 load progress, skip completed batches/groups, restore
  merged partial products, save after each completed batch/group, and clear on
  done or terminal error; a generation/fingerprint mismatch ignores or clears
  stale progress;
- per-batch/group timeout escalation is independent (1x -> 2x -> 4x only on
  real timeouts; length-limit never increments) and persisted/restored;
- split-child state from ``_run_extraction_batch_with_split`` is persisted in
  the progress payload (resume granularity: completed batches/groups are
  skipped; an interrupted split batch restarts its split tree from the root);
- ``GraphConceptPhase.not_ready_budget_seconds`` defaults to 3600 s with the
  existing ``CAT_INGESTION_LLM_PHASE_NOT_READY_BUDGET_SECONDS`` override;
  budget exhaustion returns error while retaining progress so the next rerun
  resumes.

Standalone script (plugin rules): the host imports every ``.py`` under the
plugin folder, so the ENTIRE body lives inside ``if __name__ == "__main__":``
and importing this file executes zero code. Run it as a plain script from the
host checkout:

    cd ../grinning-cat-core
    .venv/bin/python /path/to/cat-graphrag/tests/test_batch_progress_resume.py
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
    from unittest.mock import AsyncMock, patch

    PLUGIN_DIR = Path(__file__).resolve().parent.parent
    PACKAGE = "_mygraph_batch_progress_resume"

    def _load_plugin_module(name):
        module = sys.modules.get(PACKAGE)
        if module is None:
            package = types.ModuleType(PACKAGE)
            package.__path__ = [str(PLUGIN_DIR)]
            sys.modules[PACKAGE] = package
        return importlib.import_module(PACKAGE + "." + name)

    handler_mod = _load_plugin_module("graphrag_handler")
    phases_mod = _load_plugin_module("phases")

    from cat.db import crud as core_crud
    from cat.rabbit_hole import engine as rh_engine
    from cat.rabbit_hole.phases import IngestionSource
    from cat.services.memory.models import VectorMemoryType

    DECLARATIVE = str(VectorMemoryType.DECLARATIVE)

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
            self.reads = []
            self.fail = False

        async def read_json_or_legacy_string(self, key, path="$"):
            self.reads.append(key)
            if self.fail:
                raise RuntimeError("redis unavailable")
            value = self.data.get(key)
            return (copy.deepcopy(value), False) if value is not None else (None, False)

        async def store_json(self, key, value, expire=None):
            if self.fail:
                raise RuntimeError("redis unavailable")
            serialized = json.dumps(value, sort_keys=True)
            stored = json.loads(serialized)
            self.data[key] = stored
            self.expires[key] = expire
            self.store_calls.append((key, stored, expire))
            return stored

        async def delete(self, key, path="$"):
            self.deletes.append(key)
            if self.fail:
                raise RuntimeError("redis unavailable")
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

        async def run(self, prompt, llm, output_model):
            type(self).calls += 1
            type(self).prompts.append(prompt)
            type(self).output_models.append(output_model)
            return type(self).behavior(prompt, llm, output_model)

    def reset_fake():
        FakeStructuredLLM.behavior = None
        FakeStructuredLLM.calls = 0
        FakeStructuredLLM.prompts = []
        FakeStructuredLLM.output_models = []

    def _fake_result(product):
        return FakeResult(product, json.dumps(product))

    def make_handler(fingerprint="fp-progress-1", **overrides):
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
        handler.agent_id = "agent_progress"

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

    def make_batches(handler, points, source="src.pdf"):
        return handler._plan_extraction_batches(points, source=source)["batches"]

    def concept(text, ctype="ALPHA"):
        return {"type": ctype, "text": text, "_norm": text.casefold()}

    def relation(origin, destination, rtype="LINKS", text="rel"):
        return {
            "type": rtype,
            "origin": origin,
            "destination": destination,
            "text": text,
        }

    def make_two_batch_fixture(handler):
        points = [
            make_point(
                "p0",
                "BATCH_ONE_MARKER " + "x" * 40,
                {"chunk_index": 0},
            ),
            make_point(
                "p1",
                "BATCH_TWO_MARKER " + "y" * 40,
                {"chunk_index": 1},
            ),
        ]
        batches = make_batches(handler, points)
        assert len(batches) == 2, batches
        return points, batches

    # ------------------------------------------------------------------
    # Key components / payload / TTL
    # ------------------------------------------------------------------

    def test_progress_key_components_deterministic_and_bounded():
        handler = make_handler()
        base = handler._concept_progress_key(
            agent="agent-a",
            collection="declarative",
            chat_id="chat-1",
            source="src.pdf",
            content_hash="content-hash",
            fingerprint="fingerprint-1",
            plan_hash="plan-hash",
        )
        assert base == handler._concept_progress_key(
            agent="agent-a",
            collection="declarative",
            chat_id="chat-1",
            source="src.pdf",
            content_hash="content-hash",
            fingerprint="fingerprint-1",
            plan_hash="plan-hash",
        )
        assert base.startswith("graphrag:concept_progress:v")
        assert "agent-a" in base and "declarative" in base and "chat-1" in base
        assert "src.pdf" in base and "content-hash" in base
        assert "fingerprint-1" in base and "plan-hash" in base
        variants = [
            dict(agent="agent-b"),
            dict(collection="episodic"),
            dict(chat_id="chat-2"),
            dict(source="other.pdf"),
            dict(content_hash="content-hash-2"),
            dict(fingerprint="fingerprint-2"),
            dict(plan_hash="plan-hash-2"),
        ]
        for change in variants:
            kwargs = dict(
                agent="agent-a",
                collection="declarative",
                chat_id="chat-1",
                source="src.pdf",
                content_hash="content-hash",
                fingerprint="fingerprint-1",
                plan_hash="plan-hash",
            )
            kwargs.update(change)
            assert handler._concept_progress_key(**kwargs) != base, change

        long_key = handler._concept_progress_key(
            agent="a" * 5000,
            collection="c" * 5000,
            chat_id="h" * 5000,
            source="s" * 5000,
            content_hash="content-hash",
            fingerprint="fingerprint-1",
            plan_hash="plan-hash",
        )
        assert long_key == handler._concept_progress_key(
            agent="a" * 5000,
            collection="c" * 5000,
            chat_id="h" * 5000,
            source="s" * 5000,
            content_hash="content-hash",
            fingerprint="fingerprint-1",
            plan_hash="plan-hash",
        )
        assert len(long_key) <= 512, len(long_key)
        assert "a" * 100 not in long_key
        print("PASS progress key components deterministic, bounded and complete")

    async def test_progress_payload_versioned_bounded_and_no_raw_text():
        reset_fake()
        store = FakeProgressStore()
        handler = make_handler(
            concept_extraction_batch_chars=30,
            concept_extraction_max_batches=4,
            concept_extraction_batch_overlap_chars=0,
            concept_extraction_max_concepts_per_batch=2,
        )
        points, batches = make_two_batch_fixture(handler)

        def behavior(prompt, llm, output_model):
            if "BATCH_ONE_MARKER" in prompt:
                return _fake_result(
                    {
                        "concepts": [
                            concept("Alpha"),
                            concept("Beta"),
                            concept("Gamma"),
                        ]
                    }
                )
            raise handler_mod.StructuredLLMError("connection reset", "")

        FakeStructuredLLM.behavior = behavior
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ):
            outcome = await handler._extract_concepts_in_batches(
                batches, points, llm=FakeLLM(), attempt=1, source="payload.pdf"
            )
        assert outcome["status"] == "not_ready", outcome
        assert store.store_calls, "progress was never saved"
        key, payload, expire = store.store_calls[-1]
        assert payload["version"] == handler_mod.CONCEPT_PROGRESS_VERSION
        assert payload["fingerprint"] == "fp-progress-1"
        assert payload["plan_hash"]
        assert payload["content_hash"]
        assert payload["updated_at"]
        assert payload["completed_batches"] == [0], payload
        assert [c["text"] for c in payload["concepts"]] == ["Alpha", "Beta"], payload
        assert len(payload["concepts"]) <= (
            handler._concept_extraction_max_batches
            * handler._concept_extraction_max_concepts_per_batch
        )
        assert isinstance(payload["split_state"], dict)
        assert isinstance(payload["timeout_factors"], dict)
        assert isinstance(payload["attempts"], dict)
        serialized = json.dumps(payload)
        assert "BATCH_ONE_MARKER" not in serialized
        assert "BATCH_TWO_MARKER" not in serialized
        assert expire == handler._concept_extraction_progress_ttl_seconds
        assert "payload.pdf" in key
        print("PASS progress payload versioned, bounded and free of raw source text")

    async def test_ttl_passed_to_store_json():
        reset_fake()
        store = FakeProgressStore()
        handler = make_handler(concept_extraction_progress_ttl_seconds=1234)
        points = [make_point("p0", "TTL_MARKER text", {"chunk_index": 0})]
        batches = make_batches(handler, points)
        FakeStructuredLLM.behavior = lambda prompt, llm, output_model: _fake_result(
            {"concepts": [concept("Alpha")]}
        )
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ):
            outcome = await handler._extract_concepts_in_batches(
                batches, points, llm=FakeLLM(), attempt=1, source="ttl.pdf"
            )
        assert outcome["status"] == "done", outcome
        assert store.store_calls, "progress was never saved"
        assert all(call[2] == 1234 for call in store.store_calls), store.store_calls
        print("PASS progress TTL from settings passed to store_json")

    # ------------------------------------------------------------------
    # Stage 1 / Stage 2 resume and cleanup
    # ------------------------------------------------------------------

    async def test_retry_after_mid_batch_not_ready_resumes_without_repeating():
        reset_fake()
        store = FakeProgressStore()
        handler = make_handler(
            concept_extraction_batch_chars=30,
            concept_extraction_max_batches=4,
            concept_extraction_batch_overlap_chars=0,
            concept_extraction_max_concepts_per_batch=5,
            concept_relation_group_concepts=2,
            concept_relation_group_overlap=0,
            concept_relation_max_calls=10,
        )
        points, batches = make_two_batch_fixture(handler)
        stored = []

        async def fake_store(tenant_id, relations, **kwargs):
            stored.append(relations)

        handler._store_concept_relations = fake_store
        fail_batch_two = {"fail": True}

        def behavior(prompt, llm, output_model):
            if output_model.__name__ == "ConceptBatchOutput":
                if "BATCH_ONE_MARKER" in prompt:
                    return _fake_result({"concepts": [concept("Alpha")]})
                if "BATCH_TWO_MARKER" in prompt:
                    if fail_batch_two["fail"]:
                        raise handler_mod.StructuredLLMError("connection reset", "")
                    return _fake_result({"concepts": [concept("Gamma")]})
                raise AssertionError("unexpected Stage 1 prompt")
            if output_model.__name__ == "RelationGroupOutput":
                return _fake_result(
                    {"relations": [relation("Alpha", "Gamma", "LINKS", "alpha-gamma")]}
                )
            raise AssertionError("unexpected output model")

        FakeStructuredLLM.behavior = behavior
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ):
            first = await handler._extract_concept_relations(
                "resume.pdf",
                points,
                llm=FakeLLM(),
                collection_name="declarative",
                chat_id=None,
            )
        assert first["status"] == "not_ready", first
        assert FakeStructuredLLM.calls == 2, FakeStructuredLLM.calls
        assert len(store.data) == 1, store.data
        saved = next(iter(store.data.values()))
        assert saved["completed_batches"] == [0], saved
        assert [c["text"] for c in saved["concepts"]] == ["Alpha"], saved

        fail_batch_two["fail"] = False
        FakeStructuredLLM.calls = 0
        FakeStructuredLLM.prompts = []
        FakeStructuredLLM.output_models = []
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ):
            second = await handler._extract_concept_relations(
                "resume.pdf",
                points,
                llm=FakeLLM(),
                collection_name="declarative",
                chat_id=None,
            )
        assert second["status"] == "done", second
        assert len(stored) == 1, stored
        assert [c["text"] for c in stored[0]["concepts"]] == ["Alpha", "Gamma"]
        assert [r["text"] for r in stored[0]["relations"]] == ["alpha-gamma"]
        # Completed batch 0 is skipped; the resumed batch 2 still receives the
        # restored known-concept list.
        stage1_prompts = [
            p
            for p, model in zip(
                FakeStructuredLLM.prompts, FakeStructuredLLM.output_models
            )
            if model.__name__ == "ConceptBatchOutput"
        ]
        assert all("BATCH_ONE_MARKER" not in p for p in stage1_prompts), stage1_prompts
        assert len(stage1_prompts) == 1, stage1_prompts
        assert "Alpha (ALPHA)" in stage1_prompts[0], stage1_prompts[0]
        assert store.data == {}, store.data
        print("PASS mid-batch not_ready retry resumes without repeating completed batches")

    async def test_custom_prompt_mid_batch_resume_skips_completed_batches():
        reset_fake()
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
        )
        points, batches = make_two_batch_fixture(handler)
        stored = []

        async def fake_store(tenant_id, relations, **kwargs):
            stored.append(relations)

        handler._store_concept_relations = fake_store
        fail_batch_two = {"fail": True}

        def behavior(prompt, llm, output_model):
            assert output_model.__name__ == "ExtractionResult"
            if "BATCH_ONE_MARKER" in prompt:
                return _fake_result(
                    {
                        "concepts": [concept("Alpha"), concept("Beta")],
                        "relations": [
                            relation("Alpha", "Beta", "LINKS", "alpha-beta")
                        ],
                    }
                )
            if "BATCH_TWO_MARKER" in prompt:
                if fail_batch_two["fail"]:
                    raise handler_mod.StructuredLLMError("connection reset", "")
                return _fake_result(
                    {
                        "concepts": [concept("Beta"), concept("Gamma")],
                        "relations": [
                            relation("Beta", "Gamma", "LINKS", "beta-gamma"),
                            relation("Gamma", "Unknown", "CAUSES", "gamma-unknown"),
                        ],
                    }
                )
            raise AssertionError("unexpected prompt")

        FakeStructuredLLM.behavior = behavior
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ):
            first = await handler._extract_concept_relations(
                "custom-resume.pdf", points, llm=FakeLLM(), gen="gen-custom"
            )
        assert first["status"] == "not_ready", first
        assert FakeStructuredLLM.calls == 2, FakeStructuredLLM.calls
        saved = next(iter(store.data.values()))
        assert saved["completed_batches"] == [0], saved
        assert [c["text"] for c in saved["concepts"]] == ["Alpha", "Beta"], saved
        assert [r["text"] for r in saved["relations"]] == ["alpha-beta"], saved

        fail_batch_two["fail"] = False
        FakeStructuredLLM.calls = 0
        FakeStructuredLLM.prompts = []
        FakeStructuredLLM.output_models = []
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ):
            second = await handler._extract_concept_relations(
                "custom-resume.pdf", points, llm=FakeLLM(), gen="gen-custom"
            )
        assert second["status"] == "done", second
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
        assert FakeStructuredLLM.calls == 1, FakeStructuredLLM.calls
        assert "BATCH_ONE_MARKER" not in FakeStructuredLLM.prompts[0]
        assert "BATCH_TWO_MARKER" in FakeStructuredLLM.prompts[0]
        assert store.data == {}, store.data
        print("PASS custom prompt mid-batch resume skips completed batches")

    async def test_custom_prompt_per_batch_timeout_escalation_independent():
        reset_fake()
        store = FakeProgressStore()
        handler = make_handler(
            concept_relations_prompt=(
                "CUSTOM_PROMPT {concept_definitions} {relation_definitions} {text}"
            ),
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
        batches = make_batches(handler, points)
        assert len(batches) == 2, batches
        stored = []

        async def fake_store(tenant_id, relations, **kwargs):
            stored.append(relations)

        handler._store_concept_relations = fake_store
        script = {"batch_one_timeouts": 2}

        def behavior(prompt, llm, output_model):
            if "BATCH_ONE_MARKER" in prompt:
                if script["batch_one_timeouts"] > 0:
                    script["batch_one_timeouts"] -= 1
                    raise TimeoutError("deadline exceeded")
                return _fake_result(
                    {"concepts": [concept("Alpha")], "relations": []}
                )
            if "BATCH_TWO_MARKER" in prompt:
                return _fake_result(
                    {"concepts": [concept("Beta")], "relations": []}
                )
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
                first = await handler._extract_concept_relations(
                    "custom-timeout.pdf", points, llm=FakeLLM(), gen="gen-custom"
                )
                assert first["status"] == "not_ready", first
                saved = next(iter(store.data.values()))
                batch_one_key = handler._concept_batch_key(
                    "custom-timeout.pdf", "custom", 0
                )
                assert saved["timeout_factors"].get(batch_one_key) == 2, saved
                assert saved["attempts"].get(batch_one_key) == 1, saved

                second = await handler._extract_concept_relations(
                    "custom-timeout.pdf", points, llm=FakeLLM(), gen="gen-custom"
                )
                assert second["status"] == "not_ready", second
                saved = next(iter(store.data.values()))
                assert saved["timeout_factors"].get(batch_one_key) == 4, saved
                assert saved["attempts"].get(batch_one_key) == 2, saved

                third = await handler._extract_concept_relations(
                    "custom-timeout.pdf", points, llm=FakeLLM(), gen="gen-custom"
                )
        finally:
            if old_timeout is None:
                os.environ.pop("CAT_INGESTION_LLM_CALL_TIMEOUT_SECONDS", None)
            else:
                os.environ["CAT_INGESTION_LLM_CALL_TIMEOUT_SECONDS"] = old_timeout
        assert third["status"] == "done", third
        assert len(stored) == 1, stored
        assert [c["text"] for c in stored[0]["concepts"]] == [
            "Alpha",
            "Beta",
        ], stored[0]
        assert recorded[:3] == [10.0, 20.0, 40.0], recorded
        assert recorded[3] == 10.0, recorded
        assert store.data == {}, store.data
        print("PASS custom prompt per-batch timeout escalates 1x->2x->4x independently")

    async def test_stage2_resume_skips_completed_groups():
        reset_fake()
        store = FakeProgressStore()
        handler = make_handler(
            concept_extraction_batch_chars=3000,
            concept_extraction_max_batches=4,
            concept_extraction_max_concepts_per_batch=10,
            concept_relation_group_concepts=2,
            concept_relation_group_overlap=0,
            concept_relation_max_calls=10,
            concept_relation_text_chars=6000,
        )
        points = [make_point("p0", "Alpha Beta Gamma Delta text", {"chunk_index": 0})]
        stored = []

        async def fake_store(tenant_id, relations, **kwargs):
            stored.append(relations)

        handler._store_concept_relations = fake_store
        fail_group_two = {"fail": True}

        def behavior(prompt, llm, output_model):
            if output_model.__name__ == "ConceptBatchOutput":
                return _fake_result(
                    {
                        "concepts": [
                            concept("Alpha"),
                            concept("Beta"),
                            concept("Gamma"),
                            concept("Delta"),
                        ]
                    }
                )
            if output_model.__name__ == "RelationGroupOutput":
                if "group 1 of 2" in prompt:
                    return _fake_result(
                        {
                            "relations": [
                                relation("Alpha", "Beta", "LINKS", "alpha-beta")
                            ]
                        }
                    )
                if "group 2 of 2" in prompt:
                    if fail_group_two["fail"]:
                        raise handler_mod.StructuredLLMError("connection reset", "")
                    return _fake_result(
                        {
                            "relations": [
                                relation("Gamma", "Delta", "LINKS", "gamma-delta")
                            ]
                        }
                    )
                raise AssertionError("unexpected Stage 2 prompt")
            raise AssertionError("unexpected output model")

        FakeStructuredLLM.behavior = behavior
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ):
            first = await handler._extract_concept_relations(
                "groups.pdf", points, llm=FakeLLM()
            )
        assert first["status"] == "not_ready", first
        saved = next(iter(store.data.values()))
        assert saved["stage1_done"] is True, saved
        assert saved["completed_groups"] == [0], saved
        assert [r["text"] for r in saved["relations"]] == ["alpha-beta"], saved

        fail_group_two["fail"] = False
        FakeStructuredLLM.calls = 0
        FakeStructuredLLM.prompts = []
        FakeStructuredLLM.output_models = []
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ):
            second = await handler._extract_concept_relations(
                "groups.pdf", points, llm=FakeLLM()
            )
        assert second["status"] == "done", second
        assert len(stored) == 1, stored
        assert [r["text"] for r in stored[0]["relations"]] == [
            "alpha-beta",
            "gamma-delta",
        ], stored[0]
        assert FakeStructuredLLM.calls == 1, FakeStructuredLLM.calls
        assert "group 1 of 2" not in FakeStructuredLLM.prompts[0]
        assert "group 2 of 2" in FakeStructuredLLM.prompts[0]
        assert all(
            model.__name__ == "RelationGroupOutput"
            for model in FakeStructuredLLM.output_models
        ), FakeStructuredLLM.output_models
        assert store.data == {}, store.data
        print("PASS Stage 2 resume skips completed groups (and Stage 1 is not repeated)")

    async def test_done_and_terminal_error_clear_progress():
        reset_fake()
        store = FakeProgressStore()
        handler = make_handler(
            concept_extraction_batch_chars=30,
            concept_extraction_max_batches=4,
            concept_extraction_batch_overlap_chars=0,
            concept_relation_group_concepts=2,
            concept_relation_group_overlap=0,
            concept_relation_max_calls=10,
        )
        points, batches = make_two_batch_fixture(handler)

        async def fake_store(*args, **kwargs):
            return None

        handler._store_concept_relations = fake_store

        def done_behavior(prompt, llm, output_model):
            if output_model.__name__ == "ConceptBatchOutput":
                return _fake_result({"concepts": [concept("Alpha")]})
            return _fake_result(
                {"relations": [relation("Alpha", "Alpha", "LINKS", "self")]}
            )

        FakeStructuredLLM.behavior = done_behavior
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ):
            done = await handler._extract_concept_relations(
                "done.pdf", points, llm=FakeLLM()
            )
        assert done["status"] == "done", done
        assert store.data == {}, store.data

        reset_fake()
        fail = {"fail": True}

        def error_behavior(prompt, llm, output_model):
            if fail["fail"]:
                raise handler_mod.StructuredLLMError("connection reset", "")
            return _fake_result({"concepts": [concept("Alpha")]})

        FakeStructuredLLM.behavior = error_behavior
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ):
            first = await handler._extract_concepts_in_batches(
                batches, points, llm=FakeLLM(), attempt=1, source="error.pdf"
            )
        assert first["status"] == "not_ready", first
        assert store.data, "not_ready must retain progress"

        # Next attempt reaches the lenient unparsable terminal error (attempt 2).
        fail["fail"] = False
        FakeStructuredLLM.behavior = lambda prompt, llm, output_model: (
            (_ for _ in ()).throw(
                handler_mod.StructuredLLMError("schema validation failed", "not json at all")
            )
        )
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ):
            second = await handler._extract_concepts_in_batches(
                batches, points, llm=FakeLLM(), attempt=2, source="error.pdf"
            )
        assert second["status"] == "error", second
        assert store.data == {}, store.data
        print("PASS done and terminal error clear progress")

    async def test_generation_and_fingerprint_mismatch_ignore_or_clear_stale_progress():
        reset_fake()
        store = FakeProgressStore()
        handler = make_handler(
            fingerprint="fp-A",
            concept_extraction_batch_chars=30,
            concept_extraction_max_batches=4,
            concept_extraction_batch_overlap_chars=0,
        )
        points, batches = make_two_batch_fixture(handler)
        fail_batch_two = {"fail": True}

        async def fake_store(*args, **kwargs):
            return None

        handler._store_concept_relations = fake_store

        def behavior(prompt, llm, output_model):
            if output_model.__name__ == "ConceptBatchOutput":
                if "BATCH_ONE_MARKER" in prompt:
                    return _fake_result({"concepts": [concept("Alpha")]})
                if "BATCH_TWO_MARKER" in prompt:
                    if fail_batch_two["fail"]:
                        raise handler_mod.StructuredLLMError("connection reset", "")
                    return _fake_result({"concepts": [concept("Beta")]})
                raise AssertionError("unexpected Stage 1 prompt")
            if output_model.__name__ == "RelationGroupOutput":
                return _fake_result(
                    {"relations": [relation("Alpha", "Beta", "LINKS", "a-b")]}
                )
            raise AssertionError("unexpected output model")

        FakeStructuredLLM.behavior = behavior
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ):
            first = await handler._extract_concept_relations(
                "stale.pdf", points, llm=FakeLLM(), gen="gen-1"
            )
        assert first["status"] == "not_ready", first
        old_key = next(iter(store.data))
        old_payload = store.data[old_key]
        assert old_payload["generation"] == "gen-1", old_payload

        # Same fingerprint, different generation -> same key, stale payload
        # metadata mismatch clears the key and restarts from batch 0.
        fail_batch_two["fail"] = False
        FakeStructuredLLM.calls = 0
        FakeStructuredLLM.prompts = []
        FakeStructuredLLM.output_models = []
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ):
            second = await handler._extract_concept_relations(
                "stale.pdf", points, llm=FakeLLM(), gen="gen-2"
            )
        assert second["status"] == "done", second
        assert FakeStructuredLLM.calls >= 2, FakeStructuredLLM.calls
        stage1_prompts = [
            p
            for p, model in zip(
                FakeStructuredLLM.prompts, FakeStructuredLLM.output_models
            )
            if model.__name__ == "ConceptBatchOutput"
        ]
        assert any("BATCH_ONE_MARKER" in p for p in stage1_prompts), stage1_prompts
        assert old_key in store.deletes, store.deletes

        # Fingerprint change -> new key; old progress is ignored and a fresh
        # batch 0 runs.
        reset_fake()
        FakeStructuredLLM.behavior = behavior
        fail_batch_two["fail"] = True
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ):
            third = await handler._extract_concept_relations(
                "stale.pdf", points, llm=FakeLLM(), gen="gen-3"
            )
        assert third["status"] == "not_ready", third
        key_a = next(iter(store.data))
        assert key_a == old_key

        handler._concept_fingerprint = AsyncMock(return_value="fp-B")
        fail_batch_two["fail"] = False
        FakeStructuredLLM.calls = 0
        FakeStructuredLLM.prompts = []
        FakeStructuredLLM.output_models = []
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ):
            fourth = await handler._extract_concept_relations(
                "stale.pdf", points, llm=FakeLLM(), gen="gen-3"
            )
        assert fourth["status"] == "done", fourth
        stage1_prompts = [
            p
            for p, model in zip(
                FakeStructuredLLM.prompts, FakeStructuredLLM.output_models
            )
            if model.__name__ == "ConceptBatchOutput"
        ]
        assert any("BATCH_ONE_MARKER" in p for p in stage1_prompts), stage1_prompts
        # The old fingerprint's key is ignored (not read/reused); the new
        # fingerprint's key was cleared on done.
        assert old_key in store.data, store.data
        assert all("fp-B" not in key for key in store.data), store.data
        print("PASS generation/fingerprint mismatch ignores or clears stale progress")

    # ------------------------------------------------------------------
    # Redis unavailable fallback
    # ------------------------------------------------------------------

    async def test_redis_unavailable_in_memory_fallback_and_warning():
        reset_fake()
        store = FakeProgressStore()
        store.fail = True
        handler = make_handler(
            concept_extraction_batch_chars=30,
            concept_extraction_max_batches=4,
            concept_extraction_batch_overlap_chars=0,
        )
        points, batches = make_two_batch_fixture(handler)
        fail_batch_two = {"fail": True}

        def behavior(prompt, llm, output_model):
            if "BATCH_ONE_MARKER" in prompt:
                return _fake_result({"concepts": [concept("Alpha")]})
            if "BATCH_TWO_MARKER" in prompt:
                if fail_batch_two["fail"]:
                    raise handler_mod.StructuredLLMError("connection reset", "")
                return _fake_result({"concepts": [concept("Beta")]})
            raise AssertionError("unexpected prompt")

        FakeStructuredLLM.behavior = behavior
        recorder = LogRecorder()
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ), patch.object(handler_mod, "log", recorder):
            first = await handler._extract_concepts_in_batches(
                batches, points, llm=FakeLLM(), attempt=1, source="fallback.pdf"
            )
        assert first["status"] == "not_ready", first
        assert any(
            "in-memory" in w or "fallback" in w for w in recorder.warnings
        ), recorder.warnings
        assert FakeStructuredLLM.calls == 2, FakeStructuredLLM.calls

        fail_batch_two["fail"] = False
        FakeStructuredLLM.calls = 0
        FakeStructuredLLM.prompts = []
        FakeStructuredLLM.output_models = []
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ), patch.object(handler_mod, "log", recorder):
            second = await handler._extract_concepts_in_batches(
                batches, points, llm=FakeLLM(), attempt=2, source="fallback.pdf"
            )
        assert second["status"] == "done", second
        assert FakeStructuredLLM.calls == 1, FakeStructuredLLM.calls
        assert "BATCH_TWO_MARKER" in FakeStructuredLLM.prompts[0]
        assert "BATCH_ONE_MARKER" not in FakeStructuredLLM.prompts[0]
        print("PASS Redis unavailable falls back to in-memory resume with warning")

    # ------------------------------------------------------------------
    # Per-batch timeout/attempt state
    # ------------------------------------------------------------------

    async def test_per_batch_timeout_escalation_independent_and_length_limit_no_bump():
        reset_fake()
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
            make_point(
                "p1",
                "BATCH_TWO_MARKER\n\nright part",
                {"chunk_index": 1},
            ),
        ]
        batches = make_batches(handler, points)
        assert len(batches) == 2, batches

        script = {
            "batch_one_timeouts": 2,
            "batch_two_limited": True,
        }

        def behavior(prompt, llm, output_model):
            if "BATCH_ONE_MARKER" in prompt:
                if script["batch_one_timeouts"] > 0:
                    script["batch_one_timeouts"] -= 1
                    raise TimeoutError("deadline exceeded")
                return _fake_result({"concepts": [concept("Alpha")]})
            if "BATCH_TWO_MARKER" in prompt and "right part" in prompt:
                if script["batch_two_limited"]:
                    script["batch_two_limited"] = False
                    raise handler_mod.StructuredLLMError(
                        "output length limit exceeded", ""
                    )
                return _fake_result(
                    {"concepts": [concept("Alpha"), concept("Beta")]}
                )
            if "BATCH_TWO_MARKER" in prompt:
                return _fake_result({"concepts": [concept("Beta")]})
            if "right part" in prompt:
                return _fake_result({"concepts": [concept("Gamma")]})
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
                saved = next(iter(store.data.values()))
                batch_one_key = handler._concept_batch_key(
                    "timeout.pdf", "stage1", 0
                )
                assert saved["timeout_factors"].get(batch_one_key) == 2, saved
                assert saved["attempts"].get(batch_one_key) == 1, saved

                second = await handler._extract_concepts_in_batches(
                    batches, points, llm=FakeLLM(), attempt=2, source="timeout.pdf"
                )
                assert second["status"] == "not_ready", second
                saved = next(iter(store.data.values()))
                assert saved["timeout_factors"].get(batch_one_key) == 4, saved
                assert saved["attempts"].get(batch_one_key) == 2, saved

                third = await handler._extract_concepts_in_batches(
                    batches, points, llm=FakeLLM(), attempt=3, source="timeout.pdf"
                )
        finally:
            if old_timeout is None:
                os.environ.pop("CAT_INGESTION_LLM_CALL_TIMEOUT_SECONDS", None)
            else:
                os.environ["CAT_INGESTION_LLM_CALL_TIMEOUT_SECONDS"] = old_timeout
        assert third["status"] == "done", third
        # Batch 1: 1x, 2x, 4x. Batch 2 (length-limit split into two children):
        # independent 1x for both children, never bumped by the length limit.
        assert recorded[:3] == [10.0, 20.0, 40.0], recorded
        assert all(value == 10.0 for value in recorded[3:]), recorded
        assert len(recorded) >= 5, recorded
        assert store.data == {}, store.data
        print("PASS per-batch timeout escalates 1x->2x->4x only on timeout, independent")

    # ------------------------------------------------------------------
    # Split-child state
    # ------------------------------------------------------------------

    async def test_split_child_state_persisted_in_progress():
        reset_fake()
        store = FakeProgressStore()
        handler = make_handler(
            concept_extraction_batch_chars=3000,
            concept_extraction_max_batches=4,
            concept_extraction_min_split_chars=2,
            concept_extraction_max_split_depth=3,
        )
        points = [
            make_point(
                "p0",
                "BATCH_ONE_MARKER left\n\nBATCH_TWO_MARKER right",
                {"chunk_index": 0},
            )
        ]
        batches = make_batches(handler, points)
        fail_right = {"fail": True}

        def behavior(prompt, llm, output_model):
            has_left = "BATCH_ONE_MARKER" in prompt
            has_right = "BATCH_TWO_MARKER" in prompt
            if has_left and has_right:
                raise handler_mod.StructuredLLMError(
                    "output length limit exceeded", ""
                )
            if has_left:
                return _fake_result({"concepts": [concept("Alpha")]})
            if has_right:
                if fail_right["fail"]:
                    raise handler_mod.StructuredLLMError("connection reset", "")
                return _fake_result({"concepts": [concept("Beta")]})
            raise AssertionError("unexpected prompt")

        FakeStructuredLLM.behavior = behavior
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ):
            first = await handler._extract_concepts_in_batches(
                batches, points, llm=FakeLLM(), attempt=1, source="split.pdf"
            )
        assert first["status"] == "not_ready", first
        saved = next(iter(store.data.values()))
        batch_key = handler._concept_batch_key("split.pdf", "stage1", 0)
        split_state = saved["split_state"].get(batch_key), saved["split_state"]
        state = split_state[0]
        assert isinstance(state, dict), split_state
        assert state["stage"] == "stage1", state
        assert state["index"] == 0, state
        assert state["depth"] == 1, state
        assert state["split"] is True, state
        assert state["completed_children"] == [0], state
        assert state["last_status"] == "not_ready", state
        serialized = json.dumps(saved)
        assert "BATCH_ONE_MARKER" not in serialized
        assert "BATCH_TWO_MARKER" not in serialized

        fail_right["fail"] = False
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ):
            second = await handler._extract_concepts_in_batches(
                batches, points, llm=FakeLLM(), attempt=2, source="split.pdf"
            )
        assert second["status"] == "done", second
        assert store.data == {}, store.data
        print("PASS split-child state is persisted in progress payload")

    # ------------------------------------------------------------------
    # Phase budget default, env override, exhaustion retains progress
    # ------------------------------------------------------------------

    def test_phase_budget_default_and_env_override():
        phase = phases_mod.GraphConceptPhase()
        assert phases_mod.GraphConceptPhase.not_ready_budget_seconds == 3600.0
        old = os.environ.pop(
            "CAT_INGESTION_LLM_PHASE_NOT_READY_BUDGET_SECONDS", None
        )
        try:
            assert rh_engine.phase_not_ready_budget(phase) == 3600.0
            os.environ["CAT_INGESTION_LLM_PHASE_NOT_READY_BUDGET_SECONDS"] = "42"
            assert rh_engine.phase_not_ready_budget(phase) == 42.0
        finally:
            if old is None:
                os.environ.pop(
                    "CAT_INGESTION_LLM_PHASE_NOT_READY_BUDGET_SECONDS", None
                )
            else:
                os.environ[
                    "CAT_INGESTION_LLM_PHASE_NOT_READY_BUDGET_SECONDS"
                ] = old
        print("PASS phase budget defaults to 3600 with env override")

    async def test_budget_exhaustion_retains_progress_and_rerun_resumes():
        reset_fake()
        store = FakeProgressStore()
        handler = make_handler(
            concept_extraction_batch_chars=30,
            concept_extraction_max_batches=4,
            concept_extraction_batch_overlap_chars=0,
            concept_extraction_max_concepts_per_batch=5,
            concept_relation_group_concepts=2,
            concept_relation_group_overlap=0,
            concept_relation_max_calls=10,
        )
        points, _batches = make_two_batch_fixture(handler)
        stored = []

        async def fake_store(tenant_id, relations, **kwargs):
            stored.append(relations)

        handler._store_concept_relations = fake_store

        async def select_prefix(collection_name, source, chat_id=None, max_chars=None):
            return points

        async def purge(*args, **kwargs):
            return 0

        async def collect_ids(*args, **kwargs):
            return ["d1"]

        handler.select_source_text_prefix = select_prefix
        handler.purge_source_graph_artifacts = purge
        handler._collect_document_ids = collect_ids
        fail_batch_two = {"fail": True}

        def behavior(prompt, llm, output_model):
            if output_model.__name__ == "ConceptBatchOutput":
                if "BATCH_ONE_MARKER" in prompt:
                    return _fake_result({"concepts": [concept("Alpha")]})
                if "BATCH_TWO_MARKER" in prompt:
                    if fail_batch_two["fail"]:
                        raise handler_mod.StructuredLLMError("connection reset", "")
                    return _fake_result({"concepts": [concept("Gamma")]})
                raise AssertionError("unexpected Stage 1 prompt")
            if output_model.__name__ == "RelationGroupOutput":
                return _fake_result(
                    {"relations": [relation("Alpha", "Gamma", "LINKS", "alpha-gamma")]}
                )
            raise AssertionError("unexpected output model")

        FakeStructuredLLM.behavior = behavior
        fake_cat = types.SimpleNamespace(
            vector_memory_handler=handler,
            large_language_model=FakeLLM(),
        )
        source = IngestionSource(
            agent_id="agent_progress", name="budget.pdf", chat_id=None
        )
        phase = phases_mod.GraphConceptPhase()

        clock = {"now": 0.0}

        def fake_monotonic():
            return clock["now"]

        async def fake_sleep(delay):
            clock["now"] += delay

        old_budget = os.environ.get(
            "CAT_INGESTION_LLM_PHASE_NOT_READY_BUDGET_SECONDS"
        )
        os.environ["CAT_INGESTION_LLM_PHASE_NOT_READY_BUDGET_SECONDS"] = "5"
        try:
            with patched_crud(store), patch.object(
                handler_mod, "StructuredLLM", FakeStructuredLLM
            ), patch.object(
                rh_engine, "time", types.SimpleNamespace(monotonic=fake_monotonic)
            ), patch.object(
                rh_engine, "asyncio", types.SimpleNamespace(sleep=fake_sleep)
            ):
                exhausted = await rh_engine._run_phase(phase, source, fake_cat)
        finally:
            if old_budget is None:
                os.environ.pop(
                    "CAT_INGESTION_LLM_PHASE_NOT_READY_BUDGET_SECONDS", None
                )
            else:
                os.environ[
                    "CAT_INGESTION_LLM_PHASE_NOT_READY_BUDGET_SECONDS"
                ] = old_budget
        assert exhausted.status == "error", exhausted
        assert "Not ready after 5s" in (exhausted.reason or ""), exhausted
        assert len(store.data) == 1, store.data
        saved = next(iter(store.data.values()))
        assert saved["completed_batches"] == [0], saved
        assert [c["text"] for c in saved["concepts"]] == ["Alpha"], saved
        assert FakeStructuredLLM.calls == 3, FakeStructuredLLM.calls

        fail_batch_two["fail"] = False
        FakeStructuredLLM.calls = 0
        FakeStructuredLLM.prompts = []
        FakeStructuredLLM.output_models = []
        clock["now"] = 0.0
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ), patch.object(
            rh_engine, "time", types.SimpleNamespace(monotonic=fake_monotonic)
        ), patch.object(
            rh_engine, "asyncio", types.SimpleNamespace(sleep=fake_sleep)
        ):
            resumed = await rh_engine._run_phase(phase, source, fake_cat)
        assert resumed.status == "done", resumed
        assert len(stored) == 1, stored
        assert [r["text"] for r in stored[0]["relations"]] == ["alpha-gamma"]
        stage1_prompts = [
            p
            for p, model in zip(
                FakeStructuredLLM.prompts, FakeStructuredLLM.output_models
            )
            if model.__name__ == "ConceptBatchOutput"
        ]
        assert all("BATCH_ONE_MARKER" not in p for p in stage1_prompts), stage1_prompts
        assert any("BATCH_TWO_MARKER" in p for p in stage1_prompts), stage1_prompts
        assert store.data == {}, store.data
        print("PASS budget exhaustion retains progress and rerun resumes")

    # ------------------------------------------------------------------
    # Context wiring
    # ------------------------------------------------------------------

    async def test_extract_concept_relations_passes_collection_chat_context():
        reset_fake()
        store = FakeProgressStore()
        handler = make_handler(
            concept_extraction_batch_chars=3000,
            concept_extraction_max_batches=4,
            concept_extraction_max_concepts_per_batch=5,
            concept_relation_group_concepts=2,
            concept_relation_group_overlap=0,
            concept_relation_max_calls=10,
        )
        points = [make_point("p0", "Alpha Beta text", {"chunk_index": 0})]
        handler._store_concept_relations = AsyncMock()

        def behavior(prompt, llm, output_model):
            if output_model.__name__ == "ConceptBatchOutput":
                raise handler_mod.StructuredLLMError("connection reset", "")
            raise AssertionError("unexpected output model")

        FakeStructuredLLM.behavior = behavior
        with patched_crud(store), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ):
            outcome = await handler._extract_concept_relations(
                "ctx.pdf",
                points,
                llm=FakeLLM(),
                collection_name="episodic",
                chat_id="chat-42",
            )
        assert outcome["status"] == "not_ready", outcome
        saved = next(iter(store.data.values()))
        assert saved["agent"] == "agent_progress", saved
        assert saved["collection"] == "episodic", saved
        assert saved["chat_id"] == "chat-42", saved
        assert saved["source"] == "ctx.pdf", saved
        assert saved["fingerprint"] == "fp-progress-1", saved
        assert saved["content_hash"] and saved["plan_hash"], saved
        key = next(iter(store.data))
        assert "episodic" in key and "chat-42" in key and "ctx.pdf" in key

        # Direct callers without collection/chat use empty components.
        reset_fake()
        store2 = FakeProgressStore()
        FakeStructuredLLM.behavior = behavior
        with patched_crud(store2), patch.object(
            handler_mod, "StructuredLLM", FakeStructuredLLM
        ):
            direct = await handler._extract_concept_relations(
                "ctx.pdf", points, llm=FakeLLM()
            )
        assert direct["status"] == "not_ready", direct
        saved2 = next(iter(store2.data.values()))
        assert saved2["collection"] == "", saved2
        assert saved2["chat_id"] == "", saved2
        print("PASS extraction passes collection/chat context and direct callers use empty")

    TESTS = [
        test_progress_key_components_deterministic_and_bounded,
        test_progress_payload_versioned_bounded_and_no_raw_text,
        test_ttl_passed_to_store_json,
        test_retry_after_mid_batch_not_ready_resumes_without_repeating,
        test_custom_prompt_mid_batch_resume_skips_completed_batches,
        test_custom_prompt_per_batch_timeout_escalation_independent,
        test_stage2_resume_skips_completed_groups,
        test_done_and_terminal_error_clear_progress,
        test_generation_and_fingerprint_mismatch_ignore_or_clear_stale_progress,
        test_redis_unavailable_in_memory_fallback_and_warning,
        test_per_batch_timeout_escalation_independent_and_length_limit_no_bump,
        test_split_child_state_persisted_in_progress,
        test_phase_budget_default_and_env_override,
        test_budget_exhaustion_retains_progress_and_rerun_resumes,
        test_extract_concept_relations_passes_collection_chat_context,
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
    print(f"\ntest_batch_progress_resume: {len(TESTS) - failed}/{len(TESTS)} passed")
    raise SystemExit(1 if failed else 0)
