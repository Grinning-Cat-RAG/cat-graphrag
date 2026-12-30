"""The tags of the graph phases and the concept generation must track what actually changes their output.

Loads the real plugin ``graphrag_handler`` (relative imports resolved through a
synthetic package) and pins:

- ``spacy_phase_settings`` (the tag of the spaCy phase): the spaCy models,
  ``enable_entity_extraction`` and ``enable_concept_relations`` (the phase
  purges the concepts too); the technology patterns are refreshed by their
  own job on save, so they must NOT move it; model order must not move it;
- ``concept_phase_settings`` (the tag of the LLM phase): parsed concept and
  relation definitions, whitespace-stripped prompt, agent-level LLM identity
  and ``enable_concept_relations``; this is the same canonical material
  ``_concept_fingerprint`` hashes;
- ``_concept_fingerprint`` (the concept generation): the canonical hash of the
  material returned by ``concept_phase_settings``.

The frontend-visualisation toggle (``enable_student_knowledge_graph``), the
display-only ``enable_knowledge_graph``, the technology patterns and the spaCy
models must NOT move the concept settings or fingerprint. Cosmetic edits (key
order, trailing whitespace) must not move them either. The agent LLM identity
must not be masked by a stale per-handler cache. Migration note: including the
definitions, prompt and LLM identity in the LLM phase tag intentionally
invalidates pre-existing phase tags, reuse keys and ``concept_gen`` tokens.

Standalone script (plugin rules): the host imports every ``.py`` under the
plugin folder, so the ENTIRE body lives inside ``if __name__ == "__main__":``
and importing this file executes zero code. Run it as a plain script from the
host checkout:

    cd ../grinning-cat-core
    .venv/bin/python /path/to/cat-graphrag/tests/test_phase_fingerprint.py [test_name_prefix ...]
"""


if __name__ == "__main__":
    import os

    # the real core refuses to load without these secrets: test-only values, never a running Cat's
    os.environ.setdefault("CAT_CRYPTO_KEY", "test_only_crypto_key_0123456789abcdef")
    os.environ.setdefault("CAT_CRYPTO_SALT", "test_only_crypto_salt_0123456789")
    os.environ.setdefault("CAT_JWT_SECRET", "test_only_jwt_secret_0123456789_abcdefghij")

    import asyncio
    import importlib
    import sys
    import traceback
    import types
    from pathlib import Path
    from unittest.mock import patch

    PLUGIN_DIR = Path(__file__).resolve().parent.parent
    PACKAGE = "_mygraph_fingerprint"

    def _load_handler_module():
        module = sys.modules.get(PACKAGE)
        if module is None:
            package = types.ModuleType(PACKAGE)
            package.__path__ = [str(PLUGIN_DIR)]
            sys.modules[PACKAGE] = package
        return importlib.import_module(PACKAGE + ".graphrag_handler")

    def _load_phases_module():
        _load_handler_module()
        return importlib.import_module(PACKAGE + ".phases")

    def _handler(**overrides):
        handler_mod = _load_handler_module()
        kwargs = dict(
            neo4j_uri="bolt://fake",
            neo4j_user="u",
            neo4j_password="p",
            enable_entity_extraction=True,
            enable_concept_relations=True,
            concept_definitions="ALPHA: first\nBETA: second",
            relation_definitions="LINKS: connects",
            concept_relations_prompt="Extract the concepts.",
        )
        kwargs.update(overrides)
        handler = handler_mod.GraphRAGHandler(**kwargs)
        handler.agent_id = "agent_test"
        return handler

    def _fixed_llm(handler, identity):
        async def _identity():
            return identity

        handler._resolve_agent_llm_identity = _identity
        return handler

    def _material_variants():
        """One override dict per material concept-extraction field, all differing from the defaults."""
        return {
            "concept_definitions": {"concept_definitions": "ALPHA: first\nGAMMA: third"},
            "relation_definitions": {"relation_definitions": "LINKS: connects\nCAUSES: causes"},
            "concept_relations_prompt": {"concept_relations_prompt": "Extract the concepts differently."},
            "concept_relations": {"enable_concept_relations": False},
            "concept_extraction_batch_chars": {"concept_extraction_batch_chars": 4000},
            "concept_extraction_max_batches": {"concept_extraction_max_batches": 5},
            "concept_extraction_batch_overlap_chars": {"concept_extraction_batch_overlap_chars": 100},
            "concept_extraction_max_concepts_per_batch": {"concept_extraction_max_concepts_per_batch": 30},
            "concept_relation_max_per_call": {"concept_relation_max_per_call": 60},
            "concept_relation_group_concepts": {"concept_relation_group_concepts": 30},
            "concept_relation_group_overlap": {"concept_relation_group_overlap": 10},
            "concept_relation_max_calls": {"concept_relation_max_calls": 25},
            "concept_extraction_max_output_tokens": {"concept_extraction_max_output_tokens": 4096},
            "concept_extraction_min_split_chars": {"concept_extraction_min_split_chars": 600},
            "concept_extraction_max_split_depth": {"concept_extraction_max_split_depth": 5},
            "concept_relation_text_chars": {"concept_relation_text_chars": 7000},
            "concept_extraction_known_concepts_max": {"concept_extraction_known_concepts_max": 250},
            "concept_extraction_progress_ttl_seconds": {"concept_extraction_progress_ttl_seconds": 3600},
            "concept_importance_guidance": {
                "concept_importance_guidance": "Different concept importance guidance."
            },
            "relation_importance_guidance": {
                "relation_importance_guidance": "Different relation importance guidance."
            },
        }

    def test_spacy_phase_settings_sensitive_to_entity_extraction_toggle():
        on = _handler(enable_entity_extraction=True)
        off = _handler(enable_entity_extraction=False)
        assert on.spacy_phase_settings() != off.spacy_phase_settings()

    def test_spacy_phase_settings_ignore_patterns_and_model_order():
        a = _handler(
            spacy_models={"en": "en_core_web_sm", "it": "it_core_news_sm"},
            extra_technology_patterns=["Python", "  Docker  "],
        )
        b = _handler(
            spacy_models={"it": "it_core_news_sm", "en": "en_core_web_sm"},
            extra_technology_patterns=["Kafka"],
        )
        assert a.spacy_phase_settings() == b.spacy_phase_settings()

    def test_spacy_phase_settings_follow_the_concept_toggle():
        # the spaCy phase purges the concepts too: turning them off must re-run it
        assert _handler(enable_concept_relations=False).spacy_phase_settings() != _handler().spacy_phase_settings()

    def test_concept_phase_settings_material_fields_change_settings_and_fingerprint():
        async def _run():
            handler_mod = _load_handler_module()
            base = _fixed_llm(_handler(), "LLM:model")
            base_settings = await base.concept_phase_settings()
            base_fp = await base._concept_fingerprint()
            assert base_settings == {
                "concept_definitions": {"ALPHA": "first", "BETA": "second"},
                "relation_definitions": {"LINKS": "connects"},
                "concept_relations_prompt": "Extract the concepts.",
                "llm_identity": "LLM:model",
                "concept_relations": True,
                "concept_extraction_batch_chars": 3000,
                "concept_extraction_max_batches": 4,
                "concept_extraction_batch_overlap_chars": 0,
                "concept_extraction_max_concepts_per_batch": 25,
                "concept_relation_max_per_call": 50,
                "concept_relation_group_concepts": 25,
                "concept_relation_group_overlap": 12,
                "concept_relation_max_calls": 20,
                "concept_extraction_max_output_tokens": 8192,
                "concept_extraction_min_split_chars": 500,
                "concept_extraction_max_split_depth": 4,
                "concept_relation_text_chars": 6000,
                "concept_extraction_known_concepts_max": 200,
                "concept_extraction_progress_ttl_seconds": 604800,
                "concept_importance_guidance": handler_mod.DEFAULT_CONCEPT_IMPORTANCE_GUIDANCE,
                "relation_importance_guidance": handler_mod.DEFAULT_RELATION_IMPORTANCE_GUIDANCE,
                "batch_pipeline_version": handler_mod.CONCEPT_BATCH_PIPELINE_VERSION,
            }
            for field, overrides in _material_variants().items():
                other = _fixed_llm(_handler(**overrides), "LLM:model")
                settings = await other.concept_phase_settings()
                assert settings != base_settings, field
                assert settings[field] != base_settings[field], field
                assert await other._concept_fingerprint() != base_fp, field

            other_llm = _fixed_llm(_handler(), "OtherLLM:model")
            assert await other_llm.concept_phase_settings() != base_settings
            assert (await other_llm.concept_phase_settings())["llm_identity"] == "OtherLLM:model"
            assert await other_llm._concept_fingerprint() != base_fp

        asyncio.run(_run())

    def test_concept_phase_settings_and_fingerprint_are_stable_for_same_values():
        async def _run():
            a = _fixed_llm(_handler(), "LLM:model")
            b = _fixed_llm(_handler(), "LLM:model")
            assert await a.concept_phase_settings() == await b.concept_phase_settings()
            assert await a._concept_fingerprint() == await b._concept_fingerprint()
            assert await a.concept_phase_settings() == await a.concept_phase_settings()
            assert await a._concept_fingerprint() == await a._concept_fingerprint()

        asyncio.run(_run())

    def test_concept_phase_settings_and_fingerprint_move_with_llm_identity():
        async def _run():
            a = _fixed_llm(_handler(), "OpenRouterConfig:qwen/qwen3")
            b = _fixed_llm(_handler(), "OpenRouterConfig:llama/llama-3")
            assert await a.concept_phase_settings() != await b.concept_phase_settings()
            assert await a._concept_fingerprint() != await b._concept_fingerprint()

        asyncio.run(_run())

    def test_concept_fingerprint_moves_with_definitions_and_prompt():
        async def _run():
            base = _fixed_llm(_handler(), "LLM:model")
            other_defs = _fixed_llm(
                _handler(concept_definitions="ALPHA: first\nGAMMA: third"), "LLM:model"
            )
            other_rel = _fixed_llm(
                _handler(relation_definitions="LINKS: connects\nCAUSES: causes"), "LLM:model"
            )
            other_prompt = _fixed_llm(
                _handler(concept_relations_prompt="Extract the concepts differently."),
                "LLM:model",
            )
            base_fp = await base._concept_fingerprint()
            assert await other_defs._concept_fingerprint() != base_fp
            assert await other_rel._concept_fingerprint() != base_fp
            assert await other_prompt._concept_fingerprint() != base_fp

        asyncio.run(_run())

    def test_concept_fingerprint_moves_with_batch_pipeline_version():
        async def _run():
            handler_mod = _load_handler_module()
            base = _fixed_llm(_handler(), "LLM:model")
            base_settings = await base.concept_phase_settings()
            base_fp = await base._concept_fingerprint()
            original = getattr(handler_mod, "CONCEPT_BATCH_PIPELINE_VERSION")
            try:
                setattr(handler_mod, "CONCEPT_BATCH_PIPELINE_VERSION", "2")
                other = _fixed_llm(_handler(), "LLM:model")
                settings = await other.concept_phase_settings()
                assert settings["batch_pipeline_version"] == "2"
                assert settings != base_settings
                assert await other._concept_fingerprint() != base_fp
            finally:
                setattr(handler_mod, "CONCEPT_BATCH_PIPELINE_VERSION", original)

        asyncio.run(_run())

    def test_concept_fingerprint_moves_with_concept_relations_toggle():
        async def _run():
            on = _fixed_llm(_handler(enable_concept_relations=True), "LLM:model")
            off = _fixed_llm(_handler(enable_concept_relations=False), "LLM:model")
            assert await on.concept_phase_settings() != await off.concept_phase_settings()
            assert await on._concept_fingerprint() != await off._concept_fingerprint()

        asyncio.run(_run())

    def test_concept_phase_settings_ignore_unrelated_fields():
        async def _run():
            base = _fixed_llm(_handler(), "LLM:model")
            unrelated = _fixed_llm(
                _handler(
                    extra_technology_patterns=["Kafka"],
                    enable_student_knowledge_graph=True,
                    enable_knowledge_graph=True,
                    spacy_models={"en": "en_core_web_lg"},
                    enable_entity_extraction=False,
                ),
                "LLM:model",
            )
            assert await unrelated.concept_phase_settings() == await base.concept_phase_settings()
            assert await unrelated._concept_fingerprint() == await base._concept_fingerprint()

        asyncio.run(_run())

    def test_concept_fingerprint_cosmetic_edits_are_stable():
        async def _run():
            a = _fixed_llm(
                _handler(
                    concept_definitions="ALPHA: first\nBETA: second",
                    relation_definitions="LINKS: connects",
                    concept_relations_prompt="Extract the concepts.   \n",
                ),
                "LLM:model",
            )
            b = _fixed_llm(
                _handler(
                    concept_definitions="BETA: second\nALPHA: first",
                    relation_definitions="LINKS: connects",
                    concept_relations_prompt="  Extract the concepts.",
                ),
                "LLM:model",
            )
            assert await a.concept_phase_settings() == await b.concept_phase_settings()
            assert await a._concept_fingerprint() == await b._concept_fingerprint()

        asyncio.run(_run())

    def test_graph_concept_phase_tag_and_reuse_key_follow_material():
        async def _run():
            phases_mod = _load_phases_module()
            upstream = {
                "parsing_chunking": "parsing-key",
                "embedding": "embedding-key",
                "graph_spacy_extraction": "spacy-key",
            }

            def _cat(handler):
                return types.SimpleNamespace(agent_key="agent_test", vector_memory_handler=handler)

            base = _fixed_llm(_handler(), "LLM:model")
            base_cat = _cat(base)
            phase = phases_mod.GraphConceptPhase()
            base_settings = await phase.settings(base_cat)
            assert base_settings == await base.concept_phase_settings()
            phase.upstream_reuse_keys = dict(upstream)
            source = types.SimpleNamespace(agent_id="agent_test", chat_id=None, name="a.txt", type="file")
            base_key = await phase.reuse_key(source, base_cat)
            assert base_key is not None

            variants = _material_variants()
            for field, overrides in variants.items():
                other = _fixed_llm(_handler(**overrides), "LLM:model")
                other_cat = _cat(other)
                assert await phase.settings(other_cat) != base_settings, field
                assert await phase.reuse_key(source, other_cat) != base_key, field
            other_llm = _fixed_llm(_handler(), "OtherLLM:model")
            other_llm_cat = _cat(other_llm)
            assert await phase.settings(other_llm_cat) != base_settings, "llm_identity"
            assert await phase.reuse_key(source, other_llm_cat) != base_key, "llm_identity"

            unrelated = _fixed_llm(_handler(extra_technology_patterns=["Kafka"]), "LLM:model")
            unrelated_cat = _cat(unrelated)
            assert await phase.settings(unrelated_cat) == base_settings
            assert await phase.reuse_key(source, unrelated_cat) == base_key

            assert await phase.settings(types.SimpleNamespace(vector_memory_handler=object())) is None

        asyncio.run(_run())

    def test_llm_identity_cache_does_not_mask_changed_setting():
        handler_mod = _load_handler_module()
        handler = handler_mod.GraphRAGHandler(
            neo4j_uri="bolt://fake",
            neo4j_user="u",
            neo4j_password="p",
            enable_concept_relations=True,
            concept_definitions="ALPHA: first",
            relation_definitions="LINKS: connects",
            concept_relations_prompt="Extract the concepts.",
        )
        handler.agent_id = "agent_test"
        llm_setting = {
            "name": "OpenRouterConfig",
            "value": {"model": "qwen/qwen3", "api_key": "SECRET-DO-NOT-LEAK"},
        }

        async def fake_settings(agent_key, category):
            assert category == "llm"
            return {
                "name": llm_setting["name"],
                "value": dict(llm_setting["value"]),
            }

        async def _run():
            with patch("cat.db.cruds.settings.get_settings_by_category", fake_settings):
                first_identity = await handler._resolve_agent_llm_identity()
                first_settings = await handler.concept_phase_settings()
                first_fp = await handler._concept_fingerprint()

                llm_setting["value"]["model"] = "llama/llama-3"

                second_identity = await handler._resolve_agent_llm_identity()
                second_settings = await handler.concept_phase_settings()
                second_fp = await handler._concept_fingerprint()

            assert first_identity == "OpenRouterConfig:qwen/qwen3"
            assert second_identity == "OpenRouterConfig:llama/llama-3"
            assert first_settings["llm_identity"] == first_identity
            assert second_settings["llm_identity"] == second_identity
            assert first_settings != second_settings
            assert first_fp != second_fp

        asyncio.run(_run())

    def test_llm_identity_is_config_name_and_model_never_secrets():
        handler_mod = _load_handler_module()
        handler = handler_mod.GraphRAGHandler(
            neo4j_uri="bolt://fake",
            neo4j_user="u",
            neo4j_password="p",
        )
        handler.agent_id = "agent_test"

        async def fake_settings(agent_key, category):
            assert category == "llm"
            return {
                "name": "OpenRouterConfig",
                "value": {"model": "qwen/qwen3", "api_key": "SECRET-DO-NOT-LEAK"},
            }

        async def _run():
            with patch("cat.db.cruds.settings.get_settings_by_category", fake_settings):
                return await handler._resolve_agent_llm_identity()

        identity = asyncio.run(_run())
        assert identity == "OpenRouterConfig:qwen/qwen3"
        assert "SECRET" not in identity

    _requested = [arg for arg in sys.argv[1:] if arg != "--"]
    _tests = {
        name: fn
        for name, fn in list(globals().items())
        if name.startswith("test_")
        and callable(fn)
        and (not _requested or any(name.startswith(prefix) for prefix in _requested))
    }
    _failed = 0
    for _name, _fn in _tests.items():
        try:
            _fn()
            print(f"PASS {_name}")
        except Exception as _exc:  # noqa: BLE001 - report and continue
            _failed += 1
            traceback.print_exc()
            print(f"FAIL {_name}: {_exc}")

    print(f"\ntest_phase_fingerprint: {len(_tests) - _failed}/{len(_tests)} passed")
    raise SystemExit(1 if _failed else 0)
