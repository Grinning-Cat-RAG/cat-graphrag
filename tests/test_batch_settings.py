"""Batched concept/relation extraction settings: defaults, bounds, merge, storage and fingerprint.

Pins the Todo 1 contract of the llm-concept-relation-batching plan:

- ``Neo4jGraphRAGConfig`` exposes every batch/ranking/cap field with the
  documented default, description and validation bounds;
- ``concept_relation_group_overlap`` must stay below
  ``concept_relation_group_concepts``;
- ``parse_config`` merges defaults into existing saved configs;
- ``GraphRAGHandler.__init__`` accepts and stores every field;
- ``concept_phase_settings`` exposes every material field (including the
  batch pipeline version) and ``_concept_fingerprint`` moves when any of them
  changes while staying stable for identical values.

Standalone script (plugin rules): the host imports every ``.py`` under the
plugin folder, so the ENTIRE body lives inside ``if __name__ == "__main__":``
and importing this file executes zero code. Run it as a plain script from the
host checkout:

    cd ../grinning-cat-core
    .venv/bin/python /path/to/cat-graphrag/tests/test_batch_settings.py [test_name_prefix ...]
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

    from pydantic import ValidationError

    PLUGIN_DIR = Path(__file__).resolve().parent.parent
    PACKAGE = "_mygraph_batch_settings"

    # field -> (default, min, max)
    BATCH_FIELDS = {
        "concept_extraction_batch_chars": (3000, 200, 100000),
        "concept_extraction_max_batches": (4, 1, 100),
        "concept_extraction_batch_overlap_chars": (0, 0, 100000),
        "concept_extraction_max_concepts_per_batch": (25, 1, 500),
        "concept_relation_max_per_call": (50, 1, 500),
        "concept_relation_group_concepts": (25, 2, 500),
        "concept_relation_group_overlap": (12, 0, 499),
        "concept_relation_max_calls": (20, 1, 500),
        "concept_extraction_max_output_tokens": (8192, 256, 131072),
        "concept_extraction_min_split_chars": (500, 50, 100000),
        "concept_extraction_max_split_depth": (4, 0, 10),
        "concept_relation_text_chars": (6000, 200, 100000),
        "concept_extraction_known_concepts_max": (200, 0, 5000),
        "concept_extraction_progress_ttl_seconds": (604800, 60, 2592000),
    }
    GUIDANCE_FIELDS = ("concept_importance_guidance", "relation_importance_guidance")

    # valid non-default values for every material field (fingerprint movement)
    MATERIAL_OVERRIDES = {
        "concept_extraction_batch_chars": 4000,
        "concept_extraction_max_batches": 5,
        "concept_extraction_batch_overlap_chars": 100,
        "concept_extraction_max_concepts_per_batch": 30,
        "concept_relation_max_per_call": 60,
        "concept_relation_group_concepts": 30,
        "concept_relation_group_overlap": 10,
        "concept_relation_max_calls": 25,
        "concept_extraction_max_output_tokens": 4096,
        "concept_extraction_min_split_chars": 600,
        "concept_extraction_max_split_depth": 5,
        "concept_relation_text_chars": 7000,
        "concept_extraction_known_concepts_max": 250,
        "concept_extraction_progress_ttl_seconds": 3600,
        "concept_importance_guidance": "Different concept importance guidance.",
        "relation_importance_guidance": "Different relation importance guidance.",
    }

    def _load_handler_module():
        module = sys.modules.get(PACKAGE)
        if module is None:
            package = types.ModuleType(PACKAGE)
            package.__path__ = [str(PLUGIN_DIR)]
            sys.modules[PACKAGE] = package
        return importlib.import_module(PACKAGE + ".graphrag_handler")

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

    def _companions(field):
        """Companion kwargs that keep the cross-field overlap rule valid."""
        if field == "concept_relation_group_concepts":
            return {"concept_relation_group_overlap": 0}
        if field == "concept_relation_group_overlap":
            return {"concept_relation_group_concepts": 500}
        return {}

    def _assert_rejected(kwargs):
        handler_mod = _load_handler_module()
        try:
            handler_mod.Neo4jGraphRAGConfig(**kwargs)
        except ValidationError:
            return
        raise AssertionError(f"expected ValidationError for {kwargs!r}")

    def test_config_defaults_and_descriptions():
        handler_mod = _load_handler_module()
        cfg = handler_mod.Neo4jGraphRAGConfig()
        for field, (default, _lo, _hi) in BATCH_FIELDS.items():
            assert getattr(cfg, field) == default, field
            assert handler_mod.Neo4jGraphRAGConfig.model_fields[field].default == default, field
            assert handler_mod.Neo4jGraphRAGConfig.model_fields[field].description, field
        for field in GUIDANCE_FIELDS:
            value = getattr(cfg, field)
            assert isinstance(value, str) and value.strip(), field
            assert handler_mod.Neo4jGraphRAGConfig.model_fields[field].description, field
            lowered = value.lower()
            assert "importance" in lowered, field
            assert "descending" in lowered, field
        assert handler_mod.CONCEPT_BATCH_PIPELINE_VERSION == "1"

    def test_config_validation_bounds_reject_invalid_values():
        for field, (_default, lo, hi) in BATCH_FIELDS.items():
            companions = _companions(field)
            _assert_rejected({field: lo - 1, **companions})
            _assert_rejected({field: hi + 1, **companions})

    def test_config_validation_bounds_accept_boundary_values():
        handler_mod = _load_handler_module()
        for field, (_default, lo, hi) in BATCH_FIELDS.items():
            companions = _companions(field)
            low = handler_mod.Neo4jGraphRAGConfig(**{field: lo, **companions})
            assert getattr(low, field) == lo, field
            high = handler_mod.Neo4jGraphRAGConfig(**{field: hi, **companions})
            assert getattr(high, field) == hi, field

    def test_config_validation_rejects_overlap_not_below_group_concepts():
        handler_mod = _load_handler_module()
        _assert_rejected({"concept_relation_group_concepts": 10, "concept_relation_group_overlap": 10})
        _assert_rejected({"concept_relation_group_concepts": 2})
        ok = handler_mod.Neo4jGraphRAGConfig(
            concept_relation_group_concepts=10, concept_relation_group_overlap=9
        )
        assert ok.concept_relation_group_overlap == 9
        ok_min = handler_mod.Neo4jGraphRAGConfig(
            concept_relation_group_concepts=2, concept_relation_group_overlap=0
        )
        assert ok_min.concept_relation_group_concepts == 2

    def test_parse_config_merges_new_defaults_and_preserves_overrides():
        handler_mod = _load_handler_module()
        dumped = handler_mod.Neo4jGraphRAGConfig.parse_config({
            "neo4j_uri": "bolt://fake",
            "neo4j_user": "u",
            "neo4j_password": None,
        })
        for field, (default, _lo, _hi) in BATCH_FIELDS.items():
            assert dumped[field] == default, field
        for field in GUIDANCE_FIELDS:
            assert isinstance(dumped[field], str) and dumped[field].strip(), field

        overridden = handler_mod.Neo4jGraphRAGConfig.parse_config({
            "neo4j_uri": "bolt://fake",
            "neo4j_user": "u",
            "neo4j_password": None,
            "concept_extraction_batch_chars": 4000,
            "concept_importance_guidance": "Custom concept guidance.",
        })
        assert overridden["concept_extraction_batch_chars"] == 4000
        assert overridden["concept_importance_guidance"] == "Custom concept guidance."
        assert overridden["concept_extraction_max_batches"] == 4

        try:
            handler_mod.Neo4jGraphRAGConfig.parse_config({
                "neo4j_uri": "bolt://fake",
                "neo4j_user": "u",
                "neo4j_password": None,
                "concept_extraction_batch_chars": 10,
            })
        except ValidationError:
            pass
        else:
            raise AssertionError("parse_config must reject out-of-bounds values")

    def test_handler_constructor_stores_defaults_and_overrides():
        handler_mod = _load_handler_module()
        cfg = handler_mod.Neo4jGraphRAGConfig()
        default_handler = _handler()
        for field, (default, _lo, _hi) in BATCH_FIELDS.items():
            assert getattr(default_handler, "_" + field) == default, field
        for field in GUIDANCE_FIELDS:
            assert getattr(default_handler, "_" + field) == getattr(cfg, field), field

        override_handler = _handler(**MATERIAL_OVERRIDES)
        for field, value in MATERIAL_OVERRIDES.items():
            assert getattr(override_handler, "_" + field) == value, field

    def test_concept_phase_settings_exposes_every_new_field():
        async def _run():
            handler_mod = _load_handler_module()
            handler = _fixed_llm(_handler(), "LLM:model")
            settings = await handler.concept_phase_settings()
            for field, (default, _lo, _hi) in BATCH_FIELDS.items():
                assert settings[field] == default, field
            for field in GUIDANCE_FIELDS:
                assert settings[field] == getattr(handler_mod.Neo4jGraphRAGConfig(), field), field
            assert settings["batch_pipeline_version"] == handler_mod.CONCEPT_BATCH_PIPELINE_VERSION
            # deterministic JSON-serializable form
            json.dumps(settings, sort_keys=True, separators=(",", ":"))

        asyncio.run(_run())

    def test_fingerprint_moves_for_every_material_field():
        async def _run():
            base = _fixed_llm(_handler(), "LLM:model")
            base_settings = await base.concept_phase_settings()
            base_fp = await base._concept_fingerprint()
            for field, value in MATERIAL_OVERRIDES.items():
                other = _fixed_llm(_handler(**{field: value}), "LLM:model")
                settings = await other.concept_phase_settings()
                assert settings[field] != base_settings[field], field
                assert settings != base_settings, field
                assert await other._concept_fingerprint() != base_fp, field

        asyncio.run(_run())

    def test_fingerprint_moves_with_batch_pipeline_version():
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

    def test_fingerprint_is_stable_for_same_values():
        async def _run():
            a = _fixed_llm(_handler(), "LLM:model")
            b = _fixed_llm(_handler(), "LLM:model")
            assert await a.concept_phase_settings() == await b.concept_phase_settings()
            assert await a._concept_fingerprint() == await b._concept_fingerprint()
            assert await a.concept_phase_settings() == await a.concept_phase_settings()
            assert await a._concept_fingerprint() == await a._concept_fingerprint()

        asyncio.run(_run())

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

    print(f"\ntest_batch_settings: {len(_tests) - _failed}/{len(_tests)} passed")
    raise SystemExit(1 if _failed else 0)
