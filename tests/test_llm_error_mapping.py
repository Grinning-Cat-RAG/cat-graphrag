"""Standalone, import-safe tests for the LLM-failure -> phase-state mapping.

Covers the graph concept phase contract (``_extract_concept_relations`` /
``_llm_extract_relations``): a failed LLM call must never become a silent
``done``. The cases:

  (a) ``StructuredLLMError`` with unparsable raw -> ``not_ready`` on the first
      attempt, ``error`` afterwards (never ``done``);
  (b) no usable LLM -> ``error`` with the configuration reason;
  (c) a VALID LLM call returning empty concepts AND relations on non-empty
      text -> ``done`` + an ``empty-extraction`` warning (never ``error``);
  (d) a clean extraction still yields ``done`` with the product;
  (e) a partial lenient parse (items dropped) -> ``error`` with ``dropped=<n>``;
  (h) a non-list ``concepts``/``relations`` container counts as dropped items,
      not as zero candidates (MAJOR-1 MINOR-4);
  (i) ``enable_concept_relations=False`` -> ``skipped`` with a reason, never
      ``done`` (MAJOR-1 MINOR-5), and the fingerprint covers the toggle;
  (k) a non-list ``concepts``/``relations`` container (``null``/``0``) is
      coerced to zero parsed items, counted as dropped, and never iterated
      into a ``TypeError``;
  (n) timeouts -> ``not_ready`` at 1x and 2x, ``error`` after the 4x timeout,
      never a warning;
  (o) the spaCy phase ran and produced zero entities -> ``done`` with an
      ``empty-extraction`` warning and ``processed=0``;
  (p) the spaCy phase with no stored points -> ``not_ready`` (unchanged).

The Cat plugin loader imports every ``.py`` under a plugin folder at
activation, so this whole file is inert on import: every import, class and
test lives inside ``if __name__ == "__main__":``. External dependencies are
stubbed in ``sys.modules`` before the plugin module is loaded. Run it as a
plain script:

    python tests/test_llm_error_mapping.py
"""

if __name__ == "__main__":
    import asyncio
    import importlib
    import json
    import os
    import sys
    import types
    from unittest.mock import AsyncMock, patch

    REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    PKG = "catgraphrag_llmtest"

    # ------------------------------------------------------------------
    # Minimal external stubs (installed BEFORE importing the plugin)
    # ------------------------------------------------------------------

    class _StubLog:
        def info(self, *args, **kwargs):
            pass

        def debug(self, *args, **kwargs):
            pass

        def warning(self, *args, **kwargs):
            pass

        def error(self, *args, **kwargs):
            pass

    def _install_structured_llm_stub(services):
        """Minimal ``cat.services.structured_llm`` stand-in.

        ``graphrag_handler`` now imports the class from the core package, but
        this harness stubs ``cat`` with ``__path__=[]``. Register the module
        (and attach it to the stubbed ``cat.services``) before the handler is
        imported; every remaining test patches
        ``graphrag_handler.StructuredLLM`` / raises the stub
        ``StructuredLLMError``.
        """
        module = types.ModuleType("cat.services.structured_llm")

        class StructuredLLMError(Exception):
            def __init__(self, message, raw_text=""):
                super().__init__(message)
                self.raw_text = raw_text

        class StructuredLLMResult:
            def __init__(self, text="", model=None):
                self.text = text
                self.model = model

        class StructuredLLM:
            async def run(self, prompt, llm, output_model, system_prompt=None):
                raise NotImplementedError(
                    "StructuredLLM stub: patch graphrag_handler.StructuredLLM "
                    "in this harness"
                )

        module.StructuredLLM = StructuredLLM
        module.StructuredLLMResult = StructuredLLMResult
        module.StructuredLLMError = StructuredLLMError
        sys.modules["cat.services.structured_llm"] = module
        services.structured_llm = module
        return module

    def _install_rabbit_hole_stub():
        """Pin the core phase base classes to the harness.

        The plugin's ``phases.py`` imports ``cat.rabbit_hole.phases``. The
        core's editable install lets the import system reach the REAL package
        through its meta-path finder even with a stubbed ``cat``, which would
        drag in the whole app; these minimal fakes keep the harness
        self-contained.
        """
        rabbit = types.ModuleType("cat.rabbit_hole")
        rabbit.__path__ = []
        sys.modules["cat.rabbit_hole"] = rabbit

        phases_mod = types.ModuleType("cat.rabbit_hole.phases")
        phases_mod.PHASE_EMBEDDING = "embedding"

        class IngestionPhase:
            id = None
            label = ""
            depends_on = ()
            not_ready_budget_seconds = None
            not_ready_budget_env = None

        class IngestionSource:
            def __init__(self, name="", chat_id=None, **kwargs):
                self.name = name
                self.chat_id = chat_id

        class PhaseResult:
            def __init__(
                self,
                status,
                reason=None,
                retry_after=None,
                processed=None,
                expected=None,
                warnings=None,
            ):
                self.status = status
                self.reason = reason
                self.retry_after = retry_after
                self.processed = processed
                self.expected = expected
                self.warnings = warnings

        phases_mod.IngestionPhase = IngestionPhase
        phases_mod.IngestionSource = IngestionSource
        phases_mod.PhaseResult = PhaseResult
        phases_mod.ReuseDonor = type("ReuseDonor", (), {})
        phases_mod.ReuseStale = type("ReuseStale", (), {})

        chunks_mod = types.ModuleType("cat.rabbit_hole.chunks")
        rabbit.chunks = chunks_mod
        sys.modules["cat.rabbit_hole.chunks"] = chunks_mod

        diagnosis_mod = types.ModuleType("cat.rabbit_hole.diagnosis")
        diagnosis_mod.Finding = type("Finding", (), {})
        diagnosis_mod.PhaseDiagnosis = type("PhaseDiagnosis", (), {})
        rabbit.diagnosis = diagnosis_mod
        sys.modules["cat.rabbit_hole.diagnosis"] = diagnosis_mod

        batching_mod = types.ModuleType("cat.rabbit_hole.batching")
        batching_mod.point_batch_size = lambda: 256
        batching_mod.embed_batch_size = lambda: 64
        rabbit.batching = batching_mod
        sys.modules["cat.rabbit_hole.batching"] = batching_mod

        rabbit.phases = phases_mod
        sys.modules["cat.rabbit_hole.phases"] = phases_mod
        return phases_mod

    def _install_cat_stub():
        cat_mod = types.ModuleType("cat")
        cat_mod.__path__ = []
        cat_mod.hook = lambda *a, **kwargs: (lambda f: f)
        cat_mod.RecallSettings = type("RecallSettings", (), {})
        cat_mod.VectorDatabaseSettings = type("VectorDatabaseSettings", (), {})
        cat_mod.Embeddings = type("Embeddings", (), {})
        cat_mod.AgenticWorkflowTask = type("AgenticWorkflowTask", (), {})

        class _BaseHandler:
            def __init__(self, **kwargs):
                pass

        cat_mod.BaseVectorDatabaseHandler = _BaseHandler
        cat_mod.log = _StubLog()
        sys.modules["cat"] = cat_mod

        log_mod = types.ModuleType("cat.log")
        log_mod.log = _StubLog()
        sys.modules["cat.log"] = log_mod

        looking = types.ModuleType("cat.looking_glass")
        looking.__path__ = []
        sys.modules["cat.looking_glass"] = looking

        stray = types.ModuleType("cat.looking_glass.stray_cat")
        stray.StrayCat = type("StrayCat", (), {})
        sys.modules["cat.looking_glass.stray_cat"] = stray

        services = types.ModuleType("cat.services")
        services.__path__ = []
        sys.modules["cat.services"] = services
        cat_mod.services = services
        _install_structured_llm_stub(services)
        _install_rabbit_hole_stub()

        factory = types.ModuleType("cat.services.factory")
        factory.__path__ = []
        sys.modules["cat.services.factory"] = factory
        services.factory = factory
        embedder = types.ModuleType("cat.services.factory.embedder")
        embedder.embedding_size = lambda *a, **kwargs: 0
        sys.modules["cat.services.factory.embedder"] = embedder
        factory.embedder = embedder

        db = types.ModuleType("cat.db")
        db.__path__ = []
        sys.modules["cat.db"] = db
        cruds = types.ModuleType("cat.db.cruds")
        cruds.__path__ = []
        sys.modules["cat.db.cruds"] = cruds
        db.cruds = cruds
        ingestions = types.ModuleType("cat.db.cruds.ingestions")
        ingestions.get_status = lambda *a, **kwargs: None
        ingestions.reset_phase_entries = lambda *a, **kwargs: None
        sys.modules["cat.db.cruds.ingestions"] = ingestions
        cruds.ingestions = ingestions

        memory = types.ModuleType("cat.services.memory")
        memory.__path__ = []
        sys.modules["cat.services.memory"] = memory

        models_mod = types.ModuleType("cat.services.memory.models")

        class _PointStruct:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        models_mod.PointStruct = _PointStruct
        models_mod.DocumentRecall = type("DocumentRecall", (), {})
        models_mod.Record = type("Record", (), {})
        models_mod.ScoredPoint = type("ScoredPoint", (), {})
        models_mod.UpdateResult = type("UpdateResult", (), {})
        # the core's enum: one copy for every harness (graph_fakes.py), checked against the core
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from graph_fakes import StubVectorMemoryType

        models_mod.VectorMemoryType = StubVectorMemoryType
        sys.modules["cat.services.memory.models"] = models_mod

    def _install_neo4j_stub():
        neo4j_mod = types.ModuleType("neo4j")
        neo4j_mod.AsyncGraphDatabase = type("AsyncGraphDatabase", (), {})
        neo4j_mod.AsyncDriver = type("AsyncDriver", (), {})
        neo4j_mod.AsyncSession = type("AsyncSession", (), {})
        sys.modules["neo4j"] = neo4j_mod

        exceptions_mod = types.ModuleType("neo4j.exceptions")
        exceptions_mod.Neo4jError = type("Neo4jError", (), {})
        sys.modules["neo4j.exceptions"] = exceptions_mod

    def _install_langchain_stub():
        lc = types.ModuleType("langchain_core")
        lc.__path__ = []
        sys.modules["langchain_core"] = lc

        docs = types.ModuleType("langchain_core.documents")
        docs.Document = type("Document", (), {})
        sys.modules["langchain_core.documents"] = docs

        # The NATIVE structured-output branch imports RunnableConfig lazily;
        # a plain callable class is enough for the harness.
        runnables = types.ModuleType("langchain_core.runnables")
        runnables.RunnableConfig = type("RunnableConfig", (), {})
        sys.modules["langchain_core.runnables"] = runnables

    def _install_langdetect_stub():
        langdetect_mod = types.ModuleType("langdetect")

        class DetectorFactory:
            seed = 0

        setattr(langdetect_mod, "DetectorFactory", DetectorFactory)
        setattr(langdetect_mod, "detect_langs", lambda text: [])
        sys.modules["langdetect"] = langdetect_mod

    def _install_spacy_stubs():
        def _forbidden(*args, **kwargs):
            raise AssertionError("real spaCy must not be loaded inside the test")

        spacy_mod = types.ModuleType("spacy")
        spacy_mod.__path__ = []
        setattr(spacy_mod, "load", _forbidden)
        sys.modules["spacy"] = spacy_mod

        util_mod = types.ModuleType("spacy.util")
        setattr(util_mod, "is_package", lambda name: True)
        sys.modules["spacy.util"] = util_mod

        cli_mod = types.ModuleType("spacy.cli")
        cli_mod.__path__ = []
        sys.modules["spacy.cli"] = cli_mod

        download_mod = types.ModuleType("spacy.cli.download")
        setattr(download_mod, "download", _forbidden)
        sys.modules["spacy.cli.download"] = download_mod

        language_mod = types.ModuleType("spacy.language")
        setattr(language_mod, "Language", type("Language", (), {}))
        sys.modules["spacy.language"] = language_mod

        tokens_mod = types.ModuleType("spacy.tokens")
        setattr(tokens_mod, "Doc", type("Doc", (), {}))
        sys.modules["spacy.tokens"] = tokens_mod

    def _install_pydantic_stub():
        """Keep real pydantic when importable (real field validation).

        Returns ``True`` when the real package is in use. The minimal stub is
        only a fallback for harnesses that run without pydantic installed; it
        does NOT enforce field constraints.
        """
        try:
            import pydantic  # noqa: F401 - real validation when available
        except ImportError:
            pass
        else:
            return True

        pydantic_mod = types.ModuleType("pydantic")

        class Field:
            def __init__(self, default=None, *, default_factory=None, **kwargs):
                self.default = default
                self.default_factory = default_factory

        class ConfigDict(dict):
            pass

        class BaseModel:
            def __init__(self, **kwargs):
                for name, value in kwargs.items():
                    setattr(self, name, value)

        def BeforeValidator(fn):
            return fn

        def create_model(name, **kwargs):
            return type(name, (BaseModel,), {})

        def model_validator(*args, **kwargs):
            def decorator(fn):
                return fn

            return decorator

        setattr(pydantic_mod, "Field", Field)
        setattr(pydantic_mod, "ConfigDict", ConfigDict)
        setattr(pydantic_mod, "BaseModel", BaseModel)
        setattr(pydantic_mod, "BeforeValidator", BeforeValidator)
        setattr(pydantic_mod, "create_model", create_model)
        setattr(pydantic_mod, "model_validator", model_validator)
        sys.modules["pydantic"] = pydantic_mod
        return False

    _install_cat_stub()
    _install_neo4j_stub()
    _install_langchain_stub()
    _install_langdetect_stub()
    _install_spacy_stubs()
    _install_pydantic_stub()

    _pkg = types.ModuleType(PKG)
    _pkg.__path__ = [REPO_ROOT]
    sys.modules[PKG] = _pkg

    graphrag_handler = importlib.import_module(f"{PKG}.graphrag_handler")

    # The handler imports ``StructuredLLMError`` from the core module; the
    # stub registered above is the very class the handler catches.
    StructuredLLMError = sys.modules["cat.services.structured_llm"].StructuredLLMError

    # ------------------------------------------------------------------
    # Fakes / helpers
    # ------------------------------------------------------------------

    class _Point:
        def __init__(self, pid, text, metadata=None):
            self.id = pid
            self.payload = {
                "page_content": text,
                "metadata": metadata or {},
            }

    def _points(text="Some document text with concepts."):
        return [_Point("doc1", text)]

    def _meta_point(pid, text, **metadata):
        return _Point(pid, text, metadata)

    def _iter_points(points):
        """A paged ``iter_source_points`` stand-in yielding ``points`` as one page."""
        async def iter_source_points(self, collection_name, source, chat_id=None, with_vectors=True, page_size=None):
            if points:
                yield list(points)

        return iter_source_points

    _BINARY_SEGMENT = "%PDF-1.5\n\x00\x01\x02 binary catalogue-card bytes \ufffd\ufffd"

    class _Result:
        """Stand-in for ``StructuredLLMResult`` (only ``.model``/``.text``)."""

        def __init__(self, model, text):
            self.model = model
            self.text = text

    class _FakeStructuredLLM:
        behavior = None
        calls = 0
        prompts = []

        async def run(self, prompt, llm, output_model):
            type(self).calls += 1
            type(self).prompts.append(prompt)
            return type(self).behavior()

    def _make_handler():
        handler = graphrag_handler.GraphRAGHandler(
            neo4j_uri="bolt://fake",
            neo4j_user="u",
            neo4j_password="p",
            enable_concept_relations=True,
        )
        handler.agent_id = "agent_test"
        handler._store_concept_relations = AsyncMock()
        handler._concept_fingerprint = AsyncMock(return_value="gen-test")
        return handler

    def _reset_fake():
        _FakeStructuredLLM.calls = 0
        _FakeStructuredLLM.prompts = []
        _FakeStructuredLLM.behavior = None

    # ------------------------------------------------------------------
    # Tests
    # ------------------------------------------------------------------

    async def test_a_structured_error_is_never_done():
        _reset_fake()
        _FakeStructuredLLM.behavior = lambda: (_ for _ in ()).throw(
            StructuredLLMError("unparsable", "not json at all")
        )
        handler = _make_handler()

        with patch.object(graphrag_handler, "StructuredLLM", _FakeStructuredLLM):
            first = await handler._extract_concept_relations(
                "src-a", _points(), llm=object()
            )
            second = await handler._extract_concept_relations(
                "src-a", _points(), llm=object()
            )

        assert first["status"] == "not_ready", first
        assert first["status"] != "done", first
        assert "not json at all" in (first.get("reason") or ""), first
        assert second["status"] == "error", second
        assert "not json at all" in (second.get("reason") or ""), second
        assert _FakeStructuredLLM.calls == 2, _FakeStructuredLLM.calls
        handler._store_concept_relations.assert_not_awaited()
        print("PASS (a) StructuredLLMError -> not_ready then error, never done")

    async def test_b_no_llm_is_configuration_error():
        handler = _make_handler()
        handler._resolve_agent_llm = AsyncMock(return_value=None)

        outcome = await handler._extract_concept_relations(
            "src-b", _points(), llm=None, stray_cat=None
        )

        assert outcome["status"] == "error", outcome
        assert outcome["reason"] == (
            "no LLM configured for graph concept extraction"
        ), outcome
        handler._store_concept_relations.assert_not_awaited()
        print("PASS (b) no LLM -> error with the configuration reason")

    async def test_c_valid_empty_is_done_with_warning():
        """A VALID LLM call returning empty concepts AND relations on non-empty
        text is ``done`` with an ``empty-extraction`` warning (never ``error``):
        the call ran, the content simply has no concepts."""
        _reset_fake()
        raw = '{"concepts": [], "relations": []}'
        _FakeStructuredLLM.behavior = lambda: _Result(
            {"concepts": [], "relations": []}, raw
        )
        handler = _make_handler()

        with patch.object(graphrag_handler, "StructuredLLM", _FakeStructuredLLM):
            first = await handler._extract_concept_relations(
                "src-c", _points(), llm=object()
            )
            # A second run stays ``done``: no not_ready -> error transition.
            second = await handler._extract_concept_relations(
                "src-c", _points(), llm=object()
            )

        for outcome in (first, second):
            assert outcome["status"] == "done", outcome
            assert outcome["status"] != "error", outcome
            assert outcome["processed"] == 0, outcome
            warnings = outcome.get("warnings") or []
            assert len(warnings) == 1, outcome
            assert warnings[0]["code"] == "empty-extraction", outcome
            assert "chars" in warnings[0]["message"], outcome
            assert "src-c" in warnings[0]["message"], outcome
        handler._store_concept_relations.assert_not_awaited()
        print("PASS (c) valid empty extraction -> done + empty-extraction warning")

    async def test_d_clean_extraction_is_done_with_product():
        _reset_fake()
        product = {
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
        _FakeStructuredLLM.behavior = lambda: _Result(product, json.dumps(product))
        handler = _make_handler()

        with patch.object(graphrag_handler, "StructuredLLM", _FakeStructuredLLM):
            outcome = await handler._extract_concept_relations(
                "src-d", _points(), llm=object()
            )

        assert outcome["status"] == "done", outcome
        assert outcome["processed"] == 1, outcome
        handler._store_concept_relations.assert_awaited_once()
        stored = handler._store_concept_relations.await_args.args[1]
        assert len(stored["concepts"]) == 2, stored
        assert len(stored["relations"]) == 1, stored
        print("PASS (d) clean extraction -> done with the product")

    async def test_e_partial_extraction_reports_dropped_count():
        _reset_fake()
        raw = json.dumps(
            {
                "concepts": [
                    {"type": "CONCEPT", "text": "A"},
                    {"type": "CONCEPT", "text": "B"},
                ],
                "relations": [
                    {"type": "IS_A", "origin": "A", "destination": "B", "text": ""},
                    {"type": "NOT_A_TYPE", "origin": "A", "destination": "B", "text": ""},
                    {"type": "IS_A", "origin": "", "destination": "B", "text": ""},
                ],
            }
        )
        _FakeStructuredLLM.behavior = lambda: (_ for _ in ()).throw(
            StructuredLLMError("schema validation failed", raw)
        )
        handler = _make_handler()

        with patch.object(graphrag_handler, "StructuredLLM", _FakeStructuredLLM):
            outcome = await handler._extract_concept_relations(
                "src-e", _points(), llm=object()
            )

        assert outcome["status"] == "error", outcome
        assert "dropped=2" in (outcome.get("reason") or ""), outcome
        handler._store_concept_relations.assert_not_awaited()
        print("PASS (e) partial extraction -> error with dropped=2")

    async def test_h_non_list_items_count_as_dropped():
        """MINOR-4: a non-list concepts/relations container is a malformed
        payload whose items were ALL dropped — never 0 candidates."""
        handler = _make_handler()
        raw_bad_concepts = json.dumps(
            {
                "concepts": {"Algebra": "a branch of mathematics"},
                "relations": [
                    {"type": "IS_A", "origin": "A", "destination": "B", "text": "A is a B"}
                ],
            }
        )
        raw_bad_relations = json.dumps(
            {
                "concepts": [{"type": "DEFINITION", "text": "A"}],
                "relations": {"A": "B"},
            }
        )
        for raw in (raw_bad_concepts, raw_bad_relations):
            _reset_fake()
            _FakeStructuredLLM.behavior = lambda raw=raw: (_ for _ in ()).throw(
                StructuredLLMError("schema validation failed", raw)
            )
            handler._store_concept_relations.reset_mock()
            with patch.object(graphrag_handler, "StructuredLLM", _FakeStructuredLLM):
                outcome = await handler._extract_concept_relations(
                    "src-h", _points(), llm=object()
                )
            assert outcome["status"] == "error", (raw, outcome)
            assert "dropped=1" in (outcome.get("reason") or ""), (raw, outcome)
            handler._store_concept_relations.assert_not_awaited()
        print("PASS (h) non-list payload containers count as dropped")

    async def test_i_disabled_feature_is_skipped_not_done():
        """MINOR-5: with the feature off there is no product, so the phase is
        ``skipped`` with a reason. The fingerprint still covers the toggle, so
        enabling it later re-runs the phase."""
        disabled = graphrag_handler.GraphRAGHandler(
            neo4j_uri="bolt://fake",
            neo4j_user="u",
            neo4j_password="p",
            enable_concept_relations=False,
        )
        disabled.agent_id = "agent_test"

        with patch.object(
                 type(disabled),
                 "iter_source_points",
                 new=_iter_points(_points()),
             ), \
             patch.object(
                 type(disabled),
                 "purge_source_graph_artifacts",
                 new=AsyncMock(return_value=0),
             ), \
             patch.object(
                 type(disabled), "_extract_concept_relations", new=AsyncMock()
             ) as extract:
            outcome = await disabled.run_llm_extraction_phase("src-i", "declarative")

        assert outcome["status"] == "skipped", outcome
        assert outcome["status"] != "done", outcome
        assert "disabled" in (outcome.get("reason") or ""), outcome
        extract.assert_not_awaited()

        enabled = graphrag_handler.GraphRAGHandler(
            neo4j_uri="bolt://fake",
            neo4j_user="u",
            neo4j_password="p",
            enable_concept_relations=True,
        )
        enabled.agent_id = "agent_test"
        assert await disabled._concept_fingerprint() != await enabled._concept_fingerprint(), (
            "the concept fingerprint must include the enable toggle"
        )
        print("PASS (i) disabled feature -> skipped with a reason; toggle in fingerprint")

    # ------------------------------------------------------------------
    # F2 MINOR/INFO items: malformed containers.
    # ------------------------------------------------------------------

    async def test_k_non_iterable_container_is_dropped_not_raised():
        """MINOR (a): a ``concepts: null`` (or ``concepts: 0``) payload must
        not raise while being iterated. It is a malformed container whose
        items were all dropped, so the result is ``error`` with
        ``dropped>=1`` and the raw prefix — never an exception, never ``done``."""
        for bad in (None, 0):
            _reset_fake()
            raw = json.dumps(
                {
                    "concepts": bad,
                    "relations": [
                        {
                            "type": "IS_A",
                            "origin": "A",
                            "destination": "B",
                            "text": "A is a B",
                        }
                    ],
                }
            )
            _FakeStructuredLLM.behavior = lambda raw=raw: (_ for _ in ()).throw(
                StructuredLLMError("schema validation failed", raw)
            )
            handler = _make_handler()

            with patch.object(graphrag_handler, "StructuredLLM", _FakeStructuredLLM):
                outcome = await handler._extract_concept_relations(
                    "src-k", _points(), llm=object()
                )

            assert outcome["status"] == "error", (bad, outcome)
            assert outcome["status"] != "done", (bad, outcome)
            assert "dropped=1" in (outcome.get("reason") or ""), (bad, outcome)
            assert raw[:120] in (outcome.get("reason") or ""), (bad, outcome)
            handler._store_concept_relations.assert_not_awaited()
        print("PASS (k) non-iterable concepts container -> error, dropped>=1")

    async def test_n_timeout_is_not_ready_then_error():
        """A timeout escalates 1x -> 2x -> 4x: ``not_ready`` for the first two
        attempts, terminal ``error`` after the 4x attempt times out — never the
        empty-extraction warning."""
        _reset_fake()
        _FakeStructuredLLM.behavior = lambda: (_ for _ in ()).throw(
            TimeoutError("deadline exceeded")
        )
        handler = _make_handler()

        with patch.object(graphrag_handler, "StructuredLLM", _FakeStructuredLLM):
            first = await handler._extract_concept_relations(
                "src-n", _points(), llm=object()
            )
            second = await handler._extract_concept_relations(
                "src-n", _points(), llm=object()
            )
            third = await handler._extract_concept_relations(
                "src-n", _points(), llm=object()
            )

        assert first["status"] == "not_ready", first
        assert first.get("warnings") is None, first
        assert second["status"] == "not_ready", second
        assert second.get("warnings") is None, second
        assert third["status"] == "error", third
        assert "timed out" in (third.get("reason") or ""), third
        assert third.get("warnings") is None, third
        assert _FakeStructuredLLM.calls == 3, _FakeStructuredLLM.calls
        handler._store_concept_relations.assert_not_awaited()
        print("PASS (n) timeout escalates 1x -> 2x -> 4x, then error")

    async def test_n2_timeout_success_resets_escalation():
        """A successful extraction after a timeout clears the escalation: the
        next timeout starts again from the base 1x timeout."""
        _reset_fake()
        product = {
            "concepts": [{"type": "CONCEPT", "text": "Algebra"}],
            "relations": [
                {
                    "type": "RELATED_TO",
                    "origin": "Algebra",
                    "destination": "Calculus",
                    "text": "Algebra precedes Calculus",
                }
            ],
        }
        sequence = [
            TimeoutError("deadline exceeded"),
            _Result(product, json.dumps(product)),
            _Result(product, json.dumps(product)),
            TimeoutError("deadline exceeded"),
        ]

        def behavior():
            item = sequence.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item

        _FakeStructuredLLM.behavior = behavior
        handler = _make_handler()

        with patch.object(graphrag_handler, "StructuredLLM", _FakeStructuredLLM):
            first = await handler._extract_concept_relations(
                "src-n2", _points(), llm=object()
            )
            second = await handler._extract_concept_relations(
                "src-n2", _points(), llm=object()
            )
            third = await handler._extract_concept_relations(
                "src-n2", _points(), llm=object()
            )

        assert first["status"] == "not_ready", first
        assert second["status"] == "done", second
        assert third["status"] == "not_ready", third
        assert "timed out" in (third.get("reason") or ""), third
        print("PASS (n2) timeout success resets the escalation state")

    async def test_o_spacy_zero_entities_is_done_with_warning():
        """The spaCy phase RAN and produced zero entities -> ``done`` with an
        ``empty-extraction`` warning and ``processed=0`` (never ``error``)."""
        handler = _make_handler()
        point = _Point("doc1", "Formula-only content with no named entities.")

        async def iter_source_points(self, collection_name, source, chat_id=None, with_vectors=True, page_size=None):
            yield [point]

        with patch.object(
            type(handler),
            "purge_source_graph_artifacts",
            new=AsyncMock(return_value=1),
        ), patch.object(
            type(handler),
            "iter_source_points",
            new=iter_source_points,
        ), patch.object(
            type(handler),
            "_create_similarity_relationships",
            new=AsyncMock(),
        ), patch.object(
            type(handler),
            "_extract_document_graph",
            new=AsyncMock(return_value=None),
        ):
            outcome = await handler.run_spacy_extraction_phase("src-spacy", "declarative")

        assert outcome["status"] == "done", outcome
        assert outcome["status"] != "error", outcome
        assert outcome["processed"] == 0, outcome
        warnings = outcome.get("warnings") or []
        assert len(warnings) == 1, outcome
        assert warnings[0]["code"] == "empty-extraction", outcome
        message = warnings[0]["message"]
        assert message.startswith("no entities found in "), message
        assert "chars of 1 chunks" in message, message
        assert "'src-spacy'" in message, message
        print("PASS (o) spaCy zero entities -> done + empty-extraction warning")

    async def test_p_spacy_no_points_is_an_error():
        """No stored points: the embedding phase stores them before the graph
        phases run, so their absence is an error (a wait would hold the lock of
        the source for the whole not-ready budget). Nothing is purged."""
        handler = _make_handler()

        async def iter_source_points(self, collection_name, source, chat_id=None, with_vectors=True, page_size=None):
            for _ in ():
                yield _

        with patch.object(
            type(handler),
            "purge_source_graph_artifacts",
            new=AsyncMock(return_value=0),
        ) as purge, patch.object(
            type(handler),
            "iter_source_points",
            new=iter_source_points,
        ):
            outcome = await handler.run_spacy_extraction_phase("src-empty", "declarative")

        assert outcome["status"] == "error" and "src-empty" in outcome["reason"], outcome
        purge.assert_not_awaited()
        print("PASS (p) spaCy no points -> error, nothing purged")

    async def test_q_card_binary_segments_alone_are_skipped_input():
        """(a) A source whose store order puts binary CATALOG card segments
        first and one prose chunk last must extract from the PROSE only: the
        binary bytes never reach the LLM and the result is a real product."""
        _reset_fake()
        product = {
            "concepts": [
                {"type": "CONCEPT", "text": "Algebra"},
                {"type": "CONCEPT", "text": "Mathematics"},
            ],
            "relations": [
                {
                    "type": "IS_A",
                    "origin": "Algebra",
                    "destination": "Mathematics",
                    "text": "Algebra is a branch of mathematics",
                }
            ],
        }
        _FakeStructuredLLM.behavior = lambda: _Result(product, json.dumps(product))
        handler = _make_handler()
        card = _meta_point(
            "card", _BINARY_SEGMENT,
            is_catalogue_card=True,
            is_catalogue_card_segment=True,
            chunk_index=0,
        )
        prose = _meta_point(
            "prose",
            "Algebra is a branch of mathematics that studies symbols.",
            is_catalogue_card=False,
            chunk_index=1,
        )

        with patch.object(
            type(handler),
            "iter_source_points",
            new=_iter_points([card, prose]),
        ), patch.object(
            type(handler),
            "purge_source_graph_artifacts",
            new=AsyncMock(return_value=0),
        ), patch.object(
            type(handler),
            "_resolve_agent_llm",
            new=AsyncMock(return_value=object()),
        ), patch.object(graphrag_handler, "StructuredLLM", _FakeStructuredLLM):
            outcome = await handler.run_llm_extraction_phase("src-q", "declarative")

        assert outcome["status"] == "done", outcome
        assert outcome["processed"] == 1, outcome
        prompt = _FakeStructuredLLM.prompts[0]
        assert "Algebra is a branch of mathematics that studies symbols." in prompt
        assert "%PDF" not in prompt, prompt
        assert "catalogue-card bytes" not in prompt, prompt
        handler._store_concept_relations.assert_awaited_once()
        stored = handler._store_concept_relations.await_args.args[1]
        assert len(stored["concepts"]) == 2, stored
        assert len(stored["relations"]) == 1, stored
        print("PASS (q) binary card segments never reach the extractor")

    async def test_r_only_binary_points_is_done_with_empty_warning():
        """(b) A source made ONLY of binary/card points stays a completed
        extraction with an ``empty-extraction`` warning: the LLM is never
        called on unreadable bytes, and it is not a retryable failure."""
        _reset_fake()
        handler = _make_handler()
        points = [
            _meta_point(
                "card1", _BINARY_SEGMENT,
                is_catalogue_card=True,
                is_catalogue_card_segment=True,
                chunk_index=0,
            ),
            _meta_point(
                "card2", "%PDF-1.5\n\x00\x00 more binary",
                is_catalogue_card=True,
                chunk_index=1,
            ),
        ]

        with patch.object(
            type(handler),
            "iter_source_points",
            new=_iter_points(points),
        ), patch.object(
            type(handler),
            "purge_source_graph_artifacts",
            new=AsyncMock(return_value=0),
        ), patch.object(
            type(handler),
            "_resolve_agent_llm",
            new=AsyncMock(return_value=object()),
        ), patch.object(graphrag_handler, "StructuredLLM", _FakeStructuredLLM):
            outcome = await handler.run_llm_extraction_phase("src-r", "declarative")

        assert outcome["status"] == "done", outcome
        assert outcome["processed"] == 0, outcome
        assert _FakeStructuredLLM.calls == 0, _FakeStructuredLLM.calls
        warnings = outcome.get("warnings") or []
        assert len(warnings) == 1, outcome
        assert warnings[0]["code"] == "empty-extraction", outcome
        assert "src-r" in warnings[0]["message"], warnings[0]
        handler._store_concept_relations.assert_not_awaited()
        print("PASS (r) only binary points -> done + empty-extraction warning")

    async def test_s_extraction_input_is_ordered_by_start_index():
        """(c) Survivors are concatenated in ``start_index`` ascending order;
        ``start_index`` wins over ``chunk_index`` when both are present."""
        _reset_fake()
        product = {
            "concepts": [{"type": "CONCEPT", "text": "Algebra"}],
            "relations": [
                {
                    "type": "IS_A",
                    "origin": "Algebra",
                    "destination": "Mathematics",
                    "text": "Algebra is a branch of mathematics",
                }
            ],
        }
        _FakeStructuredLLM.behavior = lambda: _Result(product, json.dumps(product))
        handler = _make_handler()
        points = [
            _meta_point("p30", "THIRTY comes last.", start_index=30, chunk_index=0),
            _meta_point("p5", "FIVE comes first.", start_index=5, chunk_index=999),
            _meta_point("p20", "TWENTY comes second.", start_index=20, chunk_index=1),
            _meta_point("p10", "TEN comes third.", start_index=10, chunk_index=2),
        ]

        with patch.object(graphrag_handler, "StructuredLLM", _FakeStructuredLLM):
            outcome = await handler._extract_concept_relations(
                "src-s", points, llm=object()
            )

        assert outcome["status"] == "done", outcome
        prompt = _FakeStructuredLLM.prompts[0]
        assert (
            prompt.index("FIVE comes first.")
            < prompt.index("TEN comes third.")
            < prompt.index("TWENTY comes second.")
            < prompt.index("THIRTY comes last.")
        ), prompt
        print("PASS (s) extraction input ordered by start_index")

    async def test_t_card_flagged_textual_point_is_still_used():
        """(d) The CATALOG metadata leak marks a real prose chunk as a card:
        content wins, so a clearly textual card-flagged point is still input."""
        _reset_fake()
        product = {
            "concepts": [{"type": "CONCEPT", "text": "Algebra"}],
            "relations": [
                {
                    "type": "IS_A",
                    "origin": "Algebra",
                    "destination": "Mathematics",
                    "text": "Algebra is a branch of mathematics",
                }
            ],
        }
        _FakeStructuredLLM.behavior = lambda: _Result(product, json.dumps(product))
        handler = _make_handler()
        leaked = _meta_point(
            "leaked",
            "Real prose about algebra that drives the concept graph.",
            is_catalogue_card=True,
            is_catalogue_card_segment=True,
            start_index=0,
        )

        with patch.object(graphrag_handler, "StructuredLLM", _FakeStructuredLLM):
            outcome = await handler._extract_concept_relations(
                "src-t", [leaked], llm=object()
            )

        assert outcome["status"] == "done", outcome
        prompt = _FakeStructuredLLM.prompts[0]
        assert "Real prose about algebra" in prompt, prompt
        handler._store_concept_relations.assert_awaited_once()
        print("PASS (t) card-flagged but clearly textual point is still used")

    async def test_u_readable_prose_with_leaked_full_card_is_kept():
        """(u/a) A readable prose chunk carrying leaked ``full_card`` +
        ``is_catalogue_card`` metadata IS kept: flags never veto content."""
        handler = _make_handler()
        leaked = _meta_point(
            "leaked",
            "Questa e una frase di prosa italiana leggibile, non una card.",
            full_card="# CATALOGUE CARD\n## Initial page\nvecchia card",
            is_catalogue_card=True,
            is_catalogue_card_segment=True,
        )

        selected = handler._select_extraction_text_points([leaked])

        assert [p.id for p in selected] == ["leaked"], [p.id for p in selected]
        print("PASS (u) readable prose with leaked full_card is kept")

    async def test_v_card_header_content_is_dropped():
        """(b) A real card segment whose content starts with the catalogue-card
        header is dropped, even without any flag."""
        handler = _make_handler()
        card = _meta_point(
            "card", "# CATALOGUE CARD\n## Initial page\nCARD BODY"
        )
        prose = _meta_point("prose", "Real prose survives the filter.")

        selected = handler._select_extraction_text_points([card, prose])

        assert [p.id for p in selected] == ["prose"], [p.id for p in selected]
        print("PASS (v) card-header content is dropped")

    async def test_w_binary_point_is_dropped():
        """(c) A binary-looking point is dropped regardless of its flags."""
        handler = _make_handler()
        binary = _meta_point(
            "binary",
            "%PDF-1.5\n\x00\x01 binary",
            is_catalogue_card=False,
        )
        prose = _meta_point("prose", "Real prose survives the filter.")

        selected = handler._select_extraction_text_points([binary, prose])

        assert [p.id for p in selected] == ["prose"], [p.id for p in selected]
        print("PASS (w) binary point is dropped")

    async def test_x_image_point_is_dropped():
        """(d) An image point is dropped: its content is only a placeholder."""
        handler = _make_handler()
        image = _meta_point("img", "[Image] scan.pdf", image=True)
        prose = _meta_point("prose", "Real prose survives the filter.")

        selected = handler._select_extraction_text_points([image, prose])

        assert [p.id for p in selected] == ["prose"], [p.id for p in selected]
        print("PASS (x) image point is dropped")

    async def test_y_empty_after_drops_is_done_with_empty_extraction():
        """(e) When every point is unusable the extraction is still ``done``
        with an ``empty-extraction`` warning (not a retryable failure)."""
        _reset_fake()
        handler = _make_handler()
        points = [
            _meta_point("img", "[Image] scan.pdf", image=True),
            _meta_point("binary", "%PDF-1.5\n\x00\x01 binary"),
            _meta_point("card", "# CATALOGUE CARD\nCARD BODY"),
        ]

        with patch.object(graphrag_handler, "StructuredLLM", _FakeStructuredLLM):
            outcome = await handler._extract_concept_relations(
                "src-empty", points, llm=object()
            )

        assert outcome["status"] == "done", outcome
        assert outcome["processed"] == 0, outcome
        assert _FakeStructuredLLM.calls == 0, _FakeStructuredLLM.calls
        warnings = outcome.get("warnings") or []
        assert len(warnings) == 1, outcome
        assert warnings[0]["code"] == "empty-extraction", outcome
        print("PASS (y) empty-after-drops -> done + empty-extraction")

    async def _main():
        await test_a_structured_error_is_never_done()
        await test_b_no_llm_is_configuration_error()
        await test_c_valid_empty_is_done_with_warning()
        await test_d_clean_extraction_is_done_with_product()
        await test_e_partial_extraction_reports_dropped_count()
        await test_h_non_list_items_count_as_dropped()
        await test_i_disabled_feature_is_skipped_not_done()
        await test_k_non_iterable_container_is_dropped_not_raised()
        await test_n_timeout_is_not_ready_then_error()
        await test_n2_timeout_success_resets_escalation()
        await test_o_spacy_zero_entities_is_done_with_warning()
        await test_p_spacy_no_points_is_an_error()
        await test_q_card_binary_segments_alone_are_skipped_input()
        await test_r_only_binary_points_is_done_with_empty_warning()
        await test_s_extraction_input_is_ordered_by_start_index()
        await test_t_card_flagged_textual_point_is_still_used()
        await test_u_readable_prose_with_leaked_full_card_is_kept()
        await test_v_card_header_content_is_dropped()
        await test_w_binary_point_is_dropped()
        await test_x_image_point_is_dropped()
        await test_y_empty_after_drops_is_done_with_empty_extraction()

    try:
        asyncio.run(_main())
    except AssertionError as exc:
        print(f"FAIL {exc}")
        sys.exit(1)
    print("OK LLM error mapping (twenty tests)")
