"""Standalone, import-safe tests for the wall-clock LLM-call deadline.

The graph concept phase awaits a structured LLM call. A streaming response has
no overall deadline, so without an explicit wall clock a stalled socket keeps
the phase ``processing`` forever. These cases lock the fix:

  (a) an LLM that never returns -> ``asyncio.wait_for`` fires -> ``not_ready``
      on attempt 1 (NOT ``error``, NOT a hang);
  (b) after the retry budget is exhausted -> ``error`` naming the timeout;
  (c) a normal fast LLM still returns ``done`` with the product;
  (d) the deadline is bounded by ``CAT_INGESTION_LLM_CALL_TIMEOUT_SECONDS``
      (a small value is set in the test);
  (e) streaming is disabled AND reasoning is turned off for the structured
      call (the view passed to ``StructuredLLM`` carries a falsy ``stream`` kwarg
      and the OpenRouter ``reasoning`` override), while the original LLM object
      is left unmodified;
  (j) consecutive timeouts escalate the per-source call timeout 1x -> 2x -> 4x
      and a timeout at 4x is terminal ``error``;
  (k) a non-timeout failure (unparsable raw, length-limit, transient client
      failure) leaves the current timeout multiplier unchanged;
  (l) a terminal success clears the per-source escalation state;
  (m) the escalation state is isolated per source;
  (n) the concept phase's not-ready budget fits a 1x + 2x + 4x sequence plus
      retry sleeps at the default base timeout.

The Cat plugin loader imports every ``.py`` under a plugin folder at
activation, so this whole file is inert on import: every import, class and
test lives inside ``if __name__ == "__main__":``. External dependencies are
stubbed in ``sys.modules`` before the plugin module is loaded. Run it as a
plain script:

    python tests/test_llm_call_deadline.py
"""

if __name__ == "__main__":
    import asyncio
    import importlib
    import json
    import os
    import sys
    import time
    import types
    from unittest.mock import patch

    REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    PKG = "catgraphrag_deadlinetest"
    ENV = "CAT_INGESTION_LLM_CALL_TIMEOUT_SECONDS"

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
        imported; tests that inject behaviour patch
        ``graphrag_handler.StructuredLLM`` themselves.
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

        rabbit = types.ModuleType("cat.rabbit_hole")
        rabbit.__path__ = []
        sys.modules["cat.rabbit_hole"] = rabbit
        chunks = types.ModuleType("cat.rabbit_hole.chunks")
        sys.modules["cat.rabbit_hole.chunks"] = chunks
        rabbit.chunks = chunks
        diagnosis = types.ModuleType("cat.rabbit_hole.diagnosis")
        diagnosis.Finding = type("Finding", (), {})
        diagnosis.PhaseDiagnosis = type("PhaseDiagnosis", (), {})
        sys.modules["cat.rabbit_hole.diagnosis"] = diagnosis
        rabbit.diagnosis = diagnosis
        phases_mod = types.ModuleType("cat.rabbit_hole.phases")
        phases_mod.PHASE_EMBEDDING = "embedding"

        class _IngestionPhase:
            id = None
            label = ""
            depends_on = ()
            not_ready_budget_seconds = None
            not_ready_budget_env = None

        class _IngestionSource:
            def __init__(self, name="", chat_id=None, **kwargs):
                self.name = name
                self.chat_id = chat_id

        class _PhaseResult:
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

        phases_mod.IngestionPhase = _IngestionPhase
        phases_mod.IngestionSource = _IngestionSource
        phases_mod.PhaseResult = _PhaseResult
        phases_mod.ReuseDonor = type("ReuseDonor", (), {})
        phases_mod.ReuseStale = type("ReuseStale", (), {})
        sys.modules["cat.rabbit_hole.phases"] = phases_mod
        rabbit.phases = phases_mod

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

    _install_cat_stub()
    _install_neo4j_stub()
    _install_langchain_stub()
    _install_langdetect_stub()
    _install_spacy_stubs()

    _pkg = types.ModuleType(PKG)
    _pkg.__path__ = [REPO_ROOT]
    sys.modules[PKG] = _pkg

    graphrag_handler = importlib.import_module(f"{PKG}.graphrag_handler")
    phases = importlib.import_module(f"{PKG}.phases")

    # ------------------------------------------------------------------
    # Fakes / helpers
    # ------------------------------------------------------------------

    class _Result:
        """Stand-in for ``StructuredLLMResult`` (only ``.model``/``.text``)."""

        def __init__(self, model, text):
            self.model = model
            self.text = text

    _PRODUCT = {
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

    class _HangingStructuredLLM:
        calls = 0

        async def run(self, prompt, llm, output_model):
            type(self).calls += 1
            await asyncio.Event().wait()

    class _ScriptedStructuredLLM:
        """Raise/return the scripted action for each successive structured call."""

        script = []
        calls = 0

        async def run(self, prompt, llm, output_model):
            type(self).calls += 1
            action = type(self).script.pop(0)
            if isinstance(action, BaseException):
                raise action
            if action == "success":
                return _Result(_PRODUCT, json.dumps(_PRODUCT))
            if action == "hang":
                await asyncio.Event().wait()
            return action

    async def _run_scripted(handler, source, attempts, script):
        _ScriptedStructuredLLM.script = list(script)
        _ScriptedStructuredLLM.calls = 0
        recorded = []
        real_wait_for = graphrag_handler.asyncio.wait_for

        async def _recording_wait_for(awaitable, timeout):
            recorded.append(timeout)
            return await real_wait_for(awaitable, timeout)

        outcomes = []
        with patch.object(
            graphrag_handler.asyncio, "wait_for", _recording_wait_for
        ), patch.object(
            graphrag_handler, "StructuredLLM", _ScriptedStructuredLLM
        ):
            for attempt in attempts:
                outcomes.append(
                    await handler._llm_extract_relations(
                        "text", llm=object(), attempt=attempt, source=source
                    )
                )
        return outcomes, recorded

    def _timeout_error():
        return TimeoutError("deadline exceeded")

    class _FastStructuredLLM:
        async def run(self, prompt, llm, output_model):
            return _Result(_PRODUCT, json.dumps(_PRODUCT))

    class _CapturingStructuredLLM:
        captured = None

        async def run(self, prompt, llm, output_model):
            type(self).captured = llm
            llm.with_structured_output(output_model)
            return _Result(_PRODUCT, json.dumps(_PRODUCT))

    #: The exact OpenRouter HTTP 400 for an endpoint that mandates reasoning.
    _MANDATORY_REASONING_ERROR = (
        "Native structured output failed: Error code: 400 - "
        "{'error': {'message': 'Reasoning is mandatory for this endpoint and "
        "cannot be disabled.'}}"
    )

    class _ReasoningMandatoryOnceStructuredLLM:
        """First structured call rejects disabled reasoning, the retry succeeds."""

        calls = 0
        captured = []

        async def run(self, prompt, llm, output_model):
            type(self).calls += 1
            type(self).captured.append(llm)
            llm.with_structured_output(output_model)
            if type(self).calls == 1:
                raise graphrag_handler.StructuredLLMError(
                    _MANDATORY_REASONING_ERROR, ""
                )
            return _Result(_PRODUCT, json.dumps(_PRODUCT))

    class _ReasoningMandatoryAlwaysStructuredLLM:
        """Every structured call rejects disabled reasoning (terminal error)."""

        calls = 0

        async def run(self, prompt, llm, output_model):
            type(self).calls += 1
            llm.with_structured_output(output_model)
            raise graphrag_handler.StructuredLLMError(
                _MANDATORY_REASONING_ERROR, ""
            )

    class _StreamingLLM:
        """ChatOpenAI-like LLM recording how the structured call is invoked."""
        streaming = True
        extra_body = None
        reasoning = None
        # ChatOpenAI exposes ``extra_body`` as a pydantic field; the plugin only
        # sends the OpenRouter reasoning override to models that accept it.
        model_fields = {"extra_body": None, "reasoning": None}
        openai_api_base = "https://openrouter.ai/api/v1"

        def __init__(self):
            self.structured_kwargs = None
            self.bind_kwargs = None

        def with_structured_output(self, output_model, **kwargs):
            self.structured_kwargs = kwargs
            return self

        def bind(self, **kwargs):
            self.bind_kwargs = kwargs
            clone = _StreamingLLM()
            clone.streaming = kwargs.get("stream", kwargs.get("streaming", True))
            return clone

    class _NonNativeLLM:
        """LLM without native structured output: exercises the fallback path."""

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

        async def ainvoke(self, *args, **kwargs):
            return _Result(_PRODUCT, json.dumps(_PRODUCT))

    def _make_handler():
        handler = graphrag_handler.GraphRAGHandler(
            neo4j_uri="bolt://fake",
            neo4j_user="u",
            neo4j_password="p",
            enable_concept_relations=True,
        )
        handler.agent_id = "agent_test"
        return handler

    def _set_env(value):
        if value is None:
            os.environ.pop(ENV, None)
        else:
            os.environ[ENV] = value

    # ------------------------------------------------------------------
    # Tests
    # ------------------------------------------------------------------

    async def test_a_never_returning_llm_is_not_ready():
        _HangingStructuredLLM.calls = 0
        handler = _make_handler()
        _set_env("0.05")
        started = time.perf_counter()
        try:
            with patch.object(
                graphrag_handler, "StructuredLLM", _HangingStructuredLLM
            ):
                outcome = await handler._llm_extract_relations(
                    "some document text", llm=object(), attempt=1
                )
        finally:
            _set_env(None)
        elapsed = time.perf_counter() - started

        assert outcome["status"] == "not_ready", outcome
        assert outcome["status"] != "error", outcome
        assert "timed out" in (outcome.get("reason") or "").lower(), outcome
        assert outcome.get("retry_after") == 5, outcome
        assert elapsed < 1.0, elapsed
        assert _HangingStructuredLLM.calls == 1, _HangingStructuredLLM.calls
        print("PASS (a) never-returning LLM -> not_ready, bounded (no hang)")

    async def test_b_budget_exhausted_is_error_naming_timeout():
        handler = _make_handler()
        _set_env("10")
        try:
            outcomes, recorded = await _run_scripted(
                handler,
                "src-b",
                [1, 2, 3],
                [_timeout_error(), _timeout_error(), _timeout_error()],
            )
        finally:
            _set_env(None)

        first, second, third = outcomes
        assert first["status"] == "not_ready", first
        assert second["status"] == "not_ready", second
        assert third["status"] == "error", third
        assert recorded == [10.0, 20.0, 40.0], recorded
        reason = (third.get("reason") or "").lower()
        assert "timed out" in reason, third
        assert "40s" in reason, third
        assert "3 attempt" in reason, third
        print("PASS (b) 4x timeout exhausted -> error naming the timeout and attempts")

    async def test_c_fast_llm_still_done_with_product():
        handler = _make_handler()
        _set_env("5")
        try:
            with patch.object(graphrag_handler, "StructuredLLM", _FastStructuredLLM):
                outcome = await handler._llm_extract_relations(
                    "text", llm=object(), attempt=1
                )
        finally:
            _set_env(None)

        assert outcome["status"] == "done", outcome
        assert outcome["concepts"] == _PRODUCT["concepts"], outcome
        assert outcome["relations"] == _PRODUCT["relations"], outcome
        print("PASS (c) fast LLM -> done with the product")

    async def test_d_deadline_bounded_by_env():
        handler = _make_handler()
        _set_env("0.10")
        started = time.perf_counter()
        try:
            with patch.object(
                graphrag_handler, "StructuredLLM", _HangingStructuredLLM
            ):
                outcome = await handler._llm_extract_relations(
                    "text", llm=object(), attempt=1
                )
        finally:
            _set_env(None)
        elapsed = time.perf_counter() - started

        assert outcome["status"] == "not_ready", outcome
        assert elapsed < 1.0, elapsed
        assert graphrag_handler.llm_call_timeout_seconds() == 180.0, (
            graphrag_handler.llm_call_timeout_seconds()
        )
        for bad in ("not-a-number", "-5", "inf", "nan", "0"):
            _set_env(bad)
            try:
                assert graphrag_handler.llm_call_timeout_seconds() == 180.0, bad
            finally:
                _set_env(None)
        print("PASS (d) deadline bounded by the env value; invalid values -> 180s")

    async def test_e_structured_call_disables_streaming_and_reasoning():
        handler = _make_handler()
        llm = _StreamingLLM()
        _set_env("5")
        try:
            with patch.object(
                graphrag_handler, "StructuredLLM", _CapturingStructuredLLM
            ):
                outcome = await handler._llm_extract_relations(
                    "text", llm=llm, attempt=1
                )
        finally:
            _set_env(None)

        assert outcome["status"] == "done", outcome
        captured = _CapturingStructuredLLM.captured
        assert captured is not None, "StructuredLLM was not called"
        # (a) the bound structured request carries stream + reasoning override.
        assert getattr(captured, "streaming", None) is False, captured
        assert llm.structured_kwargs is not None, "structured call not invoked"
        assert llm.structured_kwargs.get("stream") is False, llm.structured_kwargs
        assert llm.structured_kwargs.get("extra_body") == {
            "reasoning": {"enabled": False}
        }, llm.structured_kwargs
        # (c) the original LLM object is untouched by the per-call view.
        assert getattr(llm, "streaming", None) is True, "global LLM was mutated"
        assert llm.extra_body is None, "global LLM extra_body was mutated"
        assert llm.reasoning is None, "global LLM reasoning was mutated"
        print("PASS (e) structured call disables streaming + reasoning, LLM untouched")

    async def test_f_fallback_call_disables_reasoning():
        llm = _NonNativeLLM()
        view = graphrag_handler._without_streaming(llm)
        assert view.bind_kwargs.get("stream") is False, view.bind_kwargs
        assert view.bind_kwargs.get("extra_body") == {
            "reasoning": {"enabled": False}
        }, view.bind_kwargs
        assert llm.extra_body is None, "global LLM extra_body was mutated"
        print("PASS (f) fallback call disables streaming + reasoning, LLM untouched")

    async def test_g_reasoning_override_only_for_openrouter():
        """The ``reasoning`` body field is OpenRouter's: a plain OpenAI-compatible
        endpoint rejects unknown request arguments, so it must not receive it.
        Streaming stays disabled for every provider."""
        for base in ("https://api.openai.com/v1", None):
            llm = _StreamingLLM()
            llm.openai_api_base = base
            view = graphrag_handler._without_streaming(llm)
            view.with_structured_output(object)
            assert llm.structured_kwargs.get("stream") is False, llm.structured_kwargs
            assert "extra_body" not in llm.structured_kwargs, (base, llm.structured_kwargs)
            plain = _NonNativeLLM()
            plain.openai_api_base = base
            bound = graphrag_handler._without_streaming(plain)
            assert "extra_body" not in bound.bind_kwargs, (base, bound.bind_kwargs)
        print("PASS (g) reasoning override sent only to OpenRouter endpoints")

    async def test_h_reasoning_mandatory_falls_back_to_low_effort():
        """A mandatory-reasoning endpoint: retry ONCE with effort=low -> done."""
        handler = _make_handler()
        llm = _StreamingLLM()
        _ReasoningMandatoryOnceStructuredLLM.calls = 0
        _ReasoningMandatoryOnceStructuredLLM.captured = []
        _set_env("5")
        try:
            with patch.object(
                graphrag_handler,
                "StructuredLLM",
                _ReasoningMandatoryOnceStructuredLLM,
            ):
                outcome = await handler._llm_extract_relations(
                    "text", llm=llm, attempt=1
                )
        finally:
            _set_env(None)

        assert outcome["status"] == "done", outcome
        assert outcome["concepts"] == _PRODUCT["concepts"], outcome
        assert _ReasoningMandatoryOnceStructuredLLM.calls == 2, (
            _ReasoningMandatoryOnceStructuredLLM.calls
        )
        captured = _ReasoningMandatoryOnceStructuredLLM.captured
        # first call keeps the default (reasoning disabled) ...
        assert captured[0].call_kwargs.get("extra_body") == {
            "reasoning": {"enabled": False}
        }, captured[0].call_kwargs
        # ... the retry sends the smallest ACCEPTED effort.
        assert captured[1].call_kwargs.get("extra_body") == {
            "reasoning": {"effort": "low"}
        }, captured[1].call_kwargs
        # the global LLM object is never mutated by either view.
        assert getattr(llm, "streaming", None) is True, "global LLM was mutated"
        assert llm.extra_body is None, "global LLM extra_body was mutated"
        assert llm.reasoning is None, "global LLM reasoning was mutated"
        print("PASS (h) reasoning-mandatory endpoint -> retry effort=low -> done")

    async def test_i_reasoning_mandatory_fallback_failure_is_error():
        """The effort=low retry also fails: terminal ``error``, never ``not_ready``."""
        handler = _make_handler()
        llm = _StreamingLLM()
        _ReasoningMandatoryAlwaysStructuredLLM.calls = 0
        _set_env("5")
        try:
            with patch.object(
                graphrag_handler,
                "StructuredLLM",
                _ReasoningMandatoryAlwaysStructuredLLM,
            ):
                outcome = await handler._llm_extract_relations(
                    "text", llm=llm, attempt=1
                )
        finally:
            _set_env(None)

        assert outcome["status"] == "error", outcome
        assert outcome["status"] != "not_ready", outcome
        assert "reasoning cannot be disabled" in (outcome.get("reason") or "").lower(), (
            outcome
        )
        assert _ReasoningMandatoryAlwaysStructuredLLM.calls == 2, (
            _ReasoningMandatoryAlwaysStructuredLLM.calls
        )
        print("PASS (i) reasoning-mandatory fallback failure -> error (terminal)")

    async def test_j_timeout_escalates_1x_2x_4x_then_terminal():
        handler = _make_handler()
        _set_env("10")
        try:
            outcomes, recorded = await _run_scripted(
                handler,
                "src-j",
                [1, 2, 3],
                [_timeout_error(), _timeout_error(), _timeout_error()],
            )
        finally:
            _set_env(None)

        assert [o["status"] for o in outcomes] == [
            "not_ready",
            "not_ready",
            "error",
        ], outcomes
        assert recorded == [10.0, 20.0, 40.0], recorded
        assert "timed out" in (outcomes[0].get("reason") or "").lower(), outcomes[0]
        assert "40s" in (outcomes[2].get("reason") or ""), outcomes[2]
        print("PASS (j) timeout escalates 1x -> 2x -> 4x, terminal at 4x")

    async def test_k_non_timeout_failure_does_not_bump_timeout():
        handler = _make_handler()
        _set_env("10")
        script = [
            _timeout_error(),
            graphrag_handler.StructuredLLMError(
                "schema validation failed", "not json at all"
            ),
            graphrag_handler.StructuredLLMError(
                "output length limit exceeded", "not json at all"
            ),
            graphrag_handler.StructuredLLMError("transient client failure", ""),
            _timeout_error(),
            _timeout_error(),
        ]
        try:
            outcomes, recorded = await _run_scripted(
                handler, "src-k", [1, 1, 1, 1, 2, 3], script
            )
        finally:
            _set_env(None)

        assert [o["status"] for o in outcomes] == [
            "not_ready",
            "not_ready",
            "length_limit",
            "not_ready",
            "not_ready",
            "error",
        ], outcomes
        assert recorded == [10.0, 20.0, 20.0, 20.0, 20.0, 40.0], recorded
        print("PASS (k) non-timeout failures keep the current timeout")

    async def test_l_success_resets_timeout_escalation():
        handler = _make_handler()
        _set_env("10")
        try:
            outcomes, recorded = await _run_scripted(
                handler,
                "src-l",
                [1, 2, 3],
                [_timeout_error(), "success", _timeout_error()],
            )
        finally:
            _set_env(None)

        assert outcomes[0]["status"] == "not_ready", outcomes[0]
        assert outcomes[1]["status"] == "done", outcomes[1]
        assert outcomes[2]["status"] == "not_ready", outcomes[2]
        assert recorded == [10.0, 20.0, 10.0], recorded
        print("PASS (l) terminal success clears the per-source timeout state")

    async def test_m_timeout_state_is_isolated_per_source():
        handler = _make_handler()
        _set_env("10")
        try:
            first_a, recorded_a1 = await _run_scripted(
                handler, "src-m-a", [1], [_timeout_error()]
            )
            first_b, recorded_b = await _run_scripted(
                handler, "src-m-b", [1], [_timeout_error()]
            )
            second_a, recorded_a2 = await _run_scripted(
                handler, "src-m-a", [2], [_timeout_error()]
            )
        finally:
            _set_env(None)

        assert first_a[0]["status"] == "not_ready", first_a
        assert first_b[0]["status"] == "not_ready", first_b
        assert second_a[0]["status"] == "not_ready", second_a
        assert recorded_a1 == [10.0], recorded_a1
        assert recorded_b == [10.0], recorded_b
        assert recorded_a2 == [20.0], recorded_a2
        print("PASS (m) timeout escalation is isolated per source")

    def test_n_phase_budget_allows_full_escalation():
        base = graphrag_handler.LLM_CALL_TIMEOUT_DEFAULT_SECONDS
        budget = phases.GraphConceptPhase.not_ready_budget_seconds
        assert budget >= 7 * base + 10, (budget, base)
        assert budget > 300, budget
        assert getattr(
            phases.GraphSpacyPhase, "not_ready_budget_seconds", None
        ) != budget
        print("PASS (n) concept phase budget fits 1x + 2x + 4x + retry sleeps")

    async def _main():
        await test_a_never_returning_llm_is_not_ready()
        await test_b_budget_exhausted_is_error_naming_timeout()
        await test_c_fast_llm_still_done_with_product()
        await test_d_deadline_bounded_by_env()
        await test_e_structured_call_disables_streaming_and_reasoning()
        await test_f_fallback_call_disables_reasoning()
        await test_g_reasoning_override_only_for_openrouter()
        await test_h_reasoning_mandatory_falls_back_to_low_effort()
        await test_i_reasoning_mandatory_fallback_failure_is_error()
        await test_j_timeout_escalates_1x_2x_4x_then_terminal()
        await test_k_non_timeout_failure_does_not_bump_timeout()
        await test_l_success_resets_timeout_escalation()
        await test_m_timeout_state_is_isolated_per_source()
        test_n_phase_budget_allows_full_escalation()

    try:
        asyncio.run(_main())
    except AssertionError as exc:
        print(f"FAIL {exc}")
        sys.exit(1)
    print("OK LLM call deadline (fourteen tests)")
