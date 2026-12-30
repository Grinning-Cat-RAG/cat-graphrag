"""Standalone verification that ``enable_knowledge_graph`` is display-only.

Runnable with:  python tests/test_kg_master_switch.py

Pure-stdlib, plain asserts, no pytest and no model loading. The plugin module
(``graphrag_handler``) is imported through an in-memory package whose
``__path__`` points at this repository root (bypassing the plugin
``__init__.py`` side effects), while external dependencies (cat, langdetect,
spacy, pydantic, neo4j, langchain_core) are stubbed in ``sys.modules`` *before*
the import. Neo4j is mocked with a permissive in-memory fake session that
accepts every query (the tests only care about the LLM-extraction gate, not
about the derived-graph Cypher).

What is verified (``enable_knowledge_graph`` does not gate concept writes):
- the ``graph_llm_extraction`` phase body (``run_llm_extraction_phase``) DOES
  call ``_extract_concept_relations`` when ``enable_knowledge_graph=False`` but
  ``enable_concept_relations=True``, with the agent as the LLM provider;
- ``concept_relations=False`` makes the phase ``skipped``, regardless of
  ``enable_knowledge_graph``;
- ``recompute_concept_relations`` runs with ``enable_knowledge_graph=False`` and
  returns early only when ``enable_concept_relations=False``;
- ``enable_student_knowledge_graph`` changes nothing in either direction;
- storing points (``add_points_to_tenant``) and building the document
  structure never call the LLM: the LLM phase is its only owner at ingestion;
- points WITHOUT ``chunk_index`` (written directly by a plugin) fall back to
  arrival order for the structure; the CATALOG card stays excluded.
"""

import asyncio
import os
import sys
import types
from unittest.mock import AsyncMock, patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The plugin folder name contains a dot/hyphen, so the scripts register the
# repo root under this synthetic package and import the plugin modules from
# it: a bare ``python tests/<file>.py`` run then resolves the same modules the
# Cat loader would, without a relative import from ``__main__``.
PKG = "catgraphrag_kgtest"


def _plugin(name):
    import importlib

    return importlib.import_module(f"{PKG}.{name}")



# ---------------------------------------------------------------------------
# Minimal stubs for the external packages imported by the plugin modules.
# Installed into sys.modules BEFORE importing the plugin modules.
# ---------------------------------------------------------------------------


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

    ``graphrag_handler`` imports ``StructuredLLM`` from the core package, but
    this harness stubs ``cat`` with ``__path__=[]``: register the module before
    the handler is imported. Tests that inject behaviour patch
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


def _install_rabbit_hole_stub():
    """Pin the core phase base classes to the harness.

    The plugin's ``phases.py`` imports ``cat.rabbit_hole.phases``. The core's
    editable install lets the import system reach the REAL package through its
    meta-path finder even with a stubbed ``cat``, which would drag in the whole
    app; these minimal fakes keep the harness self-contained.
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
    rabbit.phases = phases_mod
    sys.modules["cat.rabbit_hole.phases"] = phases_mod

    chunks_mod = types.ModuleType("cat.rabbit_hole.chunks")
    rabbit.chunks = chunks_mod
    sys.modules["cat.rabbit_hole.chunks"] = chunks_mod

    diagnosis_mod = types.ModuleType("cat.rabbit_hole.diagnosis")
    diagnosis_mod.Finding = type("Finding", (), {})
    diagnosis_mod.PhaseDiagnosis = type("PhaseDiagnosis", (), {})
    rabbit.diagnosis = diagnosis_mod
    sys.modules["cat.rabbit_hole.diagnosis"] = diagnosis_mod

    batching_mod = types.ModuleType("cat.rabbit_hole.batching")

    def _point_batch_size():
        raw = os.environ.get("CAT_INGESTION_POINT_BATCH_SIZE")
        try:
            value = int(raw) if raw is not None else 0
        except (TypeError, ValueError):
            value = 0
        return value if value > 0 else 256

    batching_mod.point_batch_size = _point_batch_size
    batching_mod.embed_batch_size = lambda: 64
    rabbit.batching = batching_mod
    sys.modules["cat.rabbit_hole.batching"] = batching_mod
    return phases_mod


def _install_cat_stub():
    cat_mod = types.ModuleType("cat")
    cat_mod.__path__ = []  # look like a package root for submodule imports

    # @hook decorator: returns the function unchanged.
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

    memory = types.ModuleType("cat.services.memory")
    memory.__path__ = []
    sys.modules["cat.services.memory"] = memory

    models_mod = types.ModuleType("cat.services.memory.models")

    class _StubModel:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    models_mod.PointStruct = _StubModel
    models_mod.DocumentRecall = _StubModel
    models_mod.Record = _StubModel
    models_mod.ScoredPoint = _StubModel
    models_mod.UpdateResult = _StubModel
    # the core's enum: one copy for every harness (graph_fakes.py), checked against the core
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from graph_fakes import StubVectorMemoryType

    models_mod.VectorMemoryType = StubVectorMemoryType
    sys.modules["cat.services.memory.models"] = models_mod
    from graph_fakes import install_ingestion_registry_stub

    install_ingestion_registry_stub()  # the core's state registry: the writes are the ingestion's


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


def _install_langdetect_stub():
    langdetect_mod = types.ModuleType("langdetect")

    class DetectorFactory:
        seed = 0

    setattr(langdetect_mod, "DetectorFactory", DetectorFactory)
    setattr(langdetect_mod, "detect_langs", lambda text: [])
    sys.modules["langdetect"] = langdetect_mod


def _install_spacy_stubs():
    def _forbidden(*args, **kwargs):
        raise AssertionError("real spaCy must not be loaded inside the standalone test")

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
        # Identity is enough for the stub: the real one wraps a validator fn.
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


def _install_stubs():
    _install_cat_stub()
    _install_neo4j_stub()
    _install_langchain_stub()
    _install_langdetect_stub()
    _install_spacy_stubs()
    _install_pydantic_stub()


# ---------------------------------------------------------------------------
# Permissive in-memory fake Neo4j: accepts every query, returns empty results.
# The tests only assert on the LLM-extraction gate, never on Cypher output.
# ---------------------------------------------------------------------------


class _FakeResult:
    def __init__(self, records):
        self._records = list(records)

    def __aiter__(self):
        return self._iter()

    async def _iter(self):
        for r in self._records:
            yield r

    async def data(self):
        return list(self._records)

    async def single(self):
        return self._records[0] if self._records else None


class _FakeSession:
    def __init__(self, records=()):
        self.queries = []
        self._records = list(records)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def run(self, query, **params):
        self.queries.append((query, params))
        return _FakeResult(self._records)


class _FakeDriver:
    def session(self, database=None):
        return _FakeSession()


class _Point:
    """Minimal stand-in for PointStruct: id + payload with metadata."""

    def __init__(self, pid, chunk_index=0, chunk_level=None, parent_id=None,
                 has_formula=False, is_catalogue_card=False):
        self.id = pid
        self.payload = {
            "metadata": {
                "chunk_index": chunk_index,
                "chunk_level": chunk_level,
                "parent_id": parent_id,
                "has_formula": has_formula,
                "is_catalogue_card": is_catalogue_card,
            }
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_handler(kg: bool, cr: bool, student: bool = False):
    """Build a GraphRAGHandler with the given concept-extraction flags."""
    graphrag_handler = _plugin("graphrag_handler")

    handler = graphrag_handler.GraphRAGHandler(
        neo4j_uri="bolt://fake",
        neo4j_user="u",
        neo4j_password="p",
        enable_knowledge_graph=kg,
        enable_concept_relations=cr,
        enable_student_knowledge_graph=student,
    )
    handler._driver = _FakeDriver()
    handler.agent_id = "agent_test"
    return handler


def _stored_points():
    return [
        _Point("doc1", chunk_index=0, chunk_level="section"),
        _Point("doc2", chunk_index=1, chunk_level="paragraph"),
    ]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def _run_llm_phase(handler, cat=None):
    """Run the LLM phase body over two stored points of ``file.pdf``."""
    async def _points(collection_name, source, chat_id=None, max_chars=None):
        return _stored_points()

    handler.select_source_text_prefix = _points
    return asyncio.run(handler.run_llm_extraction_phase("file.pdf", "declarative", None, cat))


def test_llm_phase_calls_llm_when_kg_off_cr_on():
    """Display flag off + CR on: the phase MUST call _extract_concept_relations
    with the agent as the LLM provider."""
    handler = _make_handler(kg=False, cr=True)
    agent = object()

    with patch.object(
        type(handler), "_extract_concept_relations", new=AsyncMock(return_value={"status": "done"})
    ) as extract:
        result = _run_llm_phase(handler, agent)

    assert result == {"status": "done"}, result
    extract.assert_awaited_once()
    assert extract.await_args.kwargs.get("stray_cat") is agent


def test_llm_phase_calls_llm_when_kg_and_cr_on():
    handler = _make_handler(kg=True, cr=True)

    with patch.object(
        type(handler), "_extract_concept_relations", new=AsyncMock(return_value={"status": "done"})
    ) as extract:
        _run_llm_phase(handler, object())

    extract.assert_awaited_once()


def test_llm_phase_skipped_when_cr_off():
    """CR off: the phase is skipped, no extraction, regardless of the display flag."""
    for kg in (False, True):
        handler = _make_handler(kg=kg, cr=False)

        with patch.object(
            type(handler), "_extract_concept_relations", new=AsyncMock()
        ) as extract:
            result = _run_llm_phase(handler, object())

        assert result["status"] == "skipped", result
        extract.assert_not_awaited()


def test_derived_graph_without_chunk_index_excludes_the_card():
    """No chunk_index: the arrival-order fallback builds the structure; the
    CATALOG card is not part of it, and no LLM is involved."""
    handler = _make_handler(kg=False, cr=True)
    session = _FakeSession()
    handler._get_session = lambda: session

    points = [
        _Point("doc1", chunk_index=None, chunk_level="section"),
        _Point("doc2", chunk_index=None, chunk_level="paragraph"),
        _Point("card1", chunk_index=None, is_catalogue_card=True),
    ]

    with patch.object(
        type(handler), "_extract_concept_relations", new=AsyncMock()
    ) as extract:
        asyncio.run(handler.create_derived_graph_for_source("file.pdf", points))

    extract.assert_not_awaited()
    part_of_params = [params for q, params in session.queries if "PART_OF" in q]
    assert part_of_params, "expected a PART_OF query"
    assert part_of_params[0]["point_ids"] == ["doc1", "doc2"], part_of_params[0]


def test_recompute_runs_when_kg_off():
    """Display flag off + CR on: recompute_concept_relations must NOT return
    early; it extracts from the tenant's stored documents."""
    handler = _make_handler(kg=False, cr=True)
    doc = {
        "id": "doc1",
        "content": "Some course content about algorithms.",
        "metadata": '{"source": "file.pdf"}',
    }
    handler._get_session = lambda: _FakeSession([doc])

    async def sources(collection_name, limit=None, offset=None):
        return ([("file.pdf", None)] if collection_name == "declarative" and offset is None else []), None

    async def prefix(collection_name, source, chat_id=None, max_chars=None):
        return [types.SimpleNamespace(
            id="doc1",
            payload={"id": "doc1", "page_content": doc["content"], "metadata": {"source": "file.pdf"}},
            vector=[],
        )]

    async def points(collection_name, limit=None, offset=None, metadata=None, with_vectors=True):
        return [types.SimpleNamespace(
            id="doc1",
            payload={"id": "doc1", "page_content": doc["content"], "metadata": {"source": "file.pdf"}},
            vector=None,
        )], None

    handler.get_all_tenant_sources = sources
    handler.select_source_text_prefix = prefix
    handler.get_all_tenant_points = points

    with patch.object(
        type(handler), "_extract_concept_relations", new=AsyncMock()
    ) as extract:
        result = asyncio.run(handler.recompute_concept_relations(stray_cat=object()))

    assert result is None
    extract.assert_awaited_once()


def test_recompute_returns_early_when_cr_off():
    """CR off: recompute_concept_relations must return before any LLM call."""
    for kg in (False, True):
        handler = _make_handler(kg=kg, cr=False)
        handler._get_session = lambda: _FakeSession([
            {"id": "doc1", "content": "x", "metadata": '{"source": "file.pdf"}'}
        ])

        with patch.object(
            type(handler), "_extract_concept_relations", new=AsyncMock()
        ) as extract:
            result = asyncio.run(handler.recompute_concept_relations(stray_cat=object()))

        assert result is None
        extract.assert_not_awaited()


class _FakeLLM:
    """Minimal stand-in for the agent LLM returned by _resolve_agent_llm."""

    def __init__(self, name="fake-llm"):
        self.name = name


def test_add_points_to_tenant_never_runs_llm_step():
    """``add_points_to_tenant`` is a storage call (the embedding phase, a plugin
    writing points): the LLM step has exactly one owner at ingestion (the
    ``graph_llm_extraction`` phase), so storing a batch must not call the LLM."""
    handler = _make_handler(kg=False, cr=True)
    points = []
    for i in range(2):
        p = _Point(f"doc{i}", chunk_index=i)
        p.payload["metadata"]["source"] = "file.pdf"
        p.payload["page_content"] = f"text {i}"
        p.vector = [0.1, 0.2, 0.3]
        points.append(p)

    with patch.object(
        type(handler), "_extract_concept_relations", new=AsyncMock()
    ) as extract, patch.object(
        type(handler), "_resolve_agent_llm", new=AsyncMock(return_value=_FakeLLM())
    ) as resolve, patch.object(
        type(handler), "add_point_to_tenant", new=AsyncMock()
    ), patch.object(
        _plugin("graphrag_handler"), "UpdateResult", lambda **kwargs: kwargs
    ):
        asyncio.run(handler.add_points_to_tenant("declarative", points))

    resolve.assert_not_awaited()
    extract.assert_not_awaited()


def test_student_flag_changes_nothing():
    """enable_student_knowledge_graph is display-only: it must not affect the
    concept-write gate in either direction."""
    for student in (False, True):
        handler = _make_handler(kg=False, cr=True, student=student)
        with patch.object(
            type(handler), "_extract_concept_relations", new=AsyncMock(return_value={"status": "done"})
        ) as extract:
            _run_llm_phase(handler, object())
        extract.assert_awaited_once()

        handler = _make_handler(kg=True, cr=False, student=student)
        with patch.object(
            type(handler), "_extract_concept_relations", new=AsyncMock()
        ) as extract:
            _run_llm_phase(handler, object())
        extract.assert_not_awaited()


def main():
    _install_stubs()

    # In-memory package pointing at the repo root: imports the plugin modules
    # directly (relative imports resolved via __path__) without executing the
    # plugin __init__.py side effects.
    _pkg = types.ModuleType("catgraphrag_kgtest")
    _pkg.__path__ = [REPO_ROOT]
    sys.modules["catgraphrag_kgtest"] = _pkg

    global graphrag_handler
    graphrag_handler = _plugin("graphrag_handler")  # noqa: E402

    tests = [
        test_llm_phase_calls_llm_when_kg_off_cr_on,
        test_llm_phase_calls_llm_when_kg_and_cr_on,
        test_llm_phase_skipped_when_cr_off,
        test_derived_graph_without_chunk_index_excludes_the_card,
        test_recompute_runs_when_kg_off,
        test_recompute_returns_early_when_cr_off,
        test_add_points_to_tenant_never_runs_llm_step,
        test_student_flag_changes_nothing,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\nAll {len(tests)} tests passed.")


if __name__ == "__main__":
    main()