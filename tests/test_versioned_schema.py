"""Standalone verification for the versioned schema machinery (todo 11, P4).

Runnable with:  python tests/test_versioned_schema.py

Pure-stdlib, plain asserts, no pytest and no model loading. The plugin modules
(``graphrag_handler``, ``epoch``, ``versioning``) are imported through an
in-memory package whose ``__path__`` points at this repository root (bypassing
the plugin ``__init__.py`` side effects), while external dependencies (cat,
langdetect, spacy, pydantic, neo4j, langchain_core) are stubbed in
``sys.modules`` *before* the import. Neo4j is mocked with an in-memory fake
graph that understands the Epoch queries and the versioned Cypher patterns
used by the decorated recall/similarity paths.

What is verified:
- ``_read_generation`` creates an ``(:Epoch {generation: 'v1'})`` node when
  absent and always returns a non-empty string;
- ``_set_generation`` atomically writes the new token;
- ``_versioned_names`` resolves per-agent ``embedding_{token}_{gen}`` /
  ``{document_vector_index}_{token}_{gen}`` / ``SIMILAR_TO_{token}_{gen}``
  names (token = sha256(tenant_id)[:16]) and validates the generation token;
- ``@ensure_version`` probes the generation, rebuilds on drift and runs the
  query exactly ONCE (no retry);
- ``@retry_on_generation_change`` re-runs the whole function once when the
  generation changed mid-run (first run on the old gen, second on the new one);
- the query cache reuses the compiled cypher for the same generation and
  recompiles on drift (versioned names INLINED, never passed as params);
- the decorated paths use plain ``session.run`` — never ``execute_write``
  (no transactions).
"""

import asyncio
import hashlib
import json
import os
import re
import sys
import types

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The plugin folder name contains a dot/hyphen, so the scripts register the
# repo root under this synthetic package and import the plugin modules from
# it: a bare ``python tests/<file>.py`` run then resolves the same modules the
# Cat loader would, without a relative import from ``__main__``.
PKG = "catgraphrag_verstest"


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

    memory = types.ModuleType("cat.services.memory")
    memory.__path__ = []
    sys.modules["cat.services.memory"] = memory

    models_mod = types.ModuleType("cat.services.memory.models")

    class _StubModel:
        def __init__(self, **kwargs):
            for _name, _value in kwargs.items():
                setattr(self, _name, _value)

        def model_dump(self):
            return dict(vars(self))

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

    rabbit = types.ModuleType("cat.rabbit_hole")
    rabbit.__path__ = []
    sys.modules["cat.rabbit_hole"] = rabbit
    batching = types.ModuleType("cat.rabbit_hole.batching")
    batching.point_batch_size = lambda: 256
    batching.embed_batch_size = lambda: 64
    rabbit.batching = batching
    sys.modules["cat.rabbit_hole.batching"] = batching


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

    class _StubLcDocument:
        def __init__(self, **kwargs):
            for _name, _value in kwargs.items():
                setattr(self, _name, _value)

    docs.Document = _StubLcDocument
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
# In-memory fake Neo4j graph + session that understands the Epoch queries and
# the versioned recall/similarity patterns used by the configured paths.
# ---------------------------------------------------------------------------


class _FakeGraph:
    """Epoch tokens + a query/execute_write recorder for the decorated paths."""

    def __init__(self):
        self.epochs = {}              # tenant_id -> generation token
        self.similar_to = set()       # (tenant_id, doc_a, doc_b)
        self.queries = []             # (query, params) across all sessions
        self.execute_write_calls = 0  # must stay 0 in the decorated paths
        # Stateful additions for the write-path / bootstrap tests:
        self.docs = {}                # doc_id -> {tenant_id, content, collection, embedding_<token>_v1, ...}
        self.entities = {}            # entity_id -> {tenant_id, prop...}
        self.indexes = set()          # vector index names that exist
        self.index_dims = {}          # vector index name -> dimensions
        self.collections = set()      # (tenant_id, collection_name)
        self.fail_apoc = False        # raise on the APOC source-listing query


def _doc_rows(extra=None):
    rows = [
        {"id": "doc1", "content": "alpha", "metadata": "{}", "embedding": [0.1, 0.2], "score": 0.9},
        {"id": "doc2", "content": "beta", "metadata": "{}", "embedding": [0.3, 0.4], "score": 0.8},
    ]
    if extra:
        for r in rows:
            r.update(extra)
    return rows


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

    async def consume(self):
        return None


class _FakeSession:
    def __init__(self, graph):
        self.graph = graph

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def _dispatch(self, query, params):
        self.graph.queries.append((query, params))
        tenant = params.get("tenant_id")
        q = query

        # ── Epoch queries ──────────────────────────────────────────────────
        if "RETURN e.generation AS gen" in q:
            gen = self.graph.epochs.get(tenant)
            if gen is None:
                return _FakeResult([])
            return _FakeResult([{"gen": gen}])

        if "ON CREATE SET e.generation = 'v1'" in q:
            self.graph.epochs.setdefault(tenant, "v1")
            return _FakeResult([])

        if "SET e.generation = $gen" in q:
            self.graph.epochs[tenant] = params["gen"]
            return _FakeResult([])

        # ── initialize() queries ──────────────────────────────────────────
        if "CREATE CONSTRAINT" in q or "CREATE INDEX" in q:
            return _FakeResult([])

        if "SHOW INDEXES" in q:  # dimension probe
            return _FakeResult([
                {
                    "name": name,
                    "type": "VECTOR",
                    "options": {
                        "indexConfig": {"vector.dimensions": dims}
                    },
                }
                for name, dims in self.graph.index_dims.items()
            ])

        if "RETURN c.embedder_name AS embedder_name" in q:  # collection embedder config
            return _FakeResult([])

        if "MERGE (c:Collection {name: $name, tenant_id: $tenant_id})" in q:
            self.graph.collections.add((tenant, params["name"]))
            return _FakeResult([])

        if "DROP INDEX" in q:
            name = re.search(r"DROP INDEX (\S+) IF EXISTS", q).group(1)
            self.graph.indexes.discard(name)
            self.graph.index_dims.pop(name, None)
            return _FakeResult([])

        if "CREATE VECTOR INDEX" in q:  # initialize + shadow-build index creation
            name = re.search(r"CREATE VECTOR INDEX (\S+) IF NOT EXISTS", q).group(1)
            dims_match = re.search(r"`vector\.dimensions`:\s*(\d+)", q)
            if dims_match:
                self.graph.index_dims[name] = int(dims_match.group(1))
            self.graph.indexes.add(name)
            return _FakeResult([])

        # ── Conditional embedding write (add_point_to_tenant) ─────────────
        if "UNWIND $rows AS row" in q and "SET d." in q and "row.embedding" in q:
            prop = re.search(r"SET d\.(\w+) = row\.embedding", q).group(1)
            for row in params["rows"]:
                doc = self.graph.docs.get(row["id"])
                if doc is not None and (tenant is None or doc["tenant_id"] == tenant):
                    doc[prop] = row["embedding"]
            return _FakeResult([])

        if "SET d.embedding_" in q and "$embedding" in q:
            prop = re.search(r"SET d\.(\w+) = \$embedding", q).group(1)
            doc = self.graph.docs.get(params["id"])
            if doc is not None and (tenant is None or doc["tenant_id"] == tenant):
                doc[prop] = params["embedding"]
            return _FakeResult([])

        # ── Backfill: copy legacy unversioned embedding -> embedding_{gen} ─
        if "SET d.embedding_" in q and "= d.embedding" in q:
            prop = re.search(r"SET d\.(\w+) = d\.embedding", q).group(1)
            for doc in self.graph.docs.values():
                if doc["tenant_id"] == tenant and "embedding" in doc and prop not in doc:
                    doc[prop] = doc["embedding"]
            return _FakeResult([])

        # ── Backfill: copy legacy unversioned entity embedding -> entity_embedding_{gen} ─
        if "SET e.entity_embedding_" in q and "e.embedding" in q:
            return _FakeResult([])

        # ── CREATE Document (add_point_to_tenant) ─────────────────────────
        if "UNWIND $rows AS row" in q and "CREATE (d:Document" in q:
            created = []
            for row in params["rows"]:
                self.graph.docs[row["id"]] = {
                    "id": row["id"],
                    "tenant_id": tenant,
                    "content": row["content"],
                    "collection": params["collection_name"],
                }
                created.append({"id": row["id"]})
            return _FakeResult(created)

        if "CREATE (d:Document {" in q:
            self.graph.docs[params["id"]] = {
                "id": params["id"],
                "tenant_id": tenant,
                "content": params["content"],
                "collection": params["collection_name"],
            }
            return _FakeResult([{"id": params["id"]}])

        # ── Versioned data queries ─────────────────────────────────────────
        if "db.index.vector.queryNodes" in q:
            # find_similar / recall_by_vector / recall_entity_by_vector / search_in_tenant
            return _FakeResult(self._read_rows(tenant, q))

        if "matched_count" in q:  # recall_entity_direct
            return _FakeResult(self._read_rows(tenant, q))

        if "min_hops" in q:  # recall_entity_related
            return _FakeResult(self._read_rows(tenant, q))

        if "MERGE (a)-[r1:SIMILAR_TO" in q:  # create_similar_rel
            rel = re.search(r"\[r1:(\w+)\]", q).group(1)
            point_doc = self.graph.docs.get(params["point_id"])
            edge_tenant = point_doc.get("tenant_id") if point_doc else tenant
            for sim in params.get("similar", []):
                self.graph.similar_to.add(
                    (edge_tenant, rel, params["point_id"], sim["id"])
                )
            return _FakeResult([])

        if "DELETE r" in q and "SIMILAR_TO" in q:
            rel = re.search(r"\[r:(\w+)\]", q).group(1)
            self.graph.similar_to = {
                e for e in self.graph.similar_to
                if not (e[0] == tenant and e[1] == rel)
            }
            return _FakeResult([])

        if "REMOVE d." in q:
            prop = re.search(r"REMOVE d\.(\w+)", q).group(1)
            for doc in self.graph.docs.values():
                if doc["tenant_id"] == tenant:
                    doc.pop(prop, None)
            return _FakeResult([])

        if "REMOVE e." in q:
            prop = re.search(r"REMOVE e\.(\w+)", q).group(1)
            for entity in self.graph.entities.values():
                if entity["tenant_id"] == tenant:
                    entity.pop(prop, None)
            return _FakeResult([])

        if "apoc.convert.fromJsonMap" in q:  # get_all_tenant_sources
            if self.graph.fail_apoc:
                raise RuntimeError("apoc unavailable")
            return _FakeResult(self._page(self._source_rows(tenant), params))

        if "SKIP $skip" in q:  # get_all_tenant_points
            rows = self._read_rows(tenant, q)
            if "AS embedding" not in q:
                # novec projection: the embedding column is absent
                rows = [{k: v for k, v in r.items() if k != "embedding"} for r in rows]
            return _FakeResult(self._page(rows, params))

        if "WHERE d.id IN $ids" in q:  # retrieve_tenant_points
            return _FakeResult(self._read_rows(tenant, q))

        if "BELONGS_TO" in q and "RETURN d.id AS id" in q:  # recall_tenant_memory
            return _FakeResult(self._read_rows(tenant, q))

        raise AssertionError(f"Unhandled query in fake session:\n{q}")

    def _read_rows(self, tenant, query=""):
        """Return stored tenant docs as recall rows, or the static fallback.

        The embedding value is read from the property the query projects, so
        legacy global/unversioned properties are ignored exactly like the real
        per-agent schema does.
        """
        tenant_docs = [d for d in self.graph.docs.values() if d["tenant_id"] == tenant]
        if not tenant_docs:
            return _doc_rows()
        emb_match = re.search(r"(?:doc|d)\.(\w+) AS embedding", query)
        emb_prop = emb_match.group(1) if emb_match else None
        rows = []
        for doc in tenant_docs:
            rows.append({
                "id": doc["id"],
                "content": doc["content"],
                "metadata": doc.get("metadata", "{}"),
                "embedding": doc.get(emb_prop) if emb_prop else None,
                "score": 0.9,
            })
        return rows

    def _page(self, rows, params):
        """Apply the query's SKIP/LIMIT to the fake rows."""
        skip = int(params.get("skip") or 0)
        limit = params.get("limit")
        if limit is None:
            return rows[skip:]
        return rows[skip:skip + int(limit)]

    def _source_rows(self, tenant):
        """Rows of the lightweight APOC source-listing query."""
        tenant_docs = [d for d in self.graph.docs.values() if d["tenant_id"] == tenant]
        if not tenant_docs:
            return [
                {"id": "doc1", "source": "alpha.pdf", "chat_id": None},
                {"id": "doc2", "source": "beta.pdf", "chat_id": "chat1"},
            ]
        rows = []
        for doc in tenant_docs:
            raw = doc.get("metadata", "{}")
            try:
                meta = json.loads(raw) if isinstance(raw, str) else raw
            except (TypeError, ValueError):
                meta = {}
            if not isinstance(meta, dict):
                meta = {}
            rows.append({
                "id": doc["id"],
                "source": meta.get("source"),
                "chat_id": meta.get("chat_id"),
            })
        return rows

    async def run(self, query, **params):
        return await self._dispatch(query, params)

    async def execute_write(self, fn):
        self.graph.execute_write_calls += 1


class _FakeDriver:
    def __init__(self, graph):
        self.graph = graph

    def session(self, database=None):
        return _FakeSession(self.graph)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_handler(graph):
    """Build a GraphRAGHandler wired to the fake graph."""
    graphrag_handler = _plugin("graphrag_handler")

    handler = graphrag_handler.GraphRAGHandler(
        neo4j_uri="bolt://fake",
        neo4j_user="u",
        neo4j_password="p",
    )
    handler._driver = _FakeDriver(graph)
    handler.agent_id = "agent_test"
    return handler


def _token(tenant_id):
    return hashlib.sha256(tenant_id.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_read_generation_creates_v1_when_absent():
    graph = _FakeGraph()
    handler = _make_handler(graph)

    gen = asyncio.run(handler._read_generation())

    assert gen == "v1", "absent Epoch node must yield generation 'v1'"
    assert graph.epochs.get("agent_test") == "v1", (
        "the Epoch node must be created with generation='v1'"
    )


def test_read_generation_returns_existing_token():
    graph = _FakeGraph()
    graph.epochs["agent_test"] = "v7"
    handler = _make_handler(graph)

    gen = asyncio.run(handler._read_generation())

    assert gen == "v7", "existing token must be returned verbatim"


def test_set_generation_writes_atomically():
    graph = _FakeGraph()
    graph.epochs["agent_test"] = "v1"
    handler = _make_handler(graph)

    asyncio.run(handler._set_generation("agent_test", "v2"))

    assert graph.epochs["agent_test"] == "v2"


def test_versioned_names_suffixes():
    handler = _make_handler(_FakeGraph())
    token = _token("agent_test")

    names = handler._versioned_names("v2")

    assert names == {
        "embedding_prop": f"embedding_{token}_v2",
        "index": f"document_embeddings_{token}_v2",
        "relation": f"SIMILAR_TO_{token}_v2",
        "entity_embedding_prop": f"entity_embedding_{token}_v2",
        "entity_index": f"entity_embeddings_{token}_v2",
    }, "all five schema names must be per-agent and version-suffixed"

    other = handler._versioned_names("v2", "other_agent")
    assert other["embedding_prop"] == f"embedding_{_token('other_agent')}_v2"
    assert other["index"] != names["index"]
    assert other["entity_index"] != names["entity_index"]

    for bad in ("", "v1; MATCH (n)", "v-1", "v 1"):
        try:
            handler._versioned_names(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid generation token accepted: {bad!r}")


def test_ensure_version_probes_rebuilds_and_runs_once():
    versioning = _plugin("versioning")

    graph = _FakeGraph()
    graph.epochs["agent_test"] = "v1"
    handler = _make_handler(graph)
    handler._generation = None  # drift: cached generation unknown

    calls = []

    @versioning.ensure_version
    async def _query(self, *args, **kwargs):
        calls.append((self._generation, self._names.get("index")))
        return "ok"

    result = asyncio.run(_query(handler))

    assert result == "ok"
    assert len(calls) == 1, "query must run exactly once (no retry)"
    assert handler._generation == "v1", "cached generation rebuilt to v1"
    assert handler._names["index"] == handler._versioned_names("v1")["index"], (
        "per-agent versioned index name rebuilt on drift"
    )
    assert f"_{_token('agent_test')}_v1" in handler._names["index"]


def test_retry_on_generation_change_reruns_whole_fn_once():
    versioning = _plugin("versioning")

    graph = _FakeGraph()
    graph.epochs["agent_test"] = "v1"
    handler = _make_handler(graph)
    handler._generation = None

    calls = []

    async def _multi(self, *args, **kwargs):
        calls.append(self._generation)
        if len(calls) == 1:
            graph.epochs["agent_test"] = "v2"  # flip mid-run
        return f"run-{len(calls)}"

    wrapped = versioning.retry_on_generation_change(_multi)
    result = asyncio.run(wrapped(handler))

    assert result == "run-2", "second attempt result must win"
    assert len(calls) == 2, "whole fn must be re-run exactly once (max 2 attempts)"
    assert calls == ["v1", "v2"], "first run on v1, second run on new gen v2"
    assert handler._generation == "v2", "handler re-initialised for the new gen"


def test_query_cache_reuses_per_gen_and_recompiles_on_drift():
    graph = _FakeGraph()
    handler = _make_handler(graph)
    handler._rebuild_for_generation("v1")
    token = _token("agent_test")
    names_v1 = handler._versioned_names("v1")
    names_v2 = handler._versioned_names("v2")

    q1 = handler._compile_query("recall_by_vector", "v1")
    q2 = handler._compile_query("recall_by_vector", "v1")
    assert q1 is q2, "same generation -> cached cypher reused (no recompile)"
    assert names_v1["index"] in q1, "per-agent versioned index inlined"
    assert f"doc.{names_v1['embedding_prop']} AS embedding" in q1, (
        "per-agent versioned embedding property inlined"
    )

    handler._rebuild_for_generation("v2")
    q3 = handler._compile_query("recall_by_vector", "v2")
    assert q3 is not q1, "drift -> recompiled for the new generation"
    assert names_v2["index"] in q3, "new index name inlined"
    assert f"doc.{names_v2['embedding_prop']} AS embedding" in q3, (
        "new embedding property inlined"
    )
    assert handler._query_cache["recall_by_vector"][f"{token}:v1"] is q1, (
        "the token+gen cache entry is kept alongside the v2 entry"
    )
    q_other = handler._compile_query("recall_by_vector", "v1", "other_agent")
    assert q_other is not q1, "tenant token is part of the query cache identity"
    assert handler._versioned_names("v1", "other_agent")["index"] in q_other


def test_decorated_paths_use_plain_session_run_no_execute_write():
    graph = _FakeGraph()
    graph.epochs["agent_test"] = "v1"
    handler = _make_handler(graph)
    names = handler._versioned_names("v1")

    # Single-query decorated path.
    asyncio.run(handler._recall_by_vector("declarative", [0.1, 0.2], 10))
    # Multi-query decorated path (read phase + write phase).
    asyncio.run(handler._create_similarity_relationships("doc1", [0.1, 0.2], "declarative"))

    assert graph.execute_write_calls == 0, (
        "decorated paths must use plain session.run, never execute_write"
    )
    assert any(names["index"] in q for q, _ in graph.queries), (
        "per-agent versioned index name must be inlined in the compiled Cypher"
    )
    assert any(names["relation"] in q for q, _ in graph.queries), (
        "per-agent versioned SIMILAR_TO relation must be inlined"
    )
    assert len(graph.similar_to) == 2, (
        "write phase recorded SIMILAR_TO edges via plain session.run"
    )
    assert any(names["embedding_prop"] in q for q, _ in graph.queries), (
        "per-agent embedding property read must be inlined"
    )


def test_recall_tenant_memory_from_embedding_retries_whole_orchestration():
    versioning = _plugin("versioning")

    graph = _FakeGraph()
    graph.epochs["agent_test"] = "v1"
    handler = _make_handler(graph)
    handler._enable_entity_expansion = False  # only Phase B active

    calls = []
    original = handler.recall_tenant_memory_from_embedding.__wrapped__

    async def _patched(self, *args, **kwargs):
        calls.append(self._generation)
        if len(calls) == 1:
            graph.epochs["agent_test"] = "v2"
        return await original(self, *args, **kwargs)

    # Plain instance-attribute assignment does NOT bind self; wrap with
    # MethodType so the decorator receives the handler as its first arg.
    handler.recall_tenant_memory_from_embedding = types.MethodType(
        versioning.retry_on_generation_change(_patched), handler
    )
    result = asyncio.run(handler.recall_tenant_memory_from_embedding("declarative", [0.1, 0.2]))

    assert len(calls) == 2, "whole orchestration must be re-run once on flip"
    assert calls == ["v1", "v2"]
    assert isinstance(result, list)


def test_add_point_writes_versioned_embedding_and_reads_find_it():
    graph = _FakeGraph()
    handler = _make_handler(graph)
    handler._enable_entity_extraction = False  # no background spaCy task

    # Fresh install: no Epoch, no docs, no indexes.
    result = asyncio.run(handler.add_point_to_tenant(
        "declarative", "alpha", [0.1, 0.2], {}, "doc1"
    ))

    assert result is not None
    names = handler._versioned_names("v1")
    # (a) the write targeted the per-agent embedding property (current generation).
    assert graph.docs["doc1"].get(names["embedding_prop"]) == [0.1, 0.2], (
        "add_point_to_tenant must write the per-agent versioned embedding property"
    )
    assert "embedding" not in graph.docs["doc1"], (
        "the unversioned embedding property must not be written"
    )
    assert "embedding_v1" not in graph.docs["doc1"], (
        "the legacy global embedding property must not be written"
    )
    assert any(
        "UNWIND $rows AS row" in q
        and "MATCH (d:Document {id: row.id, tenant_id: $tenant_id})" in q
        for q, _ in graph.queries
    ), "the conditional embedding write must be tenant-filtered"
    # The Epoch was created with v1.
    assert graph.epochs["agent_test"] == "v1"

    # A versioned read finds the freshly-written document.
    docs = asyncio.run(handler.recall_tenant_memory("declarative"))
    assert any(d.id == "doc1" for d in docs), (
        "a versioned read must find the freshly-written document"
    )


def test_initialize_ignores_legacy_global_names_without_migration():
    graph = _FakeGraph()
    # Legacy global/unversioned data and indexes from a pre-per-agent install.
    graph.indexes.update({"document_embeddings_v1", "entity_embeddings_v1"})
    graph.index_dims.update({
        "document_embeddings_v1": 2,
        "entity_embeddings_v1": 2,
    })
    graph.docs["doc1"] = {
        "id": "doc1",
        "tenant_id": "agent_test",
        "content": "alpha",
        "collection": "declarative",
        "embedding": [0.1, 0.2],
        "embedding_v1": [0.1, 0.2],
    }
    handler = _make_handler(graph)
    handler._collection_names = ["declarative"]

    async def _noop_connect(self):
        pass

    handler._connect = types.MethodType(_noop_connect, handler)

    asyncio.run(handler.initialize("fake-embedder", 4))
    names = handler._versioned_names("v1", "agent_test")

    # The per-agent indexes the reads will use exist at the embedder dimensions.
    assert graph.index_dims.get(names["index"]) == 4, (
        "initialize must create the per-agent document index"
    )
    assert graph.index_dims.get(names["entity_index"]) == 4, (
        "initialize must create the per-agent entity index"
    )
    # No migration: legacy data/properties and global indexes are untouched.
    assert graph.docs["doc1"].get("embedding") == [0.1, 0.2]
    assert graph.docs["doc1"].get("embedding_v1") == [0.1, 0.2]
    assert names["embedding_prop"] not in graph.docs["doc1"], (
        "initialize must not backfill legacy embeddings into per-agent properties"
    )
    assert graph.index_dims.get("document_embeddings_v1") == 2
    assert graph.index_dims.get("entity_embeddings_v1") == 2
    assert not any(
        "DROP INDEX document_embeddings_v1" in q
        or "DROP INDEX entity_embeddings_v1" in q
        for q, _ in graph.queries
    ), "per-agent boot must not drop legacy global indexes"
    assert not any("= d.embedding" in q for q, _ in graph.queries), (
        "per-agent boot must not run the legacy unversioned backfill"
    )
    # Per-agent reads target the per-agent property, never the legacy names.
    compiled = handler._build_query("retrieve_tenant_points", "v1", "agent_test")
    assert f"d.{names['embedding_prop']} AS embedding" in compiled
    assert "d.embedding_v1 AS embedding" not in compiled
    # The Epoch was created with v1.
    assert graph.epochs["agent_test"] == "v1"


def test_lazy_alignment_recreates_missing_per_agent_indexes():
    graph = _FakeGraph()
    graph.epochs["agent_test"] = "v1"
    handler = _make_handler(graph)
    handler._embedder = types.SimpleNamespace(name="fake-embedder", size=4)
    handler._collection_names = ["declarative"]
    names = handler._versioned_names("v1", "agent_test")

    assert names["index"] not in graph.indexes
    assert names["entity_index"] not in graph.indexes

    asyncio.run(handler._align_embedder_lazy())

    assert names["index"] in graph.indexes, (
        "lazy alignment must CREATE a missing per-agent document index"
    )
    assert graph.index_dims.get(names["index"]) == 4, (
        "the recreated index must have the embedder's dimensions"
    )
    assert names["entity_index"] in graph.indexes, (
        "lazy alignment must CREATE a missing per-agent entity index"
    )
    assert graph.index_dims.get(names["entity_index"]) == 4


def test_initialize_and_align_of_one_agent_do_not_touch_another():
    graph = _FakeGraph()
    handler_a = _make_handler(graph)
    handler_a.agent_id = "agent_a"
    handler_b = _make_handler(graph)
    handler_b.agent_id = "agent_b"
    for handler in (handler_a, handler_b):
        handler._collection_names = ["declarative"]

        async def _noop_connect(self):
            pass

        handler._connect = types.MethodType(_noop_connect, handler)

    names_a1 = handler_a._versioned_names("v1", "agent_a")
    names_b1 = handler_b._versioned_names("v1", "agent_b")
    graph.epochs["agent_a"] = "v1"
    graph.epochs["agent_b"] = "v1"
    graph.indexes.update({names_b1["index"], names_b1["entity_index"]})
    graph.index_dims.update({
        names_b1["index"]: 8,
        names_b1["entity_index"]: 8,
    })
    graph.docs["b-doc"] = {
        "id": "b-doc",
        "tenant_id": "agent_b",
        "content": "beta",
        "collection": "declarative",
        names_b1["embedding_prop"]: [0.0] * 8,
    }

    asyncio.run(handler_a.initialize("embedder-a", 4))
    assert graph.index_dims.get(names_a1["index"]) == 4
    assert graph.index_dims.get(names_a1["entity_index"]) == 4
    assert graph.index_dims.get(names_b1["index"]) == 8, (
        "agent A's boot must not resize or drop agent B's document index"
    )
    assert graph.index_dims.get(names_b1["entity_index"]) == 8, (
        "agent A's boot must not resize or drop agent B's entity index"
    )
    assert graph.docs["b-doc"][names_b1["embedding_prop"]] == [0.0] * 8
    assert not any(
        names_b1["index"] in q
        or names_b1["entity_index"] in q
        or names_b1["embedding_prop"] in q
        for q, _ in graph.queries
    ), "agent A's initialize must never reference agent B's per-agent names"

    asyncio.run(handler_b.initialize("embedder-b", 8))
    assert graph.index_dims.get(names_a1["index"]) == 4, (
        "agent B's boot must not resize or drop agent A's document index"
    )
    assert graph.index_dims.get(names_a1["entity_index"]) == 4

    # Lazy alignment of A (and dimension repair) stays inside A's names.
    graph.queries.clear()
    graph.index_dims[names_a1["index"]] = 2
    handler_a._embedder = types.SimpleNamespace(name="embedder-a", size=4)
    handler_a._alignment_done = False
    asyncio.run(handler_a._align_embedder_lazy())
    assert graph.index_dims.get(names_a1["index"]) == 4
    assert graph.index_dims.get(names_b1["index"]) == 8
    assert graph.index_dims.get(names_b1["entity_index"]) == 8
    assert not any(
        names_b1["index"] in q
        or names_b1["entity_index"] in q
        or names_b1["embedding_prop"] in q
        for q, _ in graph.queries
    ), "agent A's align must never reference agent B's per-agent names"


def test_gc_generation_drops_only_own_agent_indexes_edges_props():
    graph = _FakeGraph()
    handler = _make_handler(graph)
    handler.agent_id = "agent_a"
    names_a = handler._versioned_names("v1", "agent_a")
    names_b = handler._versioned_names("v1", "agent_b")
    graph.indexes.update({
        names_a["index"], names_a["entity_index"],
        names_b["index"], names_b["entity_index"],
    })
    graph.index_dims.update({
        names_a["index"]: 4,
        names_a["entity_index"]: 4,
        names_b["index"]: 4,
        names_b["entity_index"]: 4,
    })
    graph.docs["a-doc"] = {
        "id": "a-doc", "tenant_id": "agent_a", "content": "a",
        "collection": "declarative", names_a["embedding_prop"]: [0.1],
    }
    graph.docs["b-doc"] = {
        "id": "b-doc", "tenant_id": "agent_b", "content": "b",
        "collection": "declarative", names_b["embedding_prop"]: [0.2],
    }
    graph.entities["a-ent"] = {
        "tenant_id": "agent_a", names_a["entity_embedding_prop"]: [0.3],
    }
    graph.entities["b-ent"] = {
        "tenant_id": "agent_b", names_b["entity_embedding_prop"]: [0.4],
    }
    graph.similar_to.add(("agent_a", names_a["relation"], "a-doc", "a-other"))
    graph.similar_to.add(("agent_b", names_b["relation"], "b-doc", "b-other"))

    asyncio.run(handler._gc_generation("agent_a", "v1"))

    assert names_a["index"] not in graph.indexes
    assert names_a["entity_index"] not in graph.indexes
    assert names_a["embedding_prop"] not in graph.docs["a-doc"]
    assert names_a["entity_embedding_prop"] not in graph.entities["a-ent"]
    assert not any(e[0] == "agent_a" for e in graph.similar_to)
    # Agent B survives intact.
    assert names_b["index"] in graph.indexes
    assert names_b["entity_index"] in graph.indexes
    assert graph.docs["b-doc"][names_b["embedding_prop"]] == [0.2]
    assert graph.entities["b-ent"][names_b["entity_embedding_prop"]] == [0.4]
    assert any(e[0] == "agent_b" and e[1] == names_b["relation"] for e in graph.similar_to)
    assert not any(
        names_b["index"] in q
        or names_b["entity_index"] in q
        or names_b["embedding_prop"] in q
        or names_b["entity_embedding_prop"] in q
        for q, _ in graph.queries
    ), "GC of agent A must never reference agent B's per-agent names"


def test_build_query_get_all_tenant_points_novec_omits_embedding():
    graph = _FakeGraph()
    handler = _make_handler(graph)
    names = handler._versioned_names("v1")
    emb = names["embedding_prop"]
    where = "d.tenant_id = $tenant_id AND c.name = $collection_name"

    novec = handler._build_query(f"get_all_tenant_points:novec:{where}", "v1")
    assert emb not in novec, "novec query must omit the embedding projection"
    assert "AS embedding" not in novec, "novec query must not alias an embedding column"
    assert "d.id AS id" in novec and "d.content AS content" in novec
    assert "d.metadata AS metadata" in novec
    assert "SKIP $skip" in novec and "LIMIT $limit" in novec

    vec = handler._build_query(f"get_all_tenant_points:vec:{where}", "v1")
    assert f"d.{emb} AS embedding" in vec, "vec query must include the embedding"

    legacy = handler._build_query(f"get_all_tenant_points:{where}", "v1")
    assert f"d.{emb} AS embedding" in legacy, (
        "legacy key must keep including the embedding for backward compatibility"
    )


def test_build_query_get_all_tenant_sources_uses_apoc_projection():
    graph = _FakeGraph()
    handler = _make_handler(graph)
    where = "d.tenant_id = $tenant_id AND c.name = $collection_name"

    q = handler._build_query(f"get_all_tenant_sources:{where}", "v1")
    assert "apoc.convert.fromJsonMap(d.metadata).source AS source" in q
    assert "apoc.convert.fromJsonMap(d.metadata).chat_id AS chat_id" in q
    assert "embedding" not in q, "source listing must not project embeddings"
    assert "ORDER BY d.id" in q and "SKIP $skip" in q and "LIMIT $limit" in q


def test_get_all_tenant_points_without_vectors_returns_none_and_no_embedding_column():
    graph = _FakeGraph()
    graph.epochs["agent_test"] = "v1"
    handler = _make_handler(graph)
    names = handler._versioned_names("v1")
    graph.docs["doc1"] = {
        "id": "doc1",
        "tenant_id": "agent_test",
        "content": "alpha",
        "collection": "declarative",
        "metadata": json.dumps({"source": "a.pdf"}),
        names["embedding_prop"]: [0.1, 0.2],
    }

    points, next_offset = asyncio.run(
        handler.get_all_tenant_points("declarative", with_vectors=False)
    )
    assert next_offset is None
    assert [p.id for p in points] == ["doc1"]
    assert all(p.vector is None for p in points), "with_vectors=False must yield no vector"
    novec_queries = [q for q, _ in graph.queries if "SKIP $skip" in q]
    assert novec_queries, "the paged query must have run"
    assert all(names["embedding_prop"] not in q for q in novec_queries), (
        "with_vectors=False must not request the embedding column"
    )

    graph.queries.clear()
    points, _ = asyncio.run(
        handler.get_all_tenant_points("declarative", with_vectors=True)
    )
    assert points[0].vector == [0.1, 0.2], "with_vectors=True must return the vector"
    vec_queries = [q for q, _ in graph.queries if "SKIP $skip" in q]
    assert any(f"d.{names['embedding_prop']} AS embedding" in q for q in vec_queries)


def test_get_all_tenant_sources_returns_pairs_and_pages():
    graph = _FakeGraph()
    graph.epochs["agent_test"] = "v1"
    graph.docs["doc1"] = {
        "id": "doc1",
        "tenant_id": "agent_test",
        "content": "alpha",
        "collection": "declarative",
        "metadata": json.dumps({"source": "a.pdf"}),
    }
    graph.docs["doc2"] = {
        "id": "doc2",
        "tenant_id": "agent_test",
        "content": "beta",
        "collection": "declarative",
        "metadata": json.dumps({"source": "b.pdf", "chat_id": "chat1"}),
    }
    handler = _make_handler(graph)

    pairs, next_offset = asyncio.run(handler.get_all_tenant_sources("declarative"))
    assert pairs == [("a.pdf", None), ("b.pdf", "chat1")], pairs
    assert next_offset is None
    assert any("apoc.convert.fromJsonMap" in q for q, _ in graph.queries), (
        "the lightweight APOC query must be used"
    )

    page, next_offset = asyncio.run(
        handler.get_all_tenant_sources("declarative", limit=1)
    )
    assert page == [("a.pdf", None)] and next_offset == "1", (page, next_offset)
    page, next_offset = asyncio.run(
        handler.get_all_tenant_sources("declarative", limit=1, offset="1")
    )
    assert page == [("b.pdf", "chat1")] and next_offset == "2", (page, next_offset)
    page, next_offset = asyncio.run(
        handler.get_all_tenant_sources("declarative", limit=1, offset="2")
    )
    assert page == [] and next_offset is None, (page, next_offset)


def test_get_all_tenant_sources_falls_back_when_apoc_query_raises():
    graph = _FakeGraph()
    graph.epochs["agent_test"] = "v1"
    graph.fail_apoc = True
    handler = _make_handler(graph)
    names = handler._versioned_names("v1")
    graph.docs["doc1"] = {
        "id": "doc1",
        "tenant_id": "agent_test",
        "content": "alpha",
        "collection": "declarative",
        "metadata": json.dumps({"source": "a.pdf"}),
        names["embedding_prop"]: [0.1, 0.2],
    }
    graph.docs["doc2"] = {
        "id": "doc2",
        "tenant_id": "agent_test",
        "content": "beta",
        "collection": "declarative",
        "metadata": json.dumps({"source": "b.pdf", "chat_id": "chat1"}),
        names["embedding_prop"]: [0.3, 0.4],
    }

    pairs, next_offset = asyncio.run(handler.get_all_tenant_sources("declarative"))
    assert pairs == [("a.pdf", None), ("b.pdf", "chat1")], pairs
    assert next_offset is None
    fallback_queries = [
        q for q, _ in graph.queries
        if "SKIP $skip" in q and "apoc.convert.fromJsonMap" not in q
    ]
    assert fallback_queries, "the fallback must use get_all_tenant_points"
    assert all(names["embedding_prop"] not in q for q in fallback_queries), (
        "the fallback must request points without vectors"
    )


def main():
    _install_stubs()

    _pkg = types.ModuleType("catgraphrag_verstest")
    _pkg.__path__ = [REPO_ROOT]
    sys.modules["catgraphrag_verstest"] = _pkg

    global graphrag_handler

    tests = [
        test_read_generation_creates_v1_when_absent,
        test_read_generation_returns_existing_token,
        test_set_generation_writes_atomically,
        test_versioned_names_suffixes,
        test_ensure_version_probes_rebuilds_and_runs_once,
        test_retry_on_generation_change_reruns_whole_fn_once,
        test_query_cache_reuses_per_gen_and_recompiles_on_drift,
        test_decorated_paths_use_plain_session_run_no_execute_write,
        test_recall_tenant_memory_from_embedding_retries_whole_orchestration,
        test_add_point_writes_versioned_embedding_and_reads_find_it,
        test_initialize_ignores_legacy_global_names_without_migration,
        test_lazy_alignment_recreates_missing_per_agent_indexes,
        test_initialize_and_align_of_one_agent_do_not_touch_another,
        test_gc_generation_drops_only_own_agent_indexes_edges_props,
        test_build_query_get_all_tenant_points_novec_omits_embedding,
        test_build_query_get_all_tenant_sources_uses_apoc_projection,
        test_get_all_tenant_points_without_vectors_returns_none_and_no_embedding_column,
        test_get_all_tenant_sources_returns_pairs_and_pages,
        test_get_all_tenant_sources_falls_back_when_apoc_query_raises,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\nAll {len(tests)} tests passed.")


if __name__ == "__main__":
    main()
