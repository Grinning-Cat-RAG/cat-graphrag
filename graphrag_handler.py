import random
import math
import os
import uuid
import json
import re
import hashlib
import asyncio
import time
from typing import Any, List, Iterable, Dict, Tuple, Optional, AsyncContextManager, cast, LiteralString, Type, Annotated, Literal
from neo4j import AsyncGraphDatabase, AsyncDriver, AsyncSession
from neo4j.exceptions import Neo4jError
from langchain_core.documents import Document as LangChainDocument
from pydantic import Field, ConfigDict, BaseModel, BeforeValidator, create_model, model_validator

from cat import BaseVectorDatabaseHandler, Embeddings, VectorDatabaseSettings
from cat.services.memory.models import (
    DocumentRecall, PointStruct, Record, ScoredPoint, UpdateResult, VectorMemoryType
)
from cat.log import log

# Migration guard for the seamless re-embed swap (todo 12, P4). Prefer the
# Cat distributed lock (Redis-backed, cross-worker); fall back to a simple
# in-process asyncio lock when the Cat runtime is unavailable (e.g. the
# standalone test harness stubs ``cat`` without ``cat.db.crud``).
try:
    from cat.db.crud import distributed_lock
except ImportError:
    distributed_lock = None

from . import background_jobs
from .batched_delete import DELETE_BATCH_MAX_ITEMS, delete_in_batches
from .entity_extractor import EntityExtractor
from .epoch import EpochMixin
from .models import EntityType
from .source_graph_writer import (
    GRAPH_WRITE_BATCH_MAX_ITEMS,
    write_source_graph,
)
from cat.services.structured_llm import StructuredLLM, StructuredLLMError
from .tenant_write_lock import (
    TenantWriteLockTimeout,
    acquire_tenant_write_lock,
    detached_write_task,
    tenant_write_locked,
)
from .versioning import ensure_version, retry_on_generation_change, with_transient_retry

# Last-known GraphRAG connection config per agent, captured in ``_connect``
# whenever a handler connects. Used by the old-store cleanup on vector-memory
# switch (T24): after a graphrag -> other switch the Neo4j config is gone from
# the settings store (the category holds only the newly selected config), so
# the wipe must reconnect with the params the handler last used. Import-safe:
# plain module-level dict, no side effects.
_last_graphrag_config: Dict[str, Dict[str, Any]] = {}


#: Default wall-clock deadline (seconds) for ONE structured LLM call. A
#: streaming response has no overall deadline, so the phase must bound the
#: await itself; without it a stalled socket keeps the phase ``processing``
#: forever and the not-ready budget never gets a chance to run.
LLM_CALL_TIMEOUT_DEFAULT_SECONDS = 180.0

#: Largest per-source timeout multiplier after timeout escalation: a timeout
#: doubles the next attempt's deadline until this cap, then the timeout is
#: terminal.
LLM_CALL_TIMEOUT_MAX_MULTIPLIER = 4

#: TTL of the tenant-wide diagnostic context cache (seconds). A generation
#: change invalidates it immediately; the TTL bounds staleness of the rest.
DIAGNOSE_CONTEXT_TTL_SECONDS = 60.0

#: TTL of the per-source diagnostic result cache (seconds). The spaCy and
#: concept phases diagnose the same source back-to-back; sharing the result
#: halves the per-source Cypher work without making a refresh stale for long.
DIAGNOSE_SOURCE_TTL_SECONDS = 10.0

#: Version of the persisted per-source batched-extraction progress payload.
#: Bump when the payload shape/semantics change so older entries are treated
#: as stale and ignored/cleared.
CONCEPT_PROGRESS_VERSION = 1

#: Process-local fallback for the per-source progress store when Redis (or
#: the core ``cat.db.crud`` import) is unavailable. Keyed by progress key;
#: entries carry an absolute expiry so the settings TTL still bounds staleness.
#: Entries are cleared on terminal outcomes and successful Redis writes.
_CONCEPT_PROGRESS_FALLBACK: Dict[str, Dict[str, Any]] = {}


def llm_call_timeout_seconds() -> float:
    """Wall-clock deadline for one structured LLM extraction call.

    ``CAT_INGESTION_LLM_CALL_TIMEOUT_SECONDS`` overrides the 180 s default.
    Invalid (non-numeric, non-finite or non-positive) values fall back to the
    default, the same validation the plugin's other budgets apply.

    This is the BASE deadline: after a timeout the per-source attempt deadline
    escalates 1x -> 2x -> 4x (capped at 4x), and non-timeout failures keep the
    current multiplier.
    """
    raw = os.environ.get("CAT_INGESTION_LLM_CALL_TIMEOUT_SECONDS")
    if raw is None:
        return LLM_CALL_TIMEOUT_DEFAULT_SECONDS
    try:
        value = float(raw)
    except (TypeError, ValueError):
        log.warning(
            f"[GraphRAG] Invalid CAT_INGESTION_LLM_CALL_TIMEOUT_SECONDS={raw!r}; "
            f"using default {LLM_CALL_TIMEOUT_DEFAULT_SECONDS:.0f}s"
        )
        return LLM_CALL_TIMEOUT_DEFAULT_SECONDS
    if not math.isfinite(value) or value <= 0:
        log.warning(
            f"[GraphRAG] Non-positive/non-finite "
            f"CAT_INGESTION_LLM_CALL_TIMEOUT_SECONDS={value}; "
            f"using default {LLM_CALL_TIMEOUT_DEFAULT_SECONDS:.0f}s"
        )
        return LLM_CALL_TIMEOUT_DEFAULT_SECONDS
    return value


#: Reasoning override applied to the structured extraction call ONLY.
#:
#: ``~deepseek/deepseek-flash-latest`` is a reasoning model whose alias defaults
#: to reasoning enabled at effort ``high``. A real extraction generated ~6.6k
#: hidden reasoning tokens — 79 % of the output — which made latency 23–93 s and
#: occasionally pushed one call past the 180 s deadline. Disabling reasoning for
#: this one call removes those tokens; concept/relation extraction only needs the
#: final JSON, not a chain of thought. The agent's global LLM is never mutated.
EXTRACTION_REASONING_OVERRIDE: Dict[str, Any] = {"enabled": False}

#: Fallback reasoning override for endpoints that MANDATE reasoning.
#:
#: ``openai/gpt-oss-120b`` rejects ``{"enabled": False}`` with HTTP 400
#: "Reasoning is mandatory for this endpoint and cannot be disabled." The
#: smallest accepted effort keeps the extraction call working (the final JSON
#: is what matters, not the chain of thought); ``deepseek`` accepts it too.
EXTRACTION_REASONING_FALLBACK: Dict[str, Any] = {"effort": "low"}


def _supports_extra_body(llm: Any) -> bool:
    """Whether ``llm`` accepts a per-call ``extra_body`` (ChatOpenAI/OpenRouter)."""
    return "extra_body" in (getattr(type(llm), "model_fields", None) or {})


#: Name prefix of the background similarity tasks (see ``add_point_to_tenant``).
_SIMILARITY_TASK_PREFIX = "graphrag-similarity:"
_EXTRACTION_TASK_PREFIX = "graphrag-extraction:"

#: Points read per query when every point of a collection is listed (``get_all_tenant_points`` without a limit).
_PAGE_SIZE = 1000

#: Chunks extracted concurrently in one sub-batch of the spaCy phase (bounded memory and CPU burst).
_EXTRACTION_BATCH_SIZE = 32

#: Concept/relation items written per Neo4j transaction by ``_store_concept_relations``.
CONCEPT_WRITE_BATCH_SIZE = 200

#: Version of the batched concept/relation extraction pipeline. Bump when the
#: pipeline's output semantics change so the concept fingerprint invalidates
#: extractions produced by older versions.
CONCEPT_BATCH_PIPELINE_VERSION = "1"

#: Default importance criteria for concepts (interpolated into the batch prompt).
DEFAULT_CONCEPT_IMPORTANCE_GUIDANCE = (
    "Importance criteria: prioritize central, reusable, definitional concepts that the material "
    "explains, builds on, or returns to; rank incidental mentions, examples, and passing references "
    "lower. Return concepts ordered by descending importance (most important first)."
)

#: Default importance criteria for relations (interpolated into the batch prompt).
DEFAULT_RELATION_IMPORTANCE_GUIDANCE = (
    "Importance criteria: prioritize pedagogical, causal, and structural relations (prerequisites, "
    "definitions, composition, mechanisms) over incidental co-occurrence or loosely associated "
    "mentions. Return relations ordered by descending importance (most important first)."
)


def _point_batch_size() -> int:
    """The core's configured point batch size (``CAT_INGESTION_POINT_BATCH_SIZE``, default 256)."""
    from cat.rabbit_hole.batching import point_batch_size

    return point_batch_size()


def _embed_batch_size() -> int:
    """The core's configured embed batch size (``CAT_INGESTION_EMBED_BATCH_SIZE``, default 64)."""
    from cat.rabbit_hole.batching import embed_batch_size

    return embed_batch_size()


async def _result_rows(result: Any) -> List[Dict[str, Any]]:
    """Consume a Neo4j result as a list of records (tolerant of the standalone harness fakes)."""
    data = getattr(result, "data", None)
    if callable(data):
        return list(await data())
    rows: List[Dict[str, Any]] = []
    async for record in result:
        rows.append(record)
    return rows


def _is_openrouter(llm: Any) -> bool:
    """Whether ``llm`` targets OpenRouter, the only API that knows ``reasoning``.

    A plain OpenAI-compatible endpoint rejects unknown request arguments, so
    the override is sent only when the base URL is OpenRouter's.
    """
    for attr in ("openai_api_base", "base_url", "api_base"):
        value = getattr(llm, attr, None)
        if value and "openrouter.ai" in str(value).lower():
            return True
    return False


def _extraction_call_kwargs(
    llm: Any,
    reasoning: Dict[str, Any] | None = None,
    max_tokens: int | None = None,
) -> Dict[str, Any]:
    """Per-call kwargs for the extraction invocation (never mutate ``llm``).

    ``max_tokens`` is the per-call output-token guard from the agent settings;
    it is omitted when ``None`` (the provider-rejection fallback retry).
    """
    kwargs: Dict[str, Any] = {"stream": False}
    if max_tokens is not None:
        kwargs["max_tokens"] = int(max_tokens)
    if _supports_extra_body(llm) and _is_openrouter(llm):
        kwargs["extra_body"] = {
            "reasoning": dict(reasoning or EXTRACTION_REASONING_OVERRIDE)
        }
    return kwargs


class _NonStreamingStructuredLLM:
    """Per-call view: no streaming, bounded output and (on OpenRouter) no reasoning for ONE extraction call.

    The LangChain idiom ``llm.bind(streaming=False)`` does NOT survive the
    native structured path: a ``RunnableBinding`` forwards
    ``with_structured_output`` to the UNBOUND model
    (``RunnableBinding.__getattr__``), so the binding's kwargs never reach the
    call. This view applies a falsy ``stream`` kwarg to the runnable that is
    actually invoked (``BaseChatModel._streaming_disabled`` honors it), with a
    ``bind`` fallback for models whose ``with_structured_output`` rejects extra
    kwargs.

    When the base URL is OpenRouter (``_is_openrouter``) it also sends the
    ``reasoning`` override through ``extra_body``: the extraction model reasons
    at effort ``high`` by default, spending most of its output on hidden
    tokens. Other providers reject that field and never receive it. The
    per-call ``max_tokens`` guard is applied through the same kwargs; a
    provider that rejects it raises a clear ``ValueError`` so the caller can
    retry once without the guard instead of silently dropping it. The agent's
    global LLM/config is never mutated.
    """

    #: Exposed so a caller/test can assert streaming is off for this view.
    streaming = False

    def __init__(
        self,
        llm: Any,
        reasoning: Dict[str, Any] | None = None,
        max_tokens: int | None = None,
    ):
        self._llm = llm
        #: Exposed so a caller/test can assert the per-call override.
        self.call_kwargs = _extraction_call_kwargs(llm, reasoning, max_tokens)

    def with_structured_output(self, output_model: Any) -> Any:
        try:
            # ChatOpenAI/OpenRouterLLM pass extra kwargs through to
            # ``bind_tools``, so ``stream``, ``max_tokens`` and ``extra_body``
            # reach the request.
            return self._llm.with_structured_output(
                output_model, **self.call_kwargs
            )
        except (AttributeError, TypeError, ValueError):
            bounded = self._llm.with_structured_output(output_model)
            try:
                return bounded.bind(**self.call_kwargs)
            except (AttributeError, TypeError, ValueError) as bind_error:
                if "max_tokens" in self.call_kwargs:
                    raise ValueError(
                        "max_tokens is not supported by this provider: "
                        f"{bind_error}"
                    ) from bind_error
                return bounded

    async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
        call_kwargs = {**self.call_kwargs, **kwargs}
        try:
            bound = self._llm.bind(**call_kwargs)
        except AttributeError:
            return await self._llm.ainvoke(*args, **kwargs)
        except (TypeError, ValueError) as error:
            if "max_tokens" in self.call_kwargs:
                raise ValueError(
                    "max_tokens is not supported by this provider: "
                    f"{error}"
                ) from error
            return await self._llm.ainvoke(*args, **kwargs)
        return await bound.ainvoke(*args)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._llm, name)


def _without_streaming(
    llm: Any,
    reasoning: Dict[str, Any] | None = None,
    max_tokens: int | None = None,
) -> Any:
    """Return a no-streaming view of ``llm`` for the structured call (no reasoning on OpenRouter).

    ``max_tokens`` is the per-call output-token guard; a provider that rejects
    it raises a clear ``ValueError`` so the caller can retry once without it.
    """
    if hasattr(llm, "with_structured_output"):
        return _NonStreamingStructuredLLM(llm, reasoning, max_tokens)
    kwargs = _extraction_call_kwargs(llm, reasoning, max_tokens)
    try:
        return llm.bind(**kwargs)
    except AttributeError:
        return llm
    except (TypeError, ValueError) as error:
        if max_tokens is not None:
            raise ValueError(
                "max_tokens is not supported by this provider: "
                f"{error}"
            ) from error
        return llm


def _is_reasoning_mandatory_error(error: BaseException) -> bool:
    """Whether ``error`` is OpenRouter rejecting a disabled reasoning override.

    ``openai/gpt-oss-120b`` mandates reasoning and answers HTTP 400
    "Reasoning is mandatory for this endpoint and cannot be disabled." when the
    extraction call sends ``{"enabled": False}``. That is terminal (retrying the
    same body can never succeed), so the caller falls back to effort ``low``
    once instead of looping on ``not_ready``.
    """
    text = str(error).lower()
    return "reasoning is mandatory" in text and "cannot be disabled" in text


def _is_max_tokens_unsupported_error(error: BaseException) -> bool:
    """Whether ``error`` is a provider rejecting the per-call ``max_tokens`` guard.

    Providers reject the guard either with a ``TypeError``/``ValueError`` when
    the request is built, or with a ``StructuredLLMError`` wrapping an HTTP 400
    such as "Unsupported parameter: 'max_tokens' is not supported with this
    model. Use 'max_completion_tokens' instead.".
    """
    if isinstance(error, (TypeError, ValueError)):
        return True
    text = str(error).lower()
    if "max_tokens" not in text and "max tokens" not in text:
        return False
    markers = (
        "unsupported",
        "not supported",
        "unknown",
        "unrecognized",
        "unexpected",
        "invalid",
        "not allowed",
        "rejected",
        "cannot be used",
        "max_completion_tokens",
    )
    return any(marker in text for marker in markers)


def _is_timeout_error(error: BaseException) -> bool:
    """Whether ``error`` is a wall-clock or client-side timeout."""
    if isinstance(error, (asyncio.TimeoutError, TimeoutError)):
        return True
    return "timeout" in type(error).__name__.lower()


def _error_attr(error: BaseException, name: str) -> Any:
    """Read ``name`` from ``error`` or a nested response/body/error container."""
    value = getattr(error, name, None)
    if value is not None:
        return value
    for container_name in ("response", "body", "error", "details"):
        container = getattr(error, container_name, None)
        if isinstance(container, dict):
            if name in container:
                return container[name]
        elif container is not None:
            value = getattr(container, name, None)
            if value is not None:
                return value
    return None


def _positive_number(value: Any) -> bool:
    """Whether ``value`` is a positive int/float (never a bool)."""
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return value > 0
    return False


def _has_completion_token_signal(error: BaseException) -> bool:
    """Whether ``error`` carries usage/completion-token signals."""
    for name in ("completion_tokens", "output_tokens"):
        if _positive_number(_error_attr(error, name)):
            return True
    usage = _error_attr(error, "usage")
    if isinstance(usage, dict):
        for name in ("completion_tokens", "output_tokens"):
            if _positive_number(usage.get(name)):
                return True
    elif usage is not None:
        for name in ("completion_tokens", "output_tokens"):
            if _positive_number(getattr(usage, name, None)):
                return True
    return False


def _json_is_unbalanced(text: str) -> bool:
    """Whether ``text`` has an unclosed string or bracket/brace."""
    stack: List[str] = []
    in_string = False
    escaped = False
    pairs = {"}": "{", "]": "["}
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if not stack or stack[-1] != pairs[ch]:
                return True
            stack.pop()
    return in_string or bool(stack)


def _looks_like_truncated_json(raw: str) -> bool:
    """Whether ``raw`` is a truncated concepts/relations JSON payload.

    Requires a JSON object/array start, a ``json.loads`` failure, an unbalanced
    payload (unclosed string/bracket) and a concepts/relations mention. A
    balanced but malformed payload (e.g. a trailing comma) is not classified as
    truncated, and arbitrary prose ("not json at all") never matches.
    """
    text = (raw or "").strip()
    if not text or text[0] not in "{[":
        return False
    try:
        json.loads(text)
        return False
    except (json.JSONDecodeError, ValueError):
        pass
    lowered = text.lower()
    if "concept" not in lowered and "relation" not in lowered:
        return False
    return _json_is_unbalanced(text)


def _is_length_limit_error(error: BaseException) -> bool:
    """Whether ``error`` signals a provider output/context length limit.

    Detects provider length-limit failures from the error message (e.g.
    "output length limit exceeded", "maximum context length", "max_tokens",
    "finish_reason=length", "truncated", "incomplete"), error attributes
    (``finish_reason == "length"`` or usage/completion-token signals) and a
    truncated JSON ``raw_text`` payload (starts with ``{``/``[``, fails
    ``json.loads``, is unbalanced and mentions concepts/relations).

    Timeouts and arbitrary malformed non-length JSON (e.g. "not json at all")
    are never classified as length limits. A provider rejecting the per-call
    ``max_tokens`` guard is also not a length limit.
    """
    if _is_timeout_error(error):
        return False

    text = str(error).lower()
    unsupported_markers = (
        "unsupported",
        "not supported",
        "unknown",
        "unrecognized",
        "unexpected",
        "invalid",
        "not allowed",
        "rejected",
        "cannot be used",
    )
    if ("max_tokens" in text or "max tokens" in text) and any(
        marker in text for marker in unsupported_markers
    ):
        return False

    finish_reason = _error_attr(error, "finish_reason")
    if isinstance(finish_reason, str) and finish_reason.strip().lower() in (
        "length",
        "max_tokens",
    ):
        return True
    if _has_completion_token_signal(error):
        return True

    if any(
        marker in text
        for marker in (
            "length limit",
            "max_tokens",
            "max tokens",
            "maximum context length",
            "context length",
            "token limit",
            "too many tokens",
            "truncated",
            "incomplete",
            "max_completion_tokens",
            "completion tokens",
            "completion_tokens",
        )
    ):
        return True
    if ("finish_reason" in text or "finish reason" in text) and "length" in text:
        return True

    raw = getattr(error, "raw_text", "") or ""
    return _looks_like_truncated_json(raw)


def _upper_str(value: Any) -> str:
    """Strip + uppercase a value before Literal validation.

    Used by ``_build_llm_output_model`` so the LLM may emit lowercase or
    mixed-case concept/relation types and still validate against the
    UPPERCASED whitelist keys (Metis M1, case normalization).
    """
    return str(value).strip().upper()


def _normalize_entity_name(name: str) -> str:
    """Full normalization for a stored entity name.

    Must produce EXACTLY the string fed to the identity hash
    (``EntityExtractor.get_entity_hash``): lower + strip, then removal of a
    single leading article. Keeping both in lockstep guarantees the stored
    name and the hash input are identical strings.
    """
    normalized = name.lower().strip()
    return re.sub(r"^(the|a|an)\s+", "", normalized)


_CHAT_PROVENANCE_PREFIX = "chat:"


def provenance_key(source: str, chat_id: Optional[str] = None) -> str:
    """The provenance key of a source on the RELATED_TO edges it contributes to (``source_files``): its name in the
    knowledge base (the key every edge carried before chats were told apart), ``chat:<chat_id>:<name>`` in a chat.
    A file with the same name in the knowledge base and in a chat are two sources: deleting one never strips the
    other's provenance."""
    return source if chat_id is None else f"{_CHAT_PROVENANCE_PREFIX}{chat_id}:{source}"


_ROUTE_PHASE, _ROUTE_RESUME, _ROUTE_JOB = "phase", "resume", "job"
_ROUTE_SIMILARITY, _ROUTE_NONE = "similarity", "none"
# The LLM phase may answer not_ready (a transient LLM failure): retried within the budget of the phase.
_GRAPH_JOB_NOT_READY_BUDGET_SECONDS = 300.0


def _route_key(metadata: Dict) -> Tuple[Optional[str], Optional[str]]:
    """The source of a point: its name and its chat (a file with the same name in the knowledge base and in a chat
    are two sources)."""
    return metadata.get("source"), metadata.get("chat_id")


# The graph work of the writes made outside an ingestion, per tenant: (collection, source, chat) -> its route. One
# worker per tenant in this process goes through it, one source at a time, on one agent it loads: a burst of writes
# to the same source is rebuilt once, and the work never piles up in parallel.
_outside_work: Dict[str, Dict[Tuple[str, str, Optional[str]], str]] = {}
_outside_workers: Dict[str, asyncio.Task] = {}


def _schedule_outside_work(tenant: str, collection_name: str, source: str, chat_id: Optional[str], route: str) -> None:
    _outside_work.setdefault(tenant, {})[(collection_name, source, chat_id)] = route
    worker = _outside_workers.get(tenant)
    if worker is None or worker.done():
        _outside_workers[tenant] = background_jobs.start(_outside_worker(tenant))


async def _outside_worker(tenant: str) -> None:
    """Build the graph of the sources written outside their ingestion (see ``GraphRAGHandler._graph_routes``):

    - a source with a state row (e.g. cloned, completed or in error): the core's ``rerun_source``, which runs its graph
      phases (made due by the write) under the source's lock and records them;
    - a source without one (e.g. a memory dump, the memory API): the work of its graph phases, under the core's lock
      of the source (one at a time across the pods, and never together with an ingestion of that name). It is left
      to the ingestion when the source got a row meanwhile.

    Best effort for the row-less sources: there is no state to resume them from if the pod dies meanwhile.
    """
    ccat = handler = None
    try:
        while _outside_work.get(tenant):
            (collection_name, source, chat_id), route = _outside_work[tenant].popitem()
            try:
                if ccat is None:
                    ccat = await background_jobs.load_agent(tenant)
                    handler = getattr(ccat, "vector_memory_handler", None)
                if not isinstance(handler, GraphRAGHandler):
                    log.info(f"[GraphRAG] Graph of the writes of {tenant} not built: gone, or not on GraphRAG")
                    _outside_work.pop(tenant, None)
                    return
                if route == _ROUTE_RESUME:
                    await ccat.rabbit_hole.rerun_source(ccat, source, chat_id)
                else:
                    await _build_rowless_source(ccat, handler, tenant, collection_name, source, chat_id)
            except Exception as e:  # noqa: BLE001 - one source failing does not stop the others
                log.error(f"[GraphRAG] Graph of '{source}' ({tenant}) failed: {e}")
    finally:
        if _outside_workers.get(tenant) is asyncio.current_task():
            _outside_workers.pop(tenant, None)


async def _build_rowless_source(
    ccat, handler: "GraphRAGHandler", tenant: str, collection_name: str, source: str, chat_id: Optional[str],
) -> None:
    from cat.db.cruds import ingestions as crud_ingestions
    from cat.rabbit_hole import engine
    from cat.rabbit_hole.phases import IngestionSource
    from cat.utils import is_url

    async with engine.source_lock(IngestionSource(tenant, chat_id, source, "url" if is_url(source) else "file")):
        if await crud_ingestions.get_status(tenant, chat_id, source) is not None:
            return  # it got a state meanwhile: its ingestion owns its graph
        spacy = await handler.run_spacy_extraction_phase(source, collection_name, chat_id)
        if spacy.get("status") != "done":
            log.error(f"[GraphRAG] Graph of '{source}' ({tenant}) not built: {spacy.get('reason')}")
            return
        started = asyncio.get_running_loop().time()
        while True:
            concepts = await handler.run_llm_extraction_phase(source, collection_name, chat_id, cat=ccat)
            waited = asyncio.get_running_loop().time() - started
            if concepts.get("status") != "not_ready" or waited > _GRAPH_JOB_NOT_READY_BUDGET_SECONDS:
                break
            await asyncio.sleep(concepts.get("retry_after") or 5)
        if concepts.get("status") not in ("done", "skipped"):
            log.error(f"[GraphRAG] Concepts of '{source}' ({tenant}) not built: {concepts.get('reason')}")


def _stored_metadata(raw: Any) -> Dict:
    """The metadata of a stored Document as its caller stored it: parsed from the JSON property, without the
    ``tenant_id`` the handler used to add to it (the tenant is a property of the Document, never caller metadata:
    the core takes the metadata shared by the points of a source for its upload metadata)."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            return {}
    if not isinstance(raw, dict):
        return {}
    return {k: v for k, v in raw.items() if k != "tenant_id"}


def _document_metadata(metadata: Optional[Dict]) -> Dict:
    """The metadata stored on a Neo4j Document row: a shallow copy of the caller's metadata without
    ``source_chunks``.

    The full source element list (``source_chunks``) is already summarized by ``page_start``/``page_end`` and
    remains in the chunks artifact; persisting it on every Document row made each row carry the whole source (e.g.
    a 1.4 MB book per chunk) and made the derived-graph index read blow up Neo4j's heap. No in-tree consumer reads
    ``source_chunks`` from a stored point: RITA uses ``page_start``/``page_end``, the core and GraphRAG never
    reference it, and cat_alog strips it from catalogue cards. Every other key is kept and the caller's dict is
    never mutated.
    """
    if not isinstance(metadata, dict):
        return {}
    return {k: v for k, v in metadata.items() if k != "source_chunks"}


def _diagnose_default_tokenizer(text: str) -> int:
    """Conservative character-based token estimate used when the embedder exposes no tokenizer."""
    return max(1, len(text) // 3)


def _merge_entity_metadata(existing_raw: Optional[str], incoming: Dict) -> Dict:
    """Merge incoming entity metadata into existing (JSON-string) metadata.

    Returns the accumulated shape ``{"source_documents": [...],
    "confidence": <max>}``: ``source_documents`` is a dedup union and
    ``confidence`` is a running maximum. The legacy single-document key
    ``source_document`` is absorbed for backward compatibility.
    """
    prev_docs: List[str] = []
    prev_conf: float = 0.0
    if existing_raw:
        try:
            prev = json.loads(existing_raw) or {}
        except (TypeError, ValueError):
            prev = {}
        prev_docs = prev.get("source_documents") or []
        if not prev_docs and prev.get("source_document"):
            prev_docs = [prev["source_document"]]
        try:
            prev_conf = float(prev.get("confidence") or 0.0)
        except (TypeError, ValueError):
            prev_conf = 0.0
    try:
        inc_conf = float(incoming.get("confidence") or 0.0)
    except (TypeError, ValueError):
        inc_conf = 0.0
    docs = list(prev_docs)
    for doc_id in incoming.get("source_documents") or []:
        if doc_id not in docs:
            docs.append(doc_id)
    return {"source_documents": docs, "confidence": max(prev_conf, inc_conf)}


def _chunk_write_batches(items: List[Any]) -> Iterable[List[Any]]:
    """Split ``items`` into sequential slices of at most ``GRAPH_WRITE_BATCH_MAX_ITEMS`` items.

    The guard is a memory guard, not a tuning knob: slices run one after another, never concurrently, so a very
    large clone write cannot materialise an unbounded transaction. Read at call time (the constant is a module-level
    guard).
    """
    max_items = GRAPH_WRITE_BATCH_MAX_ITEMS
    if max_items < 1:
        raise ValueError("GRAPH_WRITE_BATCH_MAX_ITEMS must be >= 1")
    for start in range(0, len(items), max_items):
        yield items[start : start + max_items]


class GraphRAGHandler(EpochMixin, BaseVectorDatabaseHandler):
    """
    Advanced GraphRAG handler with:
    - Neo4j 5.23+ vector indexes (HNSW)
    - Entity extraction with spaCy
    - Knowledge graph with entities and semantic relations
    - Hybrid retrieval (vector + graph + entity expansion)
    """
    def __init__(
        self,
        neo4j_uri: str,
        neo4j_user: str,
        neo4j_password: str,
        neo4j_database: str = "neo4j",
        neo4j_kwargs: Dict = None,
        document_vector_index: str = "document_embeddings",
        entity_vector_index: str = "entity_embeddings",
        vector_similarity_threshold: float = 0.7,
        enable_entity_extraction: bool = True,
        enable_entity_embeddings: bool = False,
        enable_entity_expansion: bool = True,
        spacy_models: Dict[str, str] = None,
        extra_technology_patterns: List[str] | None = None,
        graph_retrieval_depth: int = 2,
        graph_decay_factor: float = 0.5,
        connection_pool_size: int = 50,
        enable_concept_relations: bool = False,
        concept_relations_prompt: str | None = None,
        concept_definitions: str | None = None,
        relation_definitions: str | None = None,
        concept_extraction_batch_chars: int = 3000,
        concept_extraction_max_batches: int = 4,
        concept_extraction_batch_overlap_chars: int = 0,
        concept_extraction_max_concepts_per_batch: int = 25,
        concept_relation_max_per_call: int = 50,
        concept_relation_group_concepts: int = 25,
        concept_relation_group_overlap: int = 12,
        concept_relation_max_calls: int = 20,
        concept_extraction_max_output_tokens: int = 8192,
        concept_extraction_min_split_chars: int = 500,
        concept_extraction_max_split_depth: int = 4,
        concept_relation_text_chars: int = 6000,
        concept_extraction_known_concepts_max: int = 200,
        concept_extraction_progress_ttl_seconds: int = 604800,
        concept_importance_guidance: str = DEFAULT_CONCEPT_IMPORTANCE_GUIDANCE,
        relation_importance_guidance: str = DEFAULT_RELATION_IMPORTANCE_GUIDANCE,
        enable_knowledge_graph: bool = False,
        enable_student_knowledge_graph: bool = False,
        save_memory_snapshots: bool = False,
    ):
        super().__init__(save_memory_snapshots=save_memory_snapshots)

        self._neo4j_uri = neo4j_uri
        self._neo4j_user = neo4j_user
        self._neo4j_password = neo4j_password
        self._neo4j_database = neo4j_database
        self._neo4j_kwargs = neo4j_kwargs or {}
        self._document_vector_index = document_vector_index
        self._entity_vector_index = entity_vector_index
        self._vector_similarity_threshold = vector_similarity_threshold
        self._enable_entity_extraction = enable_entity_extraction
        self._enable_entity_embeddings = enable_entity_embeddings
        self._enable_entity_expansion = enable_entity_expansion
        self._spacy_models = spacy_models or {"en": "en_core_web_sm"}
        self._extra_technology_patterns=extra_technology_patterns
        self._graph_retrieval_depth=graph_retrieval_depth
        self._graph_decay_factor=graph_decay_factor
        self._connection_pool_size=connection_pool_size
        self._enable_concept_relations = enable_concept_relations
        # Per-source LLM-extraction attempt counter (process-local). The core
        # retries a ``not_ready`` phase within its budget without telling the
        # phase which attempt it is, so the first ``not_ready`` -> ``error``
        # transition is tracked here. Reset when the extraction succeeds (or
        # terminally fails) so a later re-ingestion starts a fresh budget.
        self._concept_attempts: Dict[str, int] = {}
        # Per-source CALL-TIMEOUT multiplier (process-local, starts at 1, doubles
        # up to 4 after a timeout). Non-timeout failures leave it untouched; a
        # terminal outcome (done or error) clears it. Used by the combined /
        # custom-prompt path; the batched stages use the per-batch maps below.
        self._concept_timeout_factors: Dict[str, int] = {}
        # Per-batch/group attempt counters and timeout multipliers keyed by
        # ``source|stage|index``. Persisted in the source progress payload and
        # restored on resume; only real timeouts escalate (1x -> 2x -> 4x),
        # length-limit never increments, and a terminal outcome clears them.
        self._concept_batch_attempts: Dict[str, int] = {}
        self._concept_batch_timeout_factors: Dict[str, int] = {}
        self._concept_relations_prompt = concept_relations_prompt
        self._concept_definitions = parse_definitions(concept_definitions or DEFAULT_CONCEPT_DEFINITIONS)
        self._relation_definitions = parse_definitions(relation_definitions or DEFAULT_RELATION_DEFINITIONS)
        # Raw (unparsed) definition strings: comments + formatting preserved
        # verbatim, same ``or DEFAULT_*`` fallback as the parsed-dict block above.
        # Interpolated into the LLM extraction prompt (todo 4).
        self._raw_concept_definitions = concept_definitions or DEFAULT_CONCEPT_DEFINITIONS
        self._raw_relation_definitions = relation_definitions or DEFAULT_RELATION_DEFINITIONS
        # Batched concept/relation extraction settings (all material for the
        # concept fingerprint; consumed by the batch pipeline in later todos).
        self._concept_extraction_batch_chars = concept_extraction_batch_chars
        self._concept_extraction_max_batches = concept_extraction_max_batches
        self._concept_extraction_batch_overlap_chars = concept_extraction_batch_overlap_chars
        self._concept_extraction_max_concepts_per_batch = concept_extraction_max_concepts_per_batch
        self._concept_relation_max_per_call = concept_relation_max_per_call
        self._concept_relation_group_concepts = concept_relation_group_concepts
        self._concept_relation_group_overlap = concept_relation_group_overlap
        self._concept_relation_max_calls = concept_relation_max_calls
        self._concept_extraction_max_output_tokens = concept_extraction_max_output_tokens
        self._concept_extraction_min_split_chars = concept_extraction_min_split_chars
        self._concept_extraction_max_split_depth = concept_extraction_max_split_depth
        self._concept_relation_text_chars = concept_relation_text_chars
        self._concept_extraction_known_concepts_max = concept_extraction_known_concepts_max
        self._concept_extraction_progress_ttl_seconds = concept_extraction_progress_ttl_seconds
        self._concept_importance_guidance = concept_importance_guidance
        self._relation_importance_guidance = relation_importance_guidance
        self._enable_knowledge_graph = enable_knowledge_graph
        # Visualization-only flag (D2): never gates backend extraction/retrieval.
        self._enable_student_knowledge_graph = enable_student_knowledge_graph

        self._driver: Optional[AsyncDriver] = None
        self._pending_entity_tasks: List[asyncio.Task] = []
        # Per-source view of the same background tasks (T22): maps a source
        # ``(name, chat_id)`` to the tasks spawned for its points, so the spaCy
        # phase can join ONLY this source's work. Tasks are also in the flat
        # ``_pending_entity_tasks`` list (close() drains both).
        self._pending_source_tasks: Dict[Tuple[str, Optional[str]], List[asyncio.Task]] = {}
        # Neo4j write transactions are serialised per tenant by the tenant
        # write lock (see tenant_write_lock.py) and, on the graph path, by the
        # one-transaction-per-source writer (source_graph_writer.py). This
        # semaphore stays at 1 as a belt-and-braces guard: it must never allow
        # more than one concurrent write transaction, which is exactly the
        # condition that deadlocked on shared Entity nodes. Do not raise it and
        # do not make it configurable.
        self._neo4j_write_semaphore = asyncio.Semaphore(1)
        self._user_message = None
        self._embedder: Optional[Embeddings] = None
        # In-process fallback lock for reembed_tenant when the Cat distributed
        # lock is unavailable (see the module-level try/except import).
        self._reembed_lock = asyncio.Lock()

        # Per-tenant in-process fallback locks for the tenant write lock when
        # ``cat.db.crud.distributed_lock`` is unavailable (standalone harness).
        # Production always uses the distributed lock (see tenant_write_lock).
        self._local_write_locks: Dict[str, asyncio.Lock] = {}

        # Lazy embedder-alignment guard: the embedder is injected by the
        # plugin hooks AFTER the core bootstrap, so initialize() cannot rely
        # on it. The first post-hook read/ingestion path performs the
        # alignment (index-dims fix or shadow re-embed) exactly once.
        self._alignment_lock = asyncio.Lock()
        self._alignment_done = False

        # Serializes _connect against concurrent lazy-initialization: the
        # handler connects lazily, so two concurrent first-use calls would both
        # observe _driver is None and create two drivers (duplicate boot
        # warnings). Double-checked guard inside the lock fixes that.
        self._connect_lock = asyncio.Lock()

        # Versioned-schema state (todo 11, P4): the generation token read from
        # (:Epoch {tenant_id, generation}), the resolved version-suffixed names,
        # and the per-generation compiled-query cache {query_key: {gen: cypher}}.
        self._generation: Optional[str] = None
        self._names: Dict[str, str] = {}
        self._query_cache: Dict[str, Dict[str, str]] = {}
        # Tenant-wide diagnostic context cache: (agent, collection, generation) -> (expires_at, context).
        self._diagnose_context_cache: Dict[Tuple[str, str, str], Tuple[float, Dict[str, Any]]] = {}
        # Per-source diagnostic result cache: (source, collection, chat_id, generation) -> (expires_at, data).
        self._diagnose_source_cache: Dict[Tuple[str, str, Optional[str], str], Tuple[float, Dict[str, Any]]] = {}

        # Initialize entity extractor
        self._entity_extractor: Optional[EntityExtractor] = EntityExtractor(
            models=self._spacy_models,
            extra_technology_patterns=self._extra_technology_patterns or None,
        ) if self._enable_entity_extraction else None
    
    def to_dict(self):
        return {
            "neo4j_uri": self._neo4j_uri,
            "neo4j_user": self._neo4j_user,
            "neo4j_password": self._neo4j_password,
            "neo4j_database": self._neo4j_database,
            "neo4j_kwargs": self._neo4j_kwargs,
            "document_vector_index": self._document_vector_index,
            "entity_vector_index": self._entity_vector_index,
            "vector_similarity_threshold": self._vector_similarity_threshold,
            "enable_entity_extraction": self._enable_entity_extraction,
            "enable_entity_embeddings": self._enable_entity_embeddings,
            "enable_entity_expansion": self._enable_entity_expansion,
            "spacy_models": self._spacy_models,
            "extra_technology_patterns": self._extra_technology_patterns,
            "graph_retrieval_depth": self._graph_retrieval_depth,
            "graph_decay_factor": self._graph_decay_factor,
            "connection_pool_size": self._connection_pool_size,
        }

    def _is_valid_vector(self, vector: List[float]) -> bool:
        """Check if a vector has non-zero and finite L2-norm."""
        _l2_sq = sum(x * x for x in vector)
        return _l2_sq != 0.0 and math.isfinite(math.sqrt(_l2_sq))

    @staticmethod
    def _is_empty_mapping(vector) -> bool:
        """Whether the point carries a legacy ``vector={}`` empty mapping.

        The old two-phase engine's staging pass wrote ``vector={}`` (a truthy-type but empty ``dict``), NOT a
        numeric zero-norm vector. The current core writes a source once and always stores the ``List[float]``
        returned by the embedder (a zero-norm *list* on a fallback), so an empty mapping can only come from data
        written by that legacy two-pass engine.
        """
        return isinstance(vector, dict) and not vector

    async def _is_empty_vector_staging_pass(
        self, source: Optional[str], metadata: Dict | None, vector=None
    ) -> bool:
        """Whether this write belongs to a legacy empty-vector staging pass.

        The old two-phase engine stored every chunk TWICE: once in ``parsing_chunking`` with ``vector={}`` and
        again in ``embedding`` with real vectors (or payload-only for images). Graph extraction is
        vector-independent, so it must run on the second pass only. The current core writes a source once, so this
        discriminator never fires there; it stays to keep data written by the legacy engine readable.

        The discriminator is the CONJUNCTION of two signals:

        1. the point carries the empty mapping ``vector={}`` (see :meth:`_is_empty_mapping`) — written ONLY by the
           staging pass; and
        2. the source's recorded phase is ``parsing_chunking``.

        Vector VALIDITY is still not the discriminator: a legitimate payload-only / zero-norm vector (list) MUST
        build the graph.

        No status doc / no empty mapping (direct writes) means "not a staging pass": build the graph, as before.
        """
        if not source or not self._is_empty_mapping(vector):
            return False
        try:
            from cat.db.cruds import ingestions as crud_ingestions

            chat_id = (metadata or {}).get("chat_id")
            doc = await crud_ingestions.get_status(self.agent_id, chat_id, source)
        except Exception:  # noqa: BLE001 - never let the discriminator break a write
            return False
        if not doc:
            return False
        return doc.get("phase") == "parsing_chunking"

    @staticmethod
    def _next_generation(gen: str) -> str:
        """Increment a generation token: 'v1' -> 'v2', 'v2' -> 'v3'."""
        try:
            return f"v{int(gen.lstrip('v')) + 1}"
        except ValueError:
            return "v2"

    def _eq(self, other: "GraphRAGHandler") -> bool:
        return self.to_dict() == other.to_dict()

    @property
    def user_message(self) -> Optional[str]:
        return self._user_message

    @user_message.setter
    def user_message(self, value: str):
        self._user_message = value

    @property
    def embedder(self) -> Optional[Embeddings]:
        return self._embedder

    @embedder.setter
    def embedder(self, value: Embeddings):
        self._embedder = value
        
    @property
    def client(self):
        return self._driver

    @property
    def entity_extractor(self) -> EntityExtractor | None:
        return self._entity_extractor
        
    def tenant_field_condition(self) -> Dict:
        return {"key": "tenant_id", "match": {"value": self.agent_id}}
        
    def _get_session(self) -> AsyncContextManager[AsyncSession]:
        if not self._driver:
            raise RuntimeError("Neo4j driver not initialized")
        return self._driver.session(database=self._neo4j_database)
            
    async def _ensure_connected(self):
        if not self._driver:
            await self._connect()
            
    async def _connect(self):
        async with self._connect_lock:
            if self._driver is not None:
                return
            try:
                self._driver: AsyncDriver = AsyncGraphDatabase.driver(
                    self._neo4j_uri,
                    auth=(self._neo4j_user, self._neo4j_password),
                    max_connection_pool_size=self._connection_pool_size,
                    connection_acquisition_timeout=60,
                    # Suppress GQL warnings 01N51 / 01N52 ("relationship type / property
                    # key does not exist") that Neo4j emits on a fresh database before any
                    # schema elements have been written.  These are harmless — queries that
                    # match nothing simply return zero rows — but pollute the log on startup.
                    notifications_disabled_classifications=["UNRECOGNIZED"],
                    **self._neo4j_kwargs,
                )
                assert isinstance(self._driver, AsyncDriver)
                async with self._driver.session(database=self._neo4j_database) as session:
                    await session.run("RETURN 1")
                # Record the connection config for the old-store cleanup on
                # vector-memory switch (T24): after a graphrag -> other switch
                # the Neo4j config is gone from the settings store, so the wipe
                # reconnects with the params this handler last used.
                agent_key = getattr(self, "agent_id", None)
                if agent_key:
                    _last_graphrag_config[agent_key] = {
                        "neo4j_uri": self._neo4j_uri,
                        "neo4j_user": self._neo4j_user,
                        "neo4j_password": self._neo4j_password,
                        "neo4j_database": self._neo4j_database,
                        "neo4j_kwargs": self._neo4j_kwargs,
                    }
                log.debug(f"Connected to Neo4j at {self._neo4j_uri}")
            except Exception as e:
                log.error(f"Failed to connect to Neo4j: {e}")
                raise

    @staticmethod
    async def _ensure_constraints_in_session(session):
        """Creates integrity constraints using an already opened session."""
        # noinspection SqlNoDataSourceInspection
        constraints = [
            "CREATE CONSTRAINT document_id_unique IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE",
            "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE",
            "CREATE CONSTRAINT collection_unique IF NOT EXISTS FOR (c:Collection) REQUIRE (c.name, c.tenant_id) IS UNIQUE",
            # Composite index to speed up entity lookups by (tenant, name) without toLower() overhead
            "CREATE INDEX entity_name_idx IF NOT EXISTS FOR (e:Entity) ON (e.tenant_id, e.name)",
            # The SourceFile of a source, found by its scoped key at every write of the source
            "CREATE INDEX sourcefile_key_idx IF NOT EXISTS FOR (sf:SourceFile) ON (sf.tenant_id, sf.key)",
        ]

        for constraint in constraints:
            try:
                await session.run(constraint)
            except Neo4jError as e:
                if "already exists" not in str(e):
                    log.error(f"Constraint creation failed: {e}")
                    raise e

    async def _get_index_dimensions(self, session, index_name: str) -> Optional[int]:
        """
        Returns the current `vector.dimensions` of an existing Neo4j vector index,
        or None if the index does not exist yet.

        Uses SHOW INDEXES (Neo4j 5.x) and filters in Python to avoid
        parameter-support limitations in SHOW commands.
        """
        result = await session.run("SHOW INDEXES YIELD name, type, options WHERE type = 'VECTOR'")
        records = await result.data()
        for record in records:
            if record.get("name") == index_name:
                index_config = (record.get("options") or {}).get("indexConfig", {})
                dims = index_config.get("vector.dimensions")
                if dims is not None:
                    return int(dims)
        return None

    async def _get_collection_embedder_config(
        self, session, collection_name: str
    ) -> Optional[Tuple[str, int]]:
        """
        Returns the (embedder_name, embedder_size) stored on a Collection node,
        or None if the collection does not exist or was created before this field
        was introduced.
        """
        # Avoid IS NOT NULL filters on properties that may not yet exist in the
        # database schema — Neo4j 5.x emits GQL warning 01N52 in that case.
        # Instead, fetch the raw values and perform the null check in Python.
        query = """
        MATCH (c:Collection {name: $name, tenant_id: $tenant_id})
        RETURN c.embedder_name AS embedder_name, c.embedder_size AS embedder_size
        """
        result = await session.run(query, name=collection_name, tenant_id=self.agent_id)
        record = await result.single()
        if record and record["embedder_name"] is not None and record["embedder_size"] is not None:
            return record["embedder_name"], int(record["embedder_size"])
        return None

    async def _drop_vector_indexes_in_session(self, session, names: Dict[str, str] | None = None) -> None:
        """Drops the given per-agent versioned vector indexes so they can be
        recreated with the new embedder dimensions.

        Only the explicitly provided agent-scoped names are dropped; legacy
        global/unversioned indexes are never touched by a per-agent path.
        """
        if not names:
            return
        for index_name in [names["index"], names["entity_index"]]:
            try:
                # noinspection SqlNoDataSourceInspection
                await session.run(f"DROP INDEX {index_name} IF EXISTS")
                log.info(f"[GraphRAG] Dropped vector index: {index_name}")
            except Exception as e:
                log.error(f"[GraphRAG] Failed to drop index {index_name}: {e}")

    async def _drop_tenant_data_in_session(self, session) -> None:
        """
        Deletes all Document and Collection nodes belonging to this tenant.
        Orphaned Entity nodes (no remaining MENTIONS) are pruned as well.
        Orphaned SourceFile nodes (no remaining PART_OF) are pruned as well.

        Entity nodes may have RELATED_TO edges, so DETACH DELETE is used
        to avoid relationship-constraint errors from Neo4j.

        Called when an embedder change is detected — all existing embeddings
        are stale and must be discarded before the indexes are rebuilt.

        Every bulk DELETE runs in batched server-side transactions
        (``CALL (...) { ... } IN TRANSACTIONS OF 5000 ROWS``, the same pattern
        as ``wipe_tenant_graph``): a large tenant exceeds the transaction memory
        of Neo4j in a single one. ``session`` MUST be an auto-commit session
        (``_get_session()``): ``IN TRANSACTIONS`` cannot be nested inside an
        explicit transaction (``execute_write``).
        """
        statements = [
            "MATCH (c:Collection {tenant_id: $tenant_id})<-[:BELONGS_TO]-(d:Document) "
            "CALL (d) { DETACH DELETE d } IN TRANSACTIONS OF 5000 ROWS",
            "MATCH (c:Collection {tenant_id: $tenant_id}) "
            "CALL (c) { DETACH DELETE c } IN TRANSACTIONS OF 5000 ROWS",
            "MATCH (e:Entity {tenant_id: $tenant_id}) WHERE NOT (e)<-[:MENTIONS]-() "
            "CALL (e) { DETACH DELETE e } IN TRANSACTIONS OF 5000 ROWS",
            "MATCH (sf:SourceFile {tenant_id: $tenant_id}) WHERE NOT (sf)<-[:PART_OF]-() "
            "CALL (sf) { DETACH DELETE sf } IN TRANSACTIONS OF 5000 ROWS",
        ]
        for statement in statements:
            await (
                await session.run(cast(LiteralString, statement), tenant_id=self.agent_id)
            ).consume()
        log.info(f"[GraphRAG] Tenant data wiped for agent_id={self.agent_id}")

    async def _ensure_vector_index_in_session(self, session, index_name: str, embedding_prop: str, vector_dimensions: int, node_label: str = "Document") -> None:
        """Creates a single per-agent vector index at the given name.

        Scoped to one agent index, used by the shadow-build phase of
        ``reembed_tenant`` and by boot/lazy alignment to create
        ``{document_vector_index}_{token}_{gen}`` on
        ``embedding_{token}_{gen}`` (Document) or
        ``{entity_vector_index}_{token}_{gen}`` on
        ``entity_embedding_{token}_{gen}`` (Entity).

        An existing index of the same name with different dimensions is dropped
        and recreated; a dimension mismatch is never silently swallowed.
        """
        existing_dims = await self._get_index_dimensions(session, index_name)
        if existing_dims is not None and existing_dims != vector_dimensions:
            log.warning(
                f"[GraphRAG] Vector index {index_name} has {existing_dims} dims "
                f"but expected {vector_dimensions}; dropping and recreating it"
            )
            await session.run(cast(LiteralString, f"DROP INDEX {index_name} IF EXISTS"))
        query = f"""
        CREATE VECTOR INDEX {index_name} IF NOT EXISTS
        FOR (n:{node_label}) ON n.{embedding_prop}
        OPTIONS {{
            indexConfig: {{
                `vector.dimensions`: {vector_dimensions},
                `vector.similarity_function`: 'cosine',
                `vector.hnsw.ef_construction`: 200,
                `vector.hnsw.m`: 16
            }}
        }}
        """
        try:
            await session.run(query)
            log.info(f"{node_label} vector index ensured: {index_name}")
        except Exception as e:
            if "already exists" not in str(e):
                log.error(f"{node_label} index creation warning: {e}")
                raise e
            existing_dims = await self._get_index_dimensions(session, index_name)
            if existing_dims is not None and existing_dims != vector_dimensions:
                raise RuntimeError(
                    f"{node_label} index {index_name} exists with dimensions "
                    f"{existing_dims}, expected {vector_dimensions}"
                ) from e

    @tenant_write_locked("_create_similarity_relationships_for_gen")
    async def _create_similarity_relationships_for_gen(
        self,
        point_id: str,
        vector: List[float],
        collection_name: str,
        gen: str,
        tenant_id: str,
    ) -> None:
        """Mirror of ``_create_similarity_relationships`` against an explicit
        generation (used by the shadow-build phase of ``reembed_tenant``).

        Queries the per-agent ``{gen}`` vector index and writes
        ``SIMILAR_TO_{token}_{gen}`` edges via plain ``session.run`` — no
        transactions, exactly like the decorated write path.
        """
        if not self._is_valid_vector(vector):
            return
        try:
            similar = await self._run_cached(
                "find_similar",
                gen,
                {
                    "collection_name": collection_name,
                    "tenant_id": tenant_id,
                    "vector": vector,
                    "point_id": point_id,
                    "threshold": self._vector_similarity_threshold,
                },
                tenant_id=tenant_id,
            )
            if not similar:
                return
            similar.sort(key=lambda s: s["id"])

            async def _write_similar():
                async with self._neo4j_write_semaphore:
                    async with self._get_session() as session:
                        await session.run(
                            cast(
                                LiteralString,
                                self._compile_query("create_similar_rel", gen, tenant_id),
                            ),
                            similar=similar,
                            point_id=point_id,
                        )

            await with_transient_retry(
                _write_similar, operation="create similarity relationships"
            )
        except Exception as e:
            log.error(f"Failed to create similarity relationships: {e}")
            raise

    @tenant_write_locked("gc generation")
    async def _gc_generation(self, tenant_id: str, gen: str) -> None:
        """Drop the old generation's per-agent index, SIMILAR_TO edges and embedding property.

        Runs AFTER the epoch flip so no worker is stranded on a deleted set.
        Every statement is tenant-filtered and the index names are agent-scoped,
        so other agents' graphs and indexes are never touched. The agent's old
        index is dropped unconditionally: it carries the same tenant token and
        generation and cannot collide with another agent.

        The bulk DELETE/REMOVE statements run in batched server-side
        transactions (``CALL (...) { ... } IN TRANSACTIONS OF 5000 ROWS``, the
        same pattern as ``wipe_tenant_graph``): a large tenant exceeds the
        transaction memory of Neo4j in a single one.
        """
        names = self._versioned_names(gen, tenant_id)
        async with self._get_session() as session:
            await (
                await session.run(cast(LiteralString, f"DROP INDEX {names['index']} IF EXISTS"))
            ).consume()
            await (
                await session.run(cast(LiteralString, f"DROP INDEX {names['entity_index']} IF EXISTS"))
            ).consume()
            # Delete the old SIMILAR_TO edges (both endpoints tenant-filtered).
            await (
                await session.run(
                    cast(
                        LiteralString,
                        f"""
                        MATCH (a:Document {{tenant_id: $tenant_id}})-[r:{names['relation']}]-(b:Document {{tenant_id: $tenant_id}})
                        CALL (r) {{ DELETE r }} IN TRANSACTIONS OF 5000 ROWS
                        """,
                    ),
                    tenant_id=tenant_id,
                )
            ).consume()
            # Remove the old embedding property from every tenant Document.
            await (
                await session.run(
                    cast(
                        LiteralString,
                        f"""
                        MATCH (d:Document {{tenant_id: $tenant_id}})
                        CALL (d) {{ REMOVE d.{names['embedding_prop']} }} IN TRANSACTIONS OF 5000 ROWS
                        """,
                    ),
                    tenant_id=tenant_id,
                )
            ).consume()
            # Remove the old entity embedding property from every tenant Entity.
            await (
                await session.run(
                    cast(
                        LiteralString,
                        f"""
                        MATCH (e:Entity {{tenant_id: $tenant_id}})
                        CALL (e) {{ REMOVE e.{names['entity_embedding_prop']} }} IN TRANSACTIONS OF 5000 ROWS
                        """,
                    ),
                    tenant_id=tenant_id,
                )
            ).consume()

    async def reembed_tenant(self, tenant_id: str, new_embedder) -> None:
        """Seamless shadow-swap of the tenant's embedding generation (P4, todo 12).

        Phase A (shadow): re-embed every stored Document of *tenant_id* with
        ``new_embedder`` into the NEW per-agent versioned names while the
        OLD generation stays fully intact and keeps serving reads.
        Phase B (flip): atomically set the Epoch generation token to the new
        generation (single MERGE SET).
        Phase C (GC): AFTER the flip, drop the agent's old index, delete the old
        SIMILAR_TO edges and remove the old embedding property.

        No transactions in the read paths; the shadow writes use plain
        ``session.run`` (the batch embedding write is a single UNWIND).
        Cross-worker sync is handled by the ``ensure_version`` /
        ``retry_on_generation_change`` decorators probing the Epoch token on
        their next operation — no broadcast, no canary, no ``WHERE`` guards.
        The whole swap is guarded by the Cat ``distributed_lock`` so only one
        worker performs the migration for a tenant at a time.
        """
        if new_embedder is None:
            log.warning(
                f"[GraphRAG] reembed_tenant({tenant_id}) called without an "
                "embedder; skipping the swap"
            )
            return

        if distributed_lock is not None:
            async with distributed_lock(f"graphrag_reembed:{tenant_id}"):
                await self._reembed_tenant_impl(tenant_id, new_embedder)
        else:
            # Fallback: single-process lock (documented in the module docstring).
            async with self._reembed_lock:
                await self._reembed_tenant_impl(tenant_id, new_embedder)

    async def _reembed_tenant_impl(self, tenant_id: str, new_embedder) -> None:
        """The shadow-build -> flip -> GC sequence, run under the migration lock.

        The tenant's Documents are keyset-paged (``d.id > $last_id ORDER BY d.id
        LIMIT $batch``, ``batch=point_batch_size()``); each page's contents are
        embedded in slices of at most ``embed_batch_size()`` texts and each
        slice is written under the tenant write lock (the embedder calls stay
        OUTSIDE the lock, as the lock scope requires). Similarity edges are
        created per written doc; the epoch flip and the old-generation GC run
        once at the end under the lock.
        """
        old_gen = await self._read_generation(tenant_id)
        new_gen = self._next_generation(old_gen)
        new_names = self._versioned_names(new_gen, tenant_id)
        old_names = self._versioned_names(old_gen, tenant_id)

        # ── Phase A: shadow-build the new generation ─────────────────────
        # 1. Keyset-page the tenant's stored Documents (with their collection).
        from cat.rabbit_hole import run_in_ingestion_executor

        batch_size = _point_batch_size()
        embed_size = _embed_batch_size()
        last_id: Optional[str] = None
        any_docs = False
        index_ensured = False
        entity_carried = False
        reembedded_count = 0

        while True:
            async with self._get_session() as session:
                result = await session.run(
                    cast(
                        LiteralString,
                        """
                        MATCH (d:Document {tenant_id: $tenant_id})-[:BELONGS_TO]->(c:Collection)
                        WHERE d.id IS NOT NULL AND ($last_id IS NULL OR d.id > $last_id)
                        RETURN d.id AS id, d.content AS content, c.name AS collection_name
                        ORDER BY d.id
                        LIMIT $batch
                        """,
                    ),
                    tenant_id=tenant_id,
                    last_id=last_id,
                    batch=batch_size,
                )
                docs = [
                    (record["id"], record["content"] or "", record["collection_name"])
                    async for record in result
                ]
            if not docs:
                break
            any_docs = True

            # 2. Re-embed the page's contents in slices of embed_batch_size(),
            #    on the core's ingestion lane (bulk background work, never the
            #    chats' threads). LOCK SCOPE: the embedding runs OUTSIDE the
            #    tenant write lock. The lock covers only the Neo4j writes below
            #    — holding it across the embedder call made other writers wait
            #    minutes and abort.
            for start in range(0, len(docs), embed_size):
                slice_docs = docs[start:start + embed_size]
                contents = [content for _, content, _ in slice_docs]
                vectors = await run_in_ingestion_executor(
                    new_embedder.embed_documents, contents
                )

                # 3. Write embedding_{new_gen} on the slice's Documents.
                payload = []
                valid_pairs = []
                for (doc_id, _, collection_name), vector in zip(slice_docs, vectors):
                    if self._is_valid_vector(vector):
                        payload.append({"id": doc_id, "vector": vector})
                        valid_pairs.append((doc_id, vector, collection_name))
                    else:
                        log.warning(
                            f"[GraphRAG] Skipping re-embed for {doc_id}: "
                            "zero or non-finite vector"
                        )
                reembedded_count += len(payload)

                async with acquire_tenant_write_lock(
                    self, tenant_id, "_reembed_tenant_impl"
                ):
                    if payload:
                        async with self._get_session() as session:
                            await session.run(
                                cast(
                                    LiteralString,
                                    f"""
                                    UNWIND $docs AS d
                                    MATCH (doc:Document {{id: d.id, tenant_id: $tenant_id}})
                                    SET doc.{new_names["embedding_prop"]} = d.vector
                                    """,
                                ),
                                docs=payload,
                                tenant_id=tenant_id,
                            )

                    if not index_ensured:
                        # 4. Create the new vector index at the new embedder's dimensions.
                        async with self._get_session() as session:
                            await self._ensure_vector_index_in_session(
                                session,
                                new_names["index"],
                                new_names["embedding_prop"],
                                new_embedder.size,
                            )
                        index_ensured = True

                    if not entity_carried:
                        # 4b. Entity embeddings: doc embeddings are recomputed above, but entity
                        #     embeddings are NOT recomputed on a swap — carry them forward from
                        #     the old generation into the new one (same vectors, new property),
                        #     and create the new entity vector index.
                        async with self._get_session() as session:
                            await session.run(
                                cast(
                                    LiteralString,
                                    f"""
                                    MATCH (e:Entity {{tenant_id: $tenant_id}})
                                    WHERE e.{old_names["entity_embedding_prop"]} IS NOT NULL
                                    SET e.{new_names["entity_embedding_prop"]} =
                                        e.{old_names["entity_embedding_prop"]}
                                    """,
                                ),
                                tenant_id=tenant_id,
                            )
                            await self._ensure_vector_index_in_session(
                                session,
                                new_names["entity_index"],
                                new_names["entity_embedding_prop"],
                                new_embedder.size,
                                node_label="Entity",
                            )
                        entity_carried = True

                    # 5. Recompute SIMILAR_TO_{new_gen} from the new vectors (mirrors
                    #    _create_similarity_relationships against the new index/relation).
                    for doc_id, vector, collection_name in valid_pairs:
                        await self._create_similarity_relationships_for_gen(
                            doc_id, vector, collection_name, new_gen, tenant_id
                        )

            if len(docs) < batch_size:
                break
            last_id = docs[-1][0]

        if not any_docs:
            # Nothing to re-embed — still flip + GC so the schema stays
            # consistent for the tenant. LOCK SCOPE: only these Neo4j writes
            # run under the tenant write lock.
            async with acquire_tenant_write_lock(
                self, tenant_id, "_reembed_tenant_impl"
            ):
                await self._set_generation(tenant_id, new_gen)
                await self._gc_generation(tenant_id, old_gen)
            log.info(
                f"[GraphRAG] reembed_tenant({tenant_id}): no documents, "
                f"flipped {old_gen} -> {new_gen}"
            )
            return

        async with acquire_tenant_write_lock(self, tenant_id, "_reembed_tenant_impl"):
            # ── Phase B: flip the epoch (single atomic write) ────────────────
            await self._set_generation(tenant_id, new_gen)

            # ── Phase C: GC the old generation (flip-before-GC is mandatory) ─
            await self._gc_generation(tenant_id, old_gen)

        log.info(
            f"[GraphRAG] Seamless re-embed swap for tenant_id={tenant_id}: "
            f"{old_gen} -> {new_gen} ({reembedded_count} documents re-embedded)"
        )

    async def initialize(self, embedder_name: str, embedder_size: int):
        await self._connect()

        gen = await self._read_generation()
        names = self._versioned_names(gen, self.agent_id)
        if gen != self._generation:
            self._rebuild_for_generation(gen, self.agent_id)

        # Phase 1 — constraints + embedder-change detection. LOCK SCOPE: the
        # tenant write lock covers ONLY Neo4j work. The shadow re-embed in
        # phase 2 runs OUTSIDE it (the embedder call takes minutes and must
        # never hold the tenant write lock).
        async with acquire_tenant_write_lock(self, None, "initialize graph schema"):
            async with self._get_session() as session:
                # Constraints are always idempotent — create them first.
                await self._ensure_constraints_in_session(session)

                # ── Detect embedder change ────────────────────────────────
                # 1. Dimension mismatch on THIS agent's current-generation
                #    index → the HNSW index must be dropped and recreated.
                index_dims = await self._get_index_dimensions(session, names["index"])
                index_needs_rebuild = index_dims is not None and index_dims != embedder_size

                # 2. Same dimension but different model → embeddings are in a
                #    different vector space; stale data must be discarded too.
                name_mismatch = False
                if not index_needs_rebuild:
                    for collection_name in self._collection_names:
                        stored = await self._get_collection_embedder_config(
                            session, collection_name
                        )
                        if stored is not None:
                            stored_name, stored_size = stored
                            if stored_name != embedder_name or stored_size != embedder_size:
                                name_mismatch = True
                                break

        # Phase 2 — shadow-swap re-embed. OUTSIDE the tenant write lock.
        if index_needs_rebuild or name_mismatch:
            log.warning(
                f"[GraphRAG] Embedder change detected "
                f"(index_dims={index_dims} → {embedder_size}, "
                f"name_mismatch={name_mismatch}). "
                "Running seamless shadow-swap re-embed."
            )
            if self.save_memory_snapshots:
                for collection_name in self._collection_names:
                    await self.save_dump(collection_name)

            # Seamless swap: shadow-build the new per-agent generation, flip
            # the Epoch token, then GC the old set. No downtime — the old
            # generation keeps serving reads until the flip, and no worker is
            # stranded because GC runs after.
            if self._embedder is not None:
                await self.reembed_tenant(self.agent_id, self._embedder)
            else:
                log.warning(
                    "[GraphRAG] Embedder change detected but no embedder "
                    "injected; skipping the seamless re-embed swap."
                )

        # Phase 3 — schema writes. Under the tenant write lock.
        async with acquire_tenant_write_lock(self, None, "initialize graph schema"):
            async with self._get_session() as session:
                # Always ensure indexes exist with the correct dimensions (per-agent
                # versioned schema): the read paths query the CURRENT generation's
                # agent-scoped vector indexes on its agent-scoped embedding
                # properties. No legacy unversioned index is created or dropped,
                # and old global/unversioned data is left untouched.
                gen = await self._read_generation()
                if gen != self._generation or not self._names:
                    self._rebuild_for_generation(gen, self.agent_id)
                names = self._names

                # Neo4j vector indexes are immutable: `CREATE ... IF NOT EXISTS`
                # is a silent NO-OP when the index already exists at an OLD
                # dimensionality. Repair THIS agent's indexes synchronously HERE
                # at boot — before any ingestion worker can race ahead.
                # — Document index
                v_index_dims = await self._get_index_dimensions(session, names["index"])
                if v_index_dims is not None and v_index_dims != embedder_size:
                    log.warning(
                        f"[GraphRAG] Versioned index {names['index']} has "
                        f"{v_index_dims} dims but embedder is {embedder_size}; "
                        "dropping and recreating it at boot (vectors already "
                        "correct, no re-embed needed)."
                    )
                    await session.run(
                        cast(LiteralString, f"DROP INDEX {names['index']} IF EXISTS")
                    )
                await self._ensure_vector_index_in_session(
                    session, names["index"], names["embedding_prop"], embedder_size
                )
                # — Entity index (same per-agent generation scheme)
                ev_index_dims = await self._get_index_dimensions(session, names["entity_index"])
                if ev_index_dims is not None and ev_index_dims != embedder_size:
                    log.warning(
                        f"[GraphRAG] Versioned index {names['entity_index']} has "
                        f"{ev_index_dims} dims but embedder is {embedder_size}; "
                        "dropping and recreating it at boot (vectors already "
                        "correct, no re-embed needed)."
                    )
                    await session.run(
                        cast(LiteralString, f"DROP INDEX {names['entity_index']} IF EXISTS")
                    )
                await self._ensure_vector_index_in_session(
                    session, names["entity_index"], names["entity_embedding_prop"], embedder_size, node_label="Entity"
                )

            # Create / update collections — always store current embedder metadata.
            async with self._get_session() as session:
                for collection_name in self._collection_names:
                    await self._ensure_collection_exists_in_session(
                        session, collection_name, embedder_name, embedder_size
                    )

        log.info(
            f"Advanced GraphRAG initialized "
            f"(embedder={embedder_name}, dims={embedder_size})"
        )

    # NOTE: the boot-time repair in initialize() (per-agent index dims vs
    # embedder_size) covers the dimension-mismatch case this lazy path was
    # originally built for. It is kept as the runtime safety net for an
    # embedder change (shadow re-embed), using the agent's own schema names.
    async def _align_embedder_lazy(self) -> None:
        """Align the versioned schema with the current embedder, once per handler.

        The core bootstraps the handler and calls ``initialize()`` BEFORE the
        plugin hooks inject ``self._embedder``, so any embedder-change detection
        inside ``initialize()`` cannot run a shadow re-embed (it would skip with
        "no embedder injected"). This method is invoked from the plugin hooks
        (first recall / first ingestion) when the embedder IS available, and it
        is idempotent: it runs at most once per handler instance.

        Two distinct misalignments are repaired:

        - *Index dimension mismatch only* (vectors already at the right size,
          but the versioned HNSW index was created at an older dimensionality —
          Neo4j vector indexes are immutable, so `IF NOT EXISTS` is a silent
          no-op): drop the stale versioned index and recreate it at
          ``embedder.size``. No re-embed is needed because the vectors are
          already correct.

        - *Embedder name/size mismatch* (the collections were embedded with a
          different model, so even right-dimensioned vectors live in the wrong
          vector space): run the seamless shadow-swap ``reembed_tenant``, which
          builds the new per-agent generation names first, then flips the Epoch
          token so readers atomically move from the old to the new set.
        """
        embedder = self._embedder
        if embedder is None or not getattr(self, "agent_id", None):
            # Nothing to align against; the build/read paths will lazily ensure
            # the index exists at initialize()-time defaults.
            return

        async with self._alignment_lock:
            if self._alignment_done:
                return
            try:
                gen = await self._read_generation(self.agent_id)
                if gen != self._generation or not self._names:
                    self._rebuild_for_generation(gen, self.agent_id)
                names = self._names

                async with self._get_session() as session:
                    # 1) Per-agent index presence/dimension check (the current
                    #    generation's index is what read paths actually use).
                    index_dims = await self._get_index_dimensions(session, names["index"])
                    entity_index_dims = await self._get_index_dimensions(
                        session, names["entity_index"]
                    )
                    # 2) Embedder metadata stored on the tenant's collections.
                    name_mismatch = False
                    for collection_name in self._collection_names:
                        stored = await self._get_collection_embedder_config(
                            session, collection_name
                        )
                        if stored is not None:
                            stored_name, stored_size = stored
                            if stored_name != embedder.name or stored_size != embedder.size:
                                name_mismatch = True
                                break

                doc_wrong_dims = index_dims is not None and index_dims != embedder.size
                entity_wrong_dims = (
                    entity_index_dims is not None
                    and entity_index_dims != embedder.size
                )
                if (
                    index_dims is None
                    or doc_wrong_dims
                    or entity_index_dims is None
                    or entity_wrong_dims
                ):
                    log.warning(
                        f"[GraphRAG] Versioned index alignment for {self.agent_id}: "
                        f"document={index_dims or 'missing'} dims, "
                        f"entity={entity_index_dims or 'missing'} dims, "
                        f"embedder={embedder.size}; ensuring the indexes exist "
                        "and match the embedder (vectors already correct)."
                    )
                    # LOCK SCOPE: only the Neo4j index rewrite is locked.
                    async with acquire_tenant_write_lock(
                        self, None, "_align_embedder_lazy"
                    ):
                        async with self._get_session() as session:
                            if doc_wrong_dims:
                                await session.run(
                                    cast(LiteralString, f"DROP INDEX {names['index']} IF EXISTS")
                                )
                            await self._ensure_vector_index_in_session(
                                session, names["index"], names["embedding_prop"], embedder.size
                            )
                            if entity_wrong_dims:
                                await session.run(
                                    cast(LiteralString, f"DROP INDEX {names['entity_index']} IF EXISTS")
                                )
                            await self._ensure_vector_index_in_session(
                                session,
                                names["entity_index"],
                                names["entity_embedding_prop"],
                                embedder.size,
                                node_label="Entity",
                            )

                if name_mismatch:
                    log.warning(
                        f"[GraphRAG] Embedder change detected for tenant "
                        f"{self.agent_id} (collections stored embedder differs "
                        f"from {embedder.name} @ {embedder.size}); running "
                        "seamless shadow-swap re-embed."
                    )
                    # LOCK SCOPE: reembed_tenant embeds OUTSIDE the tenant write
                    # lock and locks only its own Neo4j writes.
                    await self.reembed_tenant(self.agent_id, embedder)

            except TenantWriteLockTimeout:
                # Lock timeout MUST surface: never swallow it into a silent
                # "alignment skipped" (the write did not proceed, and the caller
                # must see the failure so the phase can retry).
                raise
            except Exception as e:
                # Do not block the read/ingestion path on alignment failures;
                # a subsequent call will retry (the flag stays False).
                log.error(f"[GraphRAG] Lazy embedder alignment failed: {e}")
                return
            finally:
                if not self._alignment_done:
                    self._alignment_done = True

    async def close(self):
        # Cancel and clean up all pending entity tasks
        tasks = getattr(self, '_pending_entity_tasks', [])
        if tasks:
            for task in tasks:
                if not task.done():
                    task.cancel()
            # Wait for cancellations to propagate
            await asyncio.gather(*tasks, return_exceptions=True)
            tasks.clear()
        # Drop the per-source view too (same task objects, already cancelled).
        self._pending_source_tasks.clear()

        driver = getattr(self, '_driver', None)
        if driver:
            await driver.close()
            self._driver = None

    def is_db_remote(self) -> bool:
        return True

    # ========== COLLECTION METHODS ==========

    async def _ensure_collection_exists_in_session(
        self,
        session,
        collection_name: str,
        embedder_name: str | None = None,
        embedder_size: int | None = None,
    ):
        """
        Creates the Collection node if it does not exist yet.
        `embedder_name` and `embedder_size` are stored (or updated) on the node
        so that future calls to `initialize` can detect an embedder change.
        """
        query = """
        MERGE (c:Collection {name: $name, tenant_id: $tenant_id})
        ON CREATE SET
            c.created_at     = datetime(),
            c.embedder_name  = $embedder_name,
            c.embedder_size  = $embedder_size
        ON MATCH SET
            c.embedder_name  = $embedder_name,
            c.embedder_size  = $embedder_size
        RETURN c
        """
        await session.run(
            query,
            name=collection_name,
            tenant_id=self.agent_id,
            embedder_name=embedder_name,
            embedder_size=embedder_size,
        )

    @tenant_write_locked("create collection")
    async def create_collection(self, embedder_name: str, embedder_size: int, collection_name: str):
        await self._ensure_connected()

        async with self._get_session() as session:
            await self._ensure_collection_exists_in_session(
                session, collection_name, embedder_name, embedder_size
            )

    async def create_hybrid_collection(self, collection_name: str, dense_config: str, sparse_config: str):
        log.warning("Hybrid collections not supported")
        pass

    @tenant_write_locked("delete collection")
    async def delete_collection(self, collection_name: str, timeout: int | None = None):
        """
        Deletes a collection and its documents.
        Entities are deleted only if they become orphans (no remaining MENTIONS
        from documents in other collections), preserving cross-collection knowledge.
        Orphaned SourceFile nodes are pruned as well.
        """
        await self._ensure_connected()

        # Step 1: delete the collection node and all its documents.
        # DETACH DELETE removes all relationships including MENTIONS,
        # so orphan detection in Step 2 is correct.
        delete_docs_query = """
        MATCH (c:Collection {name: $name, tenant_id: $tenant_id})
        OPTIONAL MATCH (c)<-[:BELONGS_TO]-(d:Document)
        DETACH DELETE c, d
        """
        # Step 2: delete entities that are now unreferenced (no more MENTIONS
        # from any document, across all collections for this tenant, and no
        # remaining PROVENANCE edge — which also covers CONCEPT entities that
        # never carry MENTIONS edges).
        # DETACH is required because the entity may still carry other
        # relationship types (RELATED_TO, CO_OCCURS_WITH, CONCEPT_RELATION, etc.)
        # that are not captured by the MENTIONS check.
        delete_orphan_entities_query = """
        MATCH (e:Entity {tenant_id: $tenant_id})
        WHERE NOT (e)<-[:MENTIONS]-() AND NOT (e)<-[:PROVENANCE]-()
        DETACH DELETE e
        """
        # Step 3: delete orphaned SourceFile nodes with no remaining PART_OF.
        delete_orphan_sourcefiles_query = """
        MATCH (sf:SourceFile {tenant_id: $tenant_id})
        WHERE NOT (sf)<-[:PART_OF]-()
        DETACH DELETE sf
        """
        async with self._get_session() as session:
            await session.run(cast(LiteralString, delete_docs_query), name=collection_name, tenant_id=self.agent_id)
            await session.run(cast(LiteralString, delete_orphan_entities_query), tenant_id=self.agent_id)
            await session.run(cast(LiteralString, delete_orphan_sourcefiles_query), tenant_id=self.agent_id)
        log.info(f"Collection {collection_name} deleted (orphaned entities pruned)")

    async def check_collection_existence(self, collection_name: str) -> bool:
        await self._ensure_connected()

        query = """
        MATCH (c:Collection {name: $name, tenant_id: $tenant_id})
        RETURN count(c) > 0 AS exists
        """
        async with self._get_session() as session:
            result = await session.run(cast(LiteralString, query), name=collection_name, tenant_id=self.agent_id)
            record = await result.single()
            return record["exists"] if record else False

    async def get_collection_names(self) -> List[str]:
        await self._ensure_connected()

        query = """
        MATCH (c:Collection {tenant_id: $tenant_id})
        RETURN c.name AS name
        """
        async with self._get_session() as session:
            result = await session.run(cast(LiteralString, query), tenant_id=self.agent_id)
            records = await result.data()
            return [r["name"] for r in records]

    async def save_dump(self, collection_name: str, folder: str = "dormouse/"):
        log.info("Save dump not implemented, use neo4j-admin dump")
        pass

    # ========== POINT METHODS ==========

    @tenant_write_locked("add point to tenant")
    async def add_point_to_tenant(
        self,
        collection_name: str,
        content: str,
        vector: Iterable,
        metadata: Dict = None,
        id_point: str | None = None,
        skip_graph: bool = False,
        point_index: int | None = None,
        route: Optional[str] = None,
        **kwargs,
    ) -> PointStruct | None:
        """
        Adds a document:
        - Creates a Document node with embedding
        - Starts the similarity edges in the background for a point without a source (``_ROUTE_SIMILARITY``); the
          ingestion route (``_ROUTE_PHASE``) starts no per-point task: the spaCy phase extracts the source page by
          page and creates its similarity edges. Outside an ingestion the work goes to the graph phases (resume) or
          to a job (see ``_graph_routes``). ``skip_graph`` is kept for backward compatibility (the legacy staging
          pass no longer starts extraction tasks).
        """
        await self._ensure_connected()
        routes = None
        if route is None:
            routes = await self._graph_routes(collection_name, [metadata or {}])
            route = routes[_route_key(metadata or {})]
        # The ingestion route (``_ROUTE_PHASE``) no longer spawns per-point tasks: the spaCy phase extracts the
        # source page by page and creates its similarity edges. Outside an ingestion the work goes to the graph
        # phases (resume) or to a job, which both rebuild the extraction AND the similarity edges: tasks here would
        # die with the request's handler, unjoined. A point without a source keeps its similarity task.
        similarity = route == _ROUTE_SIMILARITY

        point_id = id_point or str(uuid.uuid4())

        # ── Guard: empty content ──────────────────────────────────────────────
        if not content or not content.strip():
            log.warning(
                f"[GraphRAG] Skipping point {point_id}: content is empty or whitespace-only. "
                "Check the document splitter / loader upstream."
            )
            return None

        vector_list = list(vector)

        # ── Guard: zero / non-finite embedding vector ─────────────────────────
        # Qdrant (and other dense stores) cannot hold a point without a valid
        # vector, so they must drop it. The Neo4j graph, instead, CAN: the
        # per-agent versioned schema keeps the embedding property OPTIONAL on
        # :Document, the
        # vector index simply ignores nodes without it, and the graph relations
        # (MENTIONS / RELATED_TO / PROVENANCE) still make the chunk reachable.
        # A failed/cold embedder (zero-vector fallback) must therefore NOT lose
        # the chunk: we store it without the embedding and let the re-embed /
        # backfill phase set the vector later.
        vector_valid = self._is_valid_vector(vector_list)
        if not vector_valid:
            self._log_zero_norm(point_id, metadata, point_index)

        row = {
            "id": point_id,
            "content": content,
            "metadata": json.dumps(_document_metadata(metadata)),
            "vector": vector_list,
            "vector_valid": vector_valid,
            "metadata_dict": metadata,
            "route": route,
            "point_index": point_index,
        }
        created = await self._write_document_rows(collection_name, [row])
        if not created:
            return None

        # Create SIMILAR_TO relationships in the background (tracked for clean shutdown)
        # Only when the vector is valid: a zero/non-finite vector would produce
        # meaningless (or failing) vector-similarity edges.
        if vector_valid and similarity:
            self._spawn_similarity_task(point_id, vector_list, collection_name, metadata)

        # Clean up completed tasks in the FLAT view only (close() bookkeeping).
        # The per-source view is deliberately NOT pruned here: the spaCy phase
        # is what consumes those tasks and gathers their results into the single
        # per-source write, so dropping a FINISHED task at this point would
        # silently lose that chunk's entities/relations. A source's list is
        # released when its phase takes it (pop), at close(), or when the source
        # is explicitly deleted/purged (``_drop_source_tasks``).
        self._pending_entity_tasks = [t for t in self._pending_entity_tasks if not t.done()]

        if routes is not None:
            await self._after_outside_writes(collection_name, routes)

        return PointStruct(
            id=point_id,
            payload={
                "id": point_id,
                "page_content": content,
                "metadata": metadata,
                "tenant_id": self.agent_id,
            },
            vector=vector_list,
        )

    def _log_zero_norm(self, point_id: str, metadata: Optional[Dict], point_index: Optional[int]) -> None:
        """Count and log a point stored without embedding (zero/non-finite vector)."""
        source = (metadata or {}).get("source")
        self._zero_norm_dropped = getattr(self, "_zero_norm_dropped", 0) + 1
        log.warning(
            f"[GraphRAG] Storing point {point_id} WITHOUT embedding: "
            "embedding vector has zero or non-finite L2-norm. "
            f"source={source!r} chunk_index={point_index} "
            f"zero_norm_dropped={self._zero_norm_dropped}. The embedder may "
            "have returned a fallback zero tensor (e.g. empty input, cold-start "
            "failure, or unreachable model). The chunk is kept (graph relations "
            "still find it) and the embedding can be backfilled later."
        )

    def _spawn_similarity_task(
        self, point_id: str, vector_list: List[float], collection_name: str, metadata: Optional[Dict]
    ) -> None:
        """Start the background similarity task of a point written outside an ingestion (``_ROUTE_SIMILARITY``)."""
        sim_task = asyncio.create_task(
            detached_write_task(
                self._create_similarity_relationships(point_id, vector_list, collection_name)
            ),
            name=f"{_SIMILARITY_TASK_PREFIX}{point_id}",
        )
        self._pending_entity_tasks.append(sim_task)
        self._track_source_task(metadata, sim_task)

    async def _write_document_rows(
        self, collection_name: str, rows: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Write a slice of Document rows with UNWIND (CREATE + conditional embedding SET).

        Each row carries ``id``, ``content``, ``metadata`` (JSON string), ``vector`` and ``vector_valid``. Returns the
        rows whose Document was created (the collection exists), in input order; a missing collection logs the same
        warning per point and excludes it (no embedding, no task, no similarity).
        """
        if not rows:
            return []
        gen = await self._read_generation()
        if gen != self._generation:
            self._rebuild_for_generation(gen)
        embedding_prop = self._names["embedding_prop"]

        create_query = """
        UNWIND $rows AS row
        MATCH (c:Collection {name: $collection_name, tenant_id: $tenant_id})
        CREATE (d:Document {
            id: row.id,
            content: row.content,
            metadata: row.metadata,
            tenant_id: $tenant_id,
            created_at: datetime()
        })
        CREATE (d)-[:BELONGS_TO]->(c)
        RETURN row.id AS id
        """
        async with self._get_session() as session:
            result = await session.run(
                cast(LiteralString, create_query),
                collection_name=collection_name,
                tenant_id=self.agent_id,
                rows=[
                    {"id": row["id"], "content": row["content"], "metadata": row["metadata"]}
                    for row in rows
                ],
            )
            # Consuming the result surfaces any server-side error immediately
            # (otherwise the async driver silently discards it on session close).
            records = await _result_rows(result)
        created_ids = {record["id"] for record in records if record.get("id") is not None}
        created = [row for row in rows if row["id"] in created_ids]
        for row in rows:
            if row["id"] not in created_ids:
                log.warning(
                    f"[GraphRAG] Document {row['id']} was NOT created: "
                    f"collection '{collection_name}' not found for tenant '{self.agent_id}'. "
                    "Make sure initialize() was called before ingesting documents."
                )
        if not created:
            return []
        # Set the embedding only when valid — a second, conditional write keeps
        # the CREATE simple and makes the "no embedding" state explicit.
        valid = [row for row in created if row["vector_valid"]]
        if valid:
            async with self._get_session() as session:
                await session.run(
                    cast(
                        LiteralString,
                        f"""
                        UNWIND $rows AS row
                        MATCH (d:Document {{id: row.id, tenant_id: $tenant_id}})
                        SET d.{embedding_prop} = row.embedding
                        """,
                    ),
                    tenant_id=self.agent_id,
                    rows=[{"id": row["id"], "embedding": row["vector"]} for row in valid],
                )
        return created

    # ========== GRAPH PHASES (phases.py) ==========

    @staticmethod
    def _source_key(source: Optional[str], chat_id: Optional[str] = None) -> Tuple[str, Optional[str]]:
        """The key of a source's tasks: its name and its chat (``None`` for the knowledge base). A file with the
        same name in the knowledge base and in a chat are two sources."""
        return source, (str(chat_id) if chat_id else None)

    def _track_source_task(self, metadata: Optional[Dict], task: asyncio.Task) -> None:
        """Record a background task under the source (and chat) of the point that spawned it.

        The same task stays in the flat ``_pending_entity_tasks`` list (so ``close()`` still drains it); this dict is
        the per-source view the spaCy phase uses to join ONLY one source's work. Tasks stay here until the phase takes
        them (pop), including the FINISHED ones: their result is the graph payload, kept until the batch write.
        """
        source = (metadata or {}).get("source")
        if source:
            key = self._source_key(source, (metadata or {}).get("chat_id"))
            self._pending_source_tasks.setdefault(key, []).append(task)

    def _drop_source_tasks(self, source: Optional[str], chat_id: Optional[str] = None) -> None:
        """Forget a source's tracked tasks because its graph is being deleted.

        Only the explicit delete/purge paths call this: their results are irrelevant once the source's artifacts are
        gone. The tasks themselves stay in the flat list so ``close()`` still cancels the running ones; completed ones
        are pruned there. Together with ``close()`` (whole-dict clear) and the spaCy phase (pop) this keeps the dict
        from growing without bound in a long-lived process.
        """
        if source:
            self._pending_source_tasks.pop(self._source_key(source, chat_id), None)

    async def _discard_source_tasks(self, source: Optional[str], chat_id: Optional[str] = None) -> None:
        """Cancel and forget a source's pending graph tasks (its graph is being cloned, not extracted)."""
        if not source:
            return
        tasks = self._pending_source_tasks.pop(self._source_key(source, chat_id), [])
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            self._pending_entity_tasks = [t for t in self._pending_entity_tasks if t not in tasks]
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _gather_source_tasks(
        self, source: str, tasks: List[asyncio.Task], point_ids: Optional[set] = None
    ) -> Optional[Dict[str, List[Dict]]]:
        """Join one source's background tasks and accumulate the extraction batch of its points ``point_ids``.

        The tasks may include the extraction of points the source no longer has (replaced by a new upload since they
        were stored, e.g. points written outside an ingestion and then uploaded again): their product is stale and
        left out. Returns ``{"entities", "mentions", "relations"}`` when every point of ``point_ids`` has its
        extraction, ``None`` otherwise (a failed, cancelled or missing chunk: the caller re-extracts the source). A
        failed similarity task loses no extraction product: the phase recreates the similarity edges anyway. Failures
        are logged. Without ``point_ids`` the tasks are only joined.
        """
        self._pending_entity_tasks = [t for t in self._pending_entity_tasks if t not in tasks]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        batch: Dict[str, List[Dict]] = {"entities": [], "mentions": [], "relations": []}
        extracted: set = set()
        complete = True
        for task, r in zip(tasks, results):
            get_name = getattr(task, "get_name", None)
            name = str(get_name()) if callable(get_name) else ""
            if name.startswith(_SIMILARITY_TASK_PREFIX):
                if isinstance(r, BaseException):
                    log.error(f"[GraphRAG] Similarity task for source '{source}' failed: {r!r}")
                continue
            point_id = name[len(_EXTRACTION_TASK_PREFIX):] if name.startswith(_EXTRACTION_TASK_PREFIX) else None
            if point_ids is not None and point_id is not None and point_id not in point_ids:
                continue  # a point the source no longer has
            # BaseException: a cancelled task yields CancelledError, which is
            # not an Exception but still loses that chunk's result.
            if isinstance(r, BaseException):
                log.error(f"[GraphRAG] Extraction task for source '{source}' failed: {r!r}")
                complete = False
                continue
            extracted.add(point_id)
            if isinstance(r, dict) and "entities" in r:
                for key in batch:
                    batch[key].extend(r.get(key) or [])
        if point_ids is not None and not point_ids <= extracted:
            complete = False
        return batch if complete else None

    async def get_source_points(
        self, collection_name: str, source: str, chat_id: Optional[str] = None
    ) -> List[Record]:
        """Every stored point of ONE source (with its vector): in ``collection_name``, of the chat ``chat_id`` when
        given."""
        metadata = {"source": source} | ({"chat_id": chat_id} if chat_id else {})
        points, _ = await self.get_all_tenant_points(collection_name, metadata=metadata, with_vectors=True)
        return points

    async def iter_source_points(
        self,
        collection_name: str,
        source: str,
        chat_id: Optional[str] = None,
        with_vectors: bool = True,
        page_size: Optional[int] = None,
    ):
        """Yield the stored points of ONE source page by page (finite limit, never ``limit=None``).

        Each page is read with ``limit=page_size or point_batch_size()`` and the next offset until
        ``next_offset is None``; the caller releases a page before pulling the next one.
        """
        metadata = {"source": source} | ({"chat_id": chat_id} if chat_id else {})
        limit = page_size or _point_batch_size()
        offset: Optional[str] = None
        while True:
            page, next_offset = await self.get_all_tenant_points(
                collection_name,
                limit=limit,
                offset=offset,
                metadata=metadata,
                with_vectors=with_vectors,
            )
            if page:
                yield page
            if next_offset is None:
                return
            offset = next_offset

    @staticmethod
    async def _collect_document_ids(pages) -> List[str]:
        """All document ids of an async page iterator (bounded metadata-only pages, ids only)."""
        ids: List[str] = []
        try:
            async for page in pages:
                ids.extend(str(p.id) for p in page if getattr(p, "id", None))
                del page
        finally:
            aclose = getattr(pages, "aclose", None)
            if callable(aclose):
                await aclose()
        return ids

    def _extraction_text_budget_chars(self) -> int:
        """Total selector character budget: ``concept_extraction_batch_chars * concept_extraction_max_batches``.

        Settings-driven (no hardcoded 12k): the selector's default ``max_chars`` and the
        batch planner's nominal total budget both derive from the per-agent GraphRAG settings.
        """
        batch_chars = int(self._concept_extraction_batch_chars)
        max_batches = int(self._concept_extraction_max_batches)
        return max(1, batch_chars) * max(1, max_batches)

    async def _select_text_prefix_from_pages(
        self,
        pages_factory,
        max_chars: Optional[int] = None,
        source: Optional[str] = None,
    ) -> List[PointStruct]:
        """Two-pass paged selector over an async page factory.

        The exact selection/order/cutoff of ``select_source_text_prefix``: pass 1 keeps only
        ``(order_key, arrival_index, point_id, content_len)`` per eligible point and selects the
        ordered ids until the accumulated content length exceeds ``max_chars`` (the crossing chunk
        is included, then selection stops); pass 2 collects ``page_content`` + metadata only for
        the selected ids, stopping once all were found. ``pages_factory()`` returns a fresh async
        iterator of point pages for each pass. ``max_chars=None`` uses the settings-driven budget
        ``concept_extraction_batch_chars * concept_extraction_max_batches``; an explicit value
        still overrides it. When selection stops at ``max_chars`` while eligible entries remain, a
        warning reports the source (when available), selected/total points and chars.
        """
        if max_chars is None:
            max_chars = self._extraction_text_budget_chars()
        entries: List[Tuple[Tuple[bool, Any], int, Any, int]] = []
        arrival = 0
        async for page in pages_factory():
            for point in page:
                content, metadata = self._point_content_and_metadata(point)
                if self._is_extraction_text_point(content, metadata):
                    position = metadata.get("start_index")
                    if position is None:
                        position = metadata.get("chunk_index")
                    order_key = (position is None, position if position is not None else 0)
                    entries.append(
                        (order_key, arrival, getattr(point, "id", None), len(content))
                    )
                arrival += 1
            del page

        entries.sort(key=lambda item: (item[0], item[1]))
        selected: List[Tuple[Any, int]] = []
        total_len = 0
        capped = False
        for position, (_order_key, arrival_index, point_id, content_len) in enumerate(entries):
            selected.append((point_id, arrival_index))
            total_len += content_len
            if total_len > max_chars:
                capped = position + 1 < len(entries)
                break

        if capped:
            total_chars = sum(item[3] for item in entries)
            log.warning(
                f"[GraphRAG] Extraction text selection for '{source or 'unknown'}' "
                f"capped at {max_chars} char(s): selected {len(selected)}/{len(entries)} "
                f"point(s), {total_len}/{total_chars} char(s)"
            )

        if not selected:
            return []

        # Pass 2: collect content + metadata only for the selected ids.
        remaining = {
            (str(point_id) if point_id is not None else ("arrival", arrival_index)): index
            for index, (point_id, arrival_index) in enumerate(selected)
        }
        collected: List[Optional[Tuple[Any, str, Dict[str, Any]]]] = [None] * len(selected)
        arrival = 0
        pages = pages_factory()
        try:
            async for page in pages:
                for point in page:
                    point_id = getattr(point, "id", None)
                    key = str(point_id) if point_id is not None else ("arrival", arrival)
                    arrival += 1
                    index = remaining.pop(key, None)
                    if index is None:
                        continue
                    content, metadata = self._point_content_and_metadata(point)
                    collected[index] = (point_id, content, metadata)
                del page
                if not remaining:
                    break
        finally:
            await pages.aclose()

        return [
            PointStruct(
                id=point_id,
                payload={"id": point_id, "page_content": content, "metadata": metadata},
                vector=[],
            )
            for item in collected
            if item is not None
            for point_id, content, metadata in (item,)
        ]

    async def select_source_text_prefix(
        self,
        collection_name: str,
        source: str,
        chat_id: Optional[str] = None,
        max_chars: Optional[int] = None,
    ) -> List[PointStruct]:
        """The ordered prefix of a source's stored points that feeds the LLM concept extraction.

        Two-pass paged selector (no vectors, no all-source content in RAM):

        1. pass 1 pages ``iter_source_points(..., with_vectors=False)`` and applies the exact
           content+metadata filters of ``_select_extraction_text_points`` per point, keeping only
           ``(order_key, arrival_index, point_id, content_len)`` for each eligible point (the page
           content is released with the page); it sorts with the same ordering (``start_index``
           else ``chunk_index``, unpositioned after positioned, arrival tie-break) and selects the
           ordered ids until the accumulated content length exceeds ``max_chars`` (the crossing
           chunk is included, then selection stops — the same cutoff as the previous all-at-once
           loop);
        2. pass 2 pages the source again and collects ``page_content`` + metadata only for the
           selected ids, stopping once all were found.

        ``max_chars=None`` uses the settings-driven budget
        ``concept_extraction_batch_chars * concept_extraction_max_batches``; an explicit value
        still overrides it. Returns lightweight ``PointStruct``s (``vector=[]``, payload ``{id,
        page_content, metadata}``) in the selected order.
        """
        return await self._select_text_prefix_from_pages(
            lambda: self.iter_source_points(collection_name, source, chat_id, with_vectors=False),
            max_chars,
            source=source,
        )

    async def _sourceless_chat_ids(self, collection_name: str) -> List[Optional[str]]:
        """The distinct chat ids of the collection's documents that carry no source metadata.

        Keyset-paged (``d.id > $last_id ORDER BY d.id LIMIT $batch``) so a tenant with many
        sourceless documents is never loaded at once; the metadata is parsed client-side and a
        document with a truthy ``source`` is skipped (tolerant of fakes that ignore the filter).
        """
        chat_ids: List[Optional[str]] = []
        seen: set = set()
        last_id: Optional[str] = None
        batch = _point_batch_size()
        while True:
            query = """
            MATCH (c:Collection {name: $collection_name, tenant_id: $tenant_id})<-[:BELONGS_TO]-(d:Document)
            WHERE d.tenant_id = $tenant_id
              AND d.id IS NOT NULL
              AND (d.metadata IS NULL
                   OR NOT (d.metadata CONTAINS '"source"')
                   OR d.metadata CONTAINS '"source": null'
                   OR d.metadata CONTAINS '"source": ""')
              AND ($last_id IS NULL OR d.id > $last_id)
            RETURN d.id AS id, d.metadata AS metadata
            ORDER BY d.id
            LIMIT $batch
            """
            async with self._get_session() as session:
                result = await session.run(
                    cast(LiteralString, query),
                    tenant_id=self.agent_id,
                    collection_name=collection_name,
                    last_id=last_id,
                    batch=batch,
                )
                rows = await _result_rows(result)
            if not rows:
                break
            for row in rows:
                meta = _stored_metadata(row.get("metadata"))
                if meta.get("source"):
                    continue
                chat_id = meta.get("chat_id")
                if chat_id not in seen:
                    seen.add(chat_id)
                    chat_ids.append(chat_id)
            if len(rows) < batch:
                break
            last_id = rows[-1]["id"]
        return chat_ids

    async def _iter_sourceless_points(
        self,
        collection_name: str,
        chat_id: Optional[str] = None,
        page_size: Optional[int] = None,
    ):
        """Yield the stored points of ``collection_name`` that carry no source metadata, page by page.

        Keyset-paged (``d.id > $last_id ORDER BY d.id LIMIT $batch``) and filtered by ``chat_id``
        (``None``: documents without a chat id); the metadata is parsed client-side and a document
        with a truthy ``source`` or another chat id is skipped (tolerant of fakes).
        """
        limit = page_size or _point_batch_size()
        last_id: Optional[str] = None
        while True:
            params: Dict[str, Any] = {
                "tenant_id": self.agent_id,
                "collection_name": collection_name,
                "last_id": last_id,
                "batch": limit,
            }
            if chat_id is not None:
                chat_clause = "AND d.metadata CONTAINS $chat_frag"
                params["chat_frag"] = f'"chat_id": {json.dumps(chat_id)}'
            else:
                chat_clause = (
                    "AND (d.metadata IS NULL OR NOT (d.metadata CONTAINS '\"chat_id\"') "
                    "OR d.metadata CONTAINS '\"chat_id\": null')"
                )
            query = f"""
            MATCH (c:Collection {{name: $collection_name, tenant_id: $tenant_id}})<-[:BELONGS_TO]-(d:Document)
            WHERE d.tenant_id = $tenant_id
              AND d.id IS NOT NULL
              AND (d.metadata IS NULL
                   OR NOT (d.metadata CONTAINS '"source"')
                   OR d.metadata CONTAINS '"source": null'
                   OR d.metadata CONTAINS '"source": ""')
              {chat_clause}
              AND ($last_id IS NULL OR d.id > $last_id)
            RETURN d.id AS id, d.content AS content, d.metadata AS metadata
            ORDER BY d.id
            LIMIT $batch
            """
            async with self._get_session() as session:
                result = await session.run(cast(LiteralString, query), **params)
                rows = await _result_rows(result)
            if not rows:
                return
            points = []
            for row in rows:
                meta = _stored_metadata(row.get("metadata"))
                if meta.get("source") or meta.get("chat_id") != chat_id:
                    continue
                points.append(
                    Record(
                        id=row["id"],
                        payload={
                            "id": row["id"],
                            "page_content": row.get("content") or "",
                            "metadata": meta,
                        },
                        vector=None,
                    )
                )
            if points:
                yield points
            if len(rows) < limit:
                return
            last_id = rows[-1]["id"]

    @staticmethod
    def _task_point_id(task: asyncio.Task) -> Optional[str]:
        """The point id a tracked task belongs to (extraction or similarity), or None for an unnamed task."""
        get_name = getattr(task, "get_name", None)
        name = str(get_name()) if callable(get_name) else ""
        if name.startswith(_EXTRACTION_TASK_PREFIX):
            return name[len(_EXTRACTION_TASK_PREFIX):]
        if name.startswith(_SIMILARITY_TASK_PREFIX):
            return name[len(_SIMILARITY_TASK_PREFIX):]
        return None

    async def run_spacy_extraction_phase(
        self, source: str, collection_name: str, chat_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """The ``graph_spacy_extraction`` phase of one source: its NER + link + similarity graph, REPLACED.

        1. takes the source's pending extraction tasks (if any: the ingestion route no longer starts them, the
           task-join path stays for tasks already pending);
        2. confirms at least one stored point page exists (else joins the tasks and returns the no-stored-points
           error), then purges the spaCy graph the source contributed before
           (``purge_source_graph_artifacts(..., phase=...)``): the phase replaces its product, never adds to it (new
           content, changed spaCy models, a resume after a crash); the LLM concepts are left untouched (the LLM
           phase purges its own product);
        3. streams the source's points page by page (``iter_source_points``, finite limit): for each page it selects
           the content points, joins their pending extraction tasks or extracts the page's chunks in sub-batches of
           ``_EXTRACTION_BATCH_SIZE`` (spaCy is CPU-bound, no Neo4j locks), writes the page's accumulated graph via
           ``_write_source_graph`` (batched above ``GRAPH_WRITE_BATCH_MAX_ITEMS``; the per-call metadata merge reads
           the existing metadata, so cross-page MERGE converges) and creates the similarity edges of the page's
           valid vectors; the page is released before the next;
        4. awaits/discards any leftover tasks at the end.

        Returns ``done`` (with ``processed`` = entities + relations, or an ``empty-extraction`` warning when the
        content has no entities) or ``error`` when the source has no stored point (the embedding phase stores them
        before this phase runs). Exceptions propagate: the core records the phase as ``error``.
        """
        tasks = self._pending_source_tasks.pop(self._source_key(source, chat_id), [])
        pages = self.iter_source_points(collection_name, source, chat_id, with_vectors=True)
        try:
            first_page = await pages.__anext__()
        except StopAsyncIteration:
            first_page = None
        if first_page is None:
            await pages.aclose()
            if tasks:
                await self._gather_source_tasks(source, tasks)  # nothing to attach their product to
            return {"status": "error", "reason": f"no stored points for source '{source}'"}

        from .phases import GRAPH_SPACY_PHASE

        await self.purge_source_graph_artifacts(source, collection_name, chat_id, phase=GRAPH_SPACY_PHASE)
        extracting = bool(self._enable_entity_extraction and self._entity_extractor)
        embedder_ready = False
        processed = 0
        char_count = 0
        chunk_count = 0

        async def process_page(page: List[Any]) -> None:
            nonlocal tasks, embedder_ready, processed, char_count, chunk_count
            # Entity extraction runs on real text only, with the SAME content-first selection as the LLM phase:
            # blank, image, binary and catalogue-card-header points are dropped. The card FLAG alone is never a
            # veto: content wins, so real prose that merely inherited card metadata still extracts.
            content_points = self._select_extraction_text_points(page)
            page_ids = {str(p.id) for p in content_points}
            page_tasks: List[asyncio.Task] = []
            remaining_tasks: List[asyncio.Task] = []
            for task in tasks:
                point_id = self._task_point_id(task)
                if point_id is None or point_id in page_ids:
                    page_tasks.append(task)
                else:
                    remaining_tasks.append(task)
            tasks = remaining_tasks
            batch = (
                await self._gather_source_tasks(source, page_tasks, page_ids) if page_tasks else None
            )
            if batch is None and extracting:
                if not embedder_ready:
                    await self._ensure_current_embedder()
                    embedder_ready = True
                batch = {"entities": [], "mentions": [], "relations": []}
                for start in range(0, len(content_points), _EXTRACTION_BATCH_SIZE):
                    sub_batch = content_points[start:start + _EXTRACTION_BATCH_SIZE]
                    extractions = await asyncio.gather(
                        *(
                            self._extract_document_graph(
                                p.id,
                                (getattr(p, "payload", None) or {}).get("page_content", ""),
                                (getattr(p, "payload", None) or {}).get("metadata", {}),
                            )
                            for p in sub_batch
                        )
                    )
                    for extracted in extractions:
                        if extracted:
                            for key in batch:
                                batch[key].extend(extracted.get(key) or [])
            batch = batch or {"entities": [], "mentions": [], "relations": []}

            if batch["entities"] or batch["relations"]:
                await self._write_source_graph(
                    batch["entities"], batch["mentions"], batch["relations"],
                    operation=f"write source graph for '{source}'",
                )

            for p in page:
                vector = getattr(p, "vector", None)
                if vector and self._is_valid_vector(vector):
                    await self._create_similarity_relationships(p.id, vector, collection_name)

            processed += len(batch["entities"]) + len(batch["relations"])
            char_count += sum(
                len((getattr(p, "payload", None) or {}).get("page_content", ""))
                for p in content_points
            )
            chunk_count += len(content_points)

        try:
            await process_page(first_page)
            del first_page
            async for page in pages:
                await process_page(page)
                del page
        finally:
            await pages.aclose()
            if tasks:
                await self._gather_source_tasks(source, tasks)  # await/discard leftover tasks

        if extracting and processed == 0:
            # The phase RAN correctly and found nothing: a content property,
            # not a failure (``done`` + warning: no retry, dependents run).
            message = f"no entities found in {char_count} chars of {chunk_count} chunks for '{source}'"
            log.warning(f"[GraphRAG] spaCy extraction {message}")
            return {"status": "done", "warnings": [{"code": "empty-extraction", "message": message}], "processed": 0}
        return {"status": "done", "processed": processed}

    async def run_llm_extraction_phase(
        self, source: str, collection_name: str, chat_id: Optional[str] = None, cat=None
    ) -> Dict[str, Any]:
        """The ``graph_llm_extraction`` phase of one source: the LLM concept-relations step over its stored points.

        Gated on ``_enable_concept_relations`` (``enable_knowledge_graph`` is display-only): with it off the phase
        is ``skipped``. Runs after the spaCy phase; it purges its own previous concepts/relations (the spaCy graph is
        untouched) and its idempotent MERGEs rebuild them. ``cat`` (the agent) provides the LLM.

        Returns ``done``, ``not_ready`` for a transient LLM outcome (timeout / 429 / 5xx / dropped connection / first
        empty response: the core retries it within the phase budget), ``error`` for a permanent one (no LLM,
        repeated empty/unparsable output, partial extraction) and when the source has no stored point.
        """
        points = await self.select_source_text_prefix(collection_name, source, chat_id)
        stored_count: Optional[int] = None
        document_ids: List[str] = []
        ids_collected = False
        if not points:
            # No usable text: a bounded metadata-only pass counts the source's stored points so the
            # all-binary/card case keeps the same ``empty-extraction`` warning with the real count,
            # while a source with no stored point stays the same error. The same pass collects the
            # source's document ids for provenance.
            count = 0
            async for page in self.iter_source_points(
                collection_name, source, chat_id, with_vectors=False, page_size=_point_batch_size()
            ):
                count += len(page)
                document_ids.extend(str(p.id) for p in page if getattr(p, "id", None))
                del page
            ids_collected = True
            if count == 0:
                return {"status": "error", "reason": f"no stored points for source '{source}'"}
            stored_count = count
        # The phase replaces its own product: purge the concepts/relations it wrote before (the spaCy graph is
        # untouched), also when the toggle is off, so disabling the concepts removes them.
        from .phases import GRAPH_LLM_PHASE

        await self.purge_source_graph_artifacts(source, collection_name, chat_id, phase=GRAPH_LLM_PHASE)
        if not self._enable_concept_relations:
            return {"status": "skipped", "reason": "concept-relations extraction disabled"}

        if not ids_collected:
            # Provenance covers ALL source documents, not only the selected LLM prefix: a bounded
            # metadata-only pass collects the ids (no content, no vectors).
            document_ids = await self._collect_document_ids(
                self.iter_source_points(
                    collection_name, source, chat_id, with_vectors=False,
                    page_size=_point_batch_size(),
                )
            )

        outcome = await self._extract_concept_relations(
            source, points, stray_cat=cat, stored_count=stored_count, document_ids=document_ids,
            collection_name=collection_name, chat_id=chat_id,
        )
        return outcome if isinstance(outcome, dict) else {"status": "done"}

    # ========== CONTENT REUSE (phases.py copy) ==========

    @staticmethod
    def _document_identity(doc: Dict[str, Any]) -> Tuple[Any, Any, Any]:
        """The content identity of a Document node: content and chunk position (source/chat excluded)."""
        meta = _stored_metadata(doc.get("metadata"))
        return (doc.get("content"), meta.get("chunk_index"), meta.get("start_index"))

    @classmethod
    def _map_donor_documents(
        cls, donor_docs: List[Dict[str, Any]], new_docs: List[Dict[str, Any]]
    ) -> Optional[Dict[str, str]]:
        """Map each donor Document id to the new source's Document id with the same content and chunk position."""
        new_by_key: Dict[Tuple[Any, Any, Any], List[str]] = {}
        new_by_content: Dict[Any, List[str]] = {}
        for doc in new_docs:
            new_by_key.setdefault(cls._document_identity(doc), []).append(doc["id"])
            new_by_content.setdefault(doc.get("content"), []).append(doc["id"])
        used: set = set()
        mapping: Dict[str, str] = {}
        for doc in donor_docs:
            key = cls._document_identity(doc)
            candidates = [i for i in new_by_key.get(key, []) if i not in used]
            if not candidates:
                candidates = [i for i in new_by_content.get(doc.get("content"), []) if i not in used]
            if not candidates:
                return None
            chosen = candidates[0]
            used.add(chosen)
            mapping[doc["id"]] = chosen
        if len(used) != len(new_docs):
            return None
        return mapping

    @staticmethod
    def _map_similar_edges(
        similar: List[Dict[str, Any]], doc_map: Dict[str, str]
    ) -> List[Dict[str, Any]]:
        """Rewrite the donor Document ids of the SIMILAR_TO edges to the new source's ids (deduplicated).

        Only edges whose two endpoints map to the new source's documents are kept: an unmapped endpoint is a donor
        document id (or a document outside this source) and must never be written into the source graph.
        """
        mapped: List[Dict[str, Any]] = []
        seen: set = set()
        for edge in similar:
            a = doc_map.get(edge["doc_id"])
            b = doc_map.get(edge["other_id"])
            if a is None or b is None or a == b or (a, b) in seen:
                continue
            seen.add((a, b))
            mapped.append({"doc_id": a, "other_id": b, "score": edge.get("score")})
        return mapped

    @staticmethod
    def _build_entity_map(
        entities: List[Dict[str, Any]],
        relations: List[Dict[str, Any]],
        source_agent_id: str,
    ) -> Dict[str, str]:
        """Map donor entity ids to source-tenant ids by normalized name (type ignored).

        The identity hash is ``get_entity_hash(name, type, source_agent_id)``: normalized name + tenant, type
        ignored. Relation endpoints that are not in the entity list are mapped from the name/type read with the
        relation; an endpoint without a name is left unmapped and its relation is dropped by the writer.
        """
        entity_map: Dict[str, str] = {}
        for ent in entities:
            name = ent.get("name")
            if name:
                entity_map[ent["id"]] = EntityExtractor.get_entity_hash(
                    name, ent.get("type"), source_agent_id,
                )
        for rel in relations:
            for id_key, name_key, type_key in (
                ("source_id", "source_name", "source_type"),
                ("target_id", "target_name", "target_type"),
            ):
                entity_id = rel.get(id_key)
                if entity_id is None or entity_id in entity_map:
                    continue
                name = rel.get(name_key)
                if name:
                    entity_map[entity_id] = EntityExtractor.get_entity_hash(
                        name, rel.get(type_key), source_agent_id,
                    )
        return entity_map

    async def _read_source_documents(
        self,
        source: str,
        collection_name: str,
        chat_id: Optional[str],
        handler: Optional["GraphRAGHandler"] = None,
    ) -> List[Dict[str, Any]]:
        """Read-only: the Document nodes of one source in its collection/chat.

        ``handler`` is the tenant handler to read through (defaults to ``self``): the donor handler for a
        cross-agent clone, ``self`` for the source.
        """
        reader = handler or self
        await reader._ensure_connected()
        params: Dict[str, Any] = {
            "tenant_id": reader.agent_id,
            "collection_name": collection_name,
            "source_frag": f'"source": {json.dumps(source)}',
        }
        chat_clause = ""
        if chat_id:
            chat_clause = "AND d.metadata CONTAINS $chat_frag"
            params["chat_frag"] = f'"chat_id": {json.dumps(chat_id)}'
        query = f"""
            MATCH (c:Collection {{name: $collection_name, tenant_id: $tenant_id}})<-[:BELONGS_TO]-(d:Document)
            WHERE d.tenant_id = $tenant_id
              AND d.metadata CONTAINS $source_frag
              {chat_clause}
            RETURN d.id AS id, d.content AS content, d.metadata AS metadata
        """
        async with reader._get_session() as session:
            result = await session.run(cast(LiteralString, query), **params)
            return [
                {"id": record["id"], "content": record["content"], "metadata": record["metadata"]}
                async for record in result
            ]

    async def _read_spacy_artifacts(
        self,
        doc_ids: List[str],
        donor_key: str,
        names: Dict[str, str],
        handler: Optional["GraphRAGHandler"] = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Read-only: the spaCy-phase artifacts of the donor documents (untagged entities/edges).

        ``handler`` is the tenant handler to read through (defaults to ``self``) and ``names`` the donor's
        full versioned schema names (``_versioned_names``: embedding property, index, relation, entity embedding
        property and entity index); the queries use the entity embedding property and relation.
        """
        reader = handler or self
        entity_embedding_prop = names["entity_embedding_prop"]
        relation = names["relation"]
        await reader._ensure_connected()
        async with reader._get_session() as session:
            entities_result = await session.run(
                cast(LiteralString, f"""
                    MATCH (d:Document {{tenant_id: $tenant_id}})-[:MENTIONS|PROVENANCE]->(e:Entity {{tenant_id: $tenant_id}})
                    WHERE d.id IN $doc_ids AND e.concept_gen IS NULL
                    RETURN DISTINCT e.id AS id, e.name AS name, e.type AS type, e.types AS types,
                           e.metadata AS metadata, e.{entity_embedding_prop} AS embedding
                """),
                tenant_id=reader.agent_id,
                doc_ids=doc_ids,
            )
            entities = [
                {
                    "id": record["id"],
                    "name": record["name"],
                    "type": record["type"],
                    "types": record["types"],
                    "metadata": record["metadata"],
                    "embedding": record["embedding"],
                }
                async for record in entities_result
            ]
            mentions_result = await session.run(
                cast(LiteralString, """
                    MATCH (d:Document {tenant_id: $tenant_id})-[r:MENTIONS]->(e:Entity {tenant_id: $tenant_id})
                    WHERE d.id IN $doc_ids AND e.concept_gen IS NULL
                    RETURN d.id AS doc_id, e.id AS entity_id, r.confidence AS confidence
                """),
                tenant_id=reader.agent_id,
                doc_ids=doc_ids,
            )
            mentions = [
                {
                    "doc_id": record["doc_id"],
                    "entity_id": record["entity_id"],
                    "confidence": record["confidence"],
                }
                async for record in mentions_result
            ]
            provenance_result = await session.run(
                cast(LiteralString, """
                    MATCH (d:Document {tenant_id: $tenant_id})-[r:PROVENANCE]->(e:Entity {tenant_id: $tenant_id})
                    WHERE d.id IN $doc_ids AND e.concept_gen IS NULL
                    RETURN d.id AS doc_id, e.id AS entity_id
                """),
                tenant_id=reader.agent_id,
                doc_ids=doc_ids,
            )
            provenance = [
                {"doc_id": record["doc_id"], "entity_id": record["entity_id"]}
                async for record in provenance_result
            ]
            relations_result = await session.run(
                cast(LiteralString, """
                    MATCH (s:Entity {tenant_id: $tenant_id})-[r:RELATED_TO]->(t:Entity {tenant_id: $tenant_id})
                    WHERE r.concept_gen IS NULL AND $donor_key IN coalesce(r.source_files, [])
                    RETURN s.id AS source_id, s.name AS source_name, s.type AS source_type,
                           t.id AS target_id, t.name AS target_name, t.type AS target_type,
                           r.type AS rel_type, r.weight AS weight
                """),
                tenant_id=reader.agent_id,
                donor_key=donor_key,
            )
            relations = [
                {
                    "source_id": record["source_id"],
                    "source_name": record["source_name"],
                    "source_type": record["source_type"],
                    "target_id": record["target_id"],
                    "target_name": record["target_name"],
                    "target_type": record["target_type"],
                    "rel_type": record["rel_type"],
                    "weight": record["weight"],
                }
                async for record in relations_result
            ]
            similar_result = await session.run(
                cast(LiteralString, f"""
                    MATCH (a:Document {{tenant_id: $tenant_id}})-[r:{relation}]->(b:Document {{tenant_id: $tenant_id}})
                    WHERE a.id IN $doc_ids OR b.id IN $doc_ids
                    RETURN a.id AS doc_id, b.id AS other_id, r.score AS score
                """),
                tenant_id=reader.agent_id,
                doc_ids=doc_ids,
            )
            similar = [
                {
                    "doc_id": record["doc_id"],
                    "other_id": record["other_id"],
                    "score": record["score"],
                }
                async for record in similar_result
            ]
        return {
            "entities": entities,
            "mentions": mentions,
            "provenance": provenance,
            "relations": relations,
            "similar": similar,
        }

    async def _read_concept_artifacts(
        self,
        doc_ids: List[str],
        donor_key: str,
        names: Dict[str, str],
        concept_gen: str,
        handler: Optional["GraphRAGHandler"] = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Read-only: the concept-phase artifacts of the donor documents tagged with ``concept_gen``.

        Only the donor's ACTIVE concept generation is read (the retrieval gate's predicate): concepts tagged with
        another generation are stale and must never be copied. ``handler`` is the tenant handler to read through
        (defaults to ``self``) and ``names`` the donor's full versioned schema names (``_versioned_names``:
        embedding property, index, relation, entity embedding property and entity index); the queries use the
        entity embedding property and relation.
        """
        reader = handler or self
        entity_embedding_prop = names["entity_embedding_prop"]
        relation = names["relation"]
        await reader._ensure_connected()
        async with reader._get_session() as session:
            entities_result = await session.run(
                cast(LiteralString, f"""
                    MATCH (d:Document {{tenant_id: $tenant_id}})-[:PROVENANCE]->(e:Entity {{tenant_id: $tenant_id}})
                    WHERE d.id IN $doc_ids AND e.concept_gen = $donor_gen
                    RETURN DISTINCT e.id AS id, e.name AS name, e.type AS type, e.types AS types,
                           e.metadata AS metadata,
                           e.{entity_embedding_prop} AS embedding
                """),
                tenant_id=reader.agent_id,
                doc_ids=doc_ids,
                donor_gen=concept_gen,
            )
            entities = [
                {
                    "id": record["id"],
                    "name": record["name"],
                    "type": record["type"],
                    "types": record["types"],
                    "metadata": record["metadata"],
                    "embedding": record["embedding"],
                }
                async for record in entities_result
            ]
            provenance_result = await session.run(
                cast(LiteralString, """
                    MATCH (d:Document {tenant_id: $tenant_id})-[r:PROVENANCE]->(e:Entity {tenant_id: $tenant_id})
                    WHERE d.id IN $doc_ids AND e.concept_gen = $donor_gen
                    RETURN d.id AS doc_id, e.id AS entity_id
                """),
                tenant_id=reader.agent_id,
                doc_ids=doc_ids,
                donor_gen=concept_gen,
            )
            provenance = [
                {"doc_id": record["doc_id"], "entity_id": record["entity_id"]}
                async for record in provenance_result
            ]
            relations_result = await session.run(
                cast(LiteralString, """
                    MATCH (s:Entity {tenant_id: $tenant_id})-[r:RELATED_TO]->(t:Entity {tenant_id: $tenant_id})
                    WHERE r.concept_gen = $donor_gen AND $donor_key IN coalesce(r.source_files, [])
                    RETURN s.id AS source_id, s.name AS source_name, s.type AS source_type,
                           t.id AS target_id, t.name AS target_name, t.type AS target_type,
                           r.type AS rel_type, r.weight AS weight,
                           r.text AS text
                """),
                tenant_id=reader.agent_id,
                donor_key=donor_key,
                donor_gen=concept_gen,
            )
            relations = [
                {
                    "source_id": record["source_id"],
                    "source_name": record["source_name"],
                    "source_type": record["source_type"],
                    "target_id": record["target_id"],
                    "target_name": record["target_name"],
                    "target_type": record["target_type"],
                    "rel_type": record["rel_type"],
                    "weight": record["weight"],
                    "text": record["text"],
                }
                async for record in relations_result
            ]
            similar_result = await session.run(
                cast(LiteralString, f"""
                    MATCH (a:Document {{tenant_id: $tenant_id}})-[r:{relation}]->(b:Document {{tenant_id: $tenant_id}})
                    WHERE a.id IN $doc_ids OR b.id IN $doc_ids
                    RETURN a.id AS doc_id, b.id AS other_id, r.score AS score
                """),
                tenant_id=reader.agent_id,
                doc_ids=doc_ids,
            )
            similar = [
                {
                    "doc_id": record["doc_id"],
                    "other_id": record["other_id"],
                    "score": record["score"],
                }
                async for record in similar_result
            ]
        return {
            "entities": entities,
            "provenance": provenance,
            "relations": relations,
            "similar": similar,
        }

    @staticmethod
    def _mapped_entity_metadata(raw: Any, doc_map: Dict[str, str]) -> str:
        """The donor entity metadata with ``source_documents`` mapped to the new source's document ids.

        Donor document ids not in ``doc_map`` are dropped: they belong to another donor source and must not leak
        into the source graph.
        """
        meta = _stored_metadata(raw)
        donor_docs = meta.get("source_documents") or []
        if not donor_docs and meta.get("source_document"):
            donor_docs = [meta["source_document"]]
        docs: List[str] = []
        for doc_id in donor_docs:
            mapped = doc_map.get(doc_id)
            if mapped is not None and mapped not in docs:
                docs.append(mapped)
        return json.dumps({"source_documents": docs, "confidence": meta.get("confidence")})

    async def _merge_existing_entity_metadata(self, tx, entities: List[Dict[str, Any]]) -> None:
        """Merge each cloned entity's metadata with the existing source entity metadata (union source_documents)."""
        if not entities:
            return
        result = await tx.run(
            cast(LiteralString, """
                UNWIND $ids AS id
                MATCH (e:Entity {id: id, tenant_id: $tenant_id})
                RETURN id AS id, e.metadata AS metadata
            """),
            ids=[ent["id"] for ent in entities],
            tenant_id=self.agent_id,
        )
        existing = {record["id"]: record["metadata"] async for record in result}
        for ent in entities:
            ent["metadata"] = json.dumps(
                _merge_entity_metadata(existing.get(ent["id"]), json.loads(ent["metadata"]))
            )

    async def _write_spacy_clone(
        self,
        artifacts: Dict[str, List[Dict[str, Any]]],
        doc_map: Dict[str, str],
        new_key: str,
        names: Dict[str, str],
        entity_map: Dict[str, str],
    ) -> Dict[str, int]:
        """Write the cloned spaCy artifacts for the new source in bounded slices.

        Writes through the source handler (``self``) using the source generation's versioned names. Every
        agent-dependent identifier is remapped to the source tenant: entity ids via ``entity_map``, document ids
        via ``doc_map``, ``source_documents`` via ``doc_map`` and ``source_files`` to ``new_key``. Matched entities
        have any LLM-owned ``concept_gen``/``concept_gen_active`` markers removed, matching the spaCy batch write
        contract, so a spaCy clone never resurrects a stale concept generation. Entities, mentions, provenance,
        relations and similar edges are split independently into sequential slices of at most
        ``GRAPH_WRITE_BATCH_MAX_ITEMS`` items, one ``session.execute_write`` per slice (below the guard every list
        is a single transaction); above it the writes still run one after another, never concurrently.
        """
        entity_embedding_prop = names["entity_embedding_prop"]
        relation = names["relation"]
        entities_by_id: Dict[str, Dict[str, Any]] = {}
        for ent in artifacts["entities"]:
            mapped_id = entity_map.get(ent["id"])
            if mapped_id is None:
                continue
            mapped_meta = self._mapped_entity_metadata(ent.get("metadata"), doc_map)
            current = entities_by_id.get(mapped_id)
            if current is not None:
                current["metadata"] = json.dumps(
                    _merge_entity_metadata(current["metadata"], json.loads(mapped_meta))
                )
                if current.get("embedding") is None and ent.get("embedding") is not None:
                    current["embedding"] = ent.get("embedding")
                continue
            entities_by_id[mapped_id] = {
                "id": mapped_id,
                "name": ent.get("name"),
                "type": ent.get("type"),
                "types": ent.get("types"),
                "metadata": mapped_meta,
                "embedding": ent.get("embedding"),
            }
        entities = list(entities_by_id.values())
        mentions = []
        for m in artifacts["mentions"]:
            doc_id = doc_map.get(m["doc_id"])
            entity_id = entity_map.get(m["entity_id"])
            if doc_id is None or entity_id is None:
                continue
            mentions.append({
                "doc_id": doc_id,
                "entity_id": entity_id,
                "confidence": m.get("confidence"),
            })
        provenance = []
        for p in artifacts["provenance"]:
            doc_id = doc_map.get(p["doc_id"])
            entity_id = entity_map.get(p["entity_id"])
            if doc_id is None or entity_id is None:
                continue
            provenance.append({"doc_id": doc_id, "entity_id": entity_id})
        relations = []
        for r in artifacts["relations"]:
            source_id = entity_map.get(r["source_id"])
            target_id = entity_map.get(r["target_id"])
            if source_id is None or target_id is None or source_id == target_id:
                continue
            relations.append({
                "source_id": source_id,
                "target_id": target_id,
                "rel_type": r["rel_type"],
                "weight": r.get("weight"),
                "source_files": [new_key],
            })
        similar = self._map_similar_edges(artifacts["similar"], doc_map)

        async def _write_entities(tx, batch: List[Dict[str, Any]]) -> int:
            await self._merge_existing_entity_metadata(tx, batch)
            await tx.run(
                cast(LiteralString, f"""
                    UNWIND $entities AS ent
                    MERGE (e:Entity {{id: ent.id, tenant_id: $tenant_id}})
                    ON CREATE SET
                        e.name = ent.name,
                        e.type = ent.type,
                        e.types = ent.types,
                        e.metadata = ent.metadata,
                        e.{entity_embedding_prop} = ent.embedding
                    ON MATCH SET
                        e.metadata = ent.metadata,
                        e.{entity_embedding_prop} = coalesce(e.{entity_embedding_prop}, ent.embedding)
                    REMOVE e.concept_gen, e.concept_gen_active
                    """),
                entities=batch,
                tenant_id=self.agent_id,
            )
            return len(batch)

        async def _write_mentions(tx, batch: List[Dict[str, Any]]) -> int:
            await tx.run(
                cast(LiteralString, """
                    UNWIND $mentions AS m
                    MATCH (d:Document {id: m.doc_id, tenant_id: $tenant_id})
                    MATCH (e:Entity {id: m.entity_id, tenant_id: $tenant_id})
                    MERGE (d)-[r:MENTIONS]->(e)
                    ON CREATE SET r.created_at = datetime(), r.confidence = m.confidence
                    ON MATCH SET r.last_seen = datetime(), r.confidence = m.confidence
                """),
                mentions=batch,
                tenant_id=self.agent_id,
            )
            return len(batch)

        async def _write_provenance(tx, batch: List[Dict[str, Any]]) -> int:
            await tx.run(
                cast(LiteralString, """
                    UNWIND $provenance AS p
                    MATCH (d:Document {id: p.doc_id, tenant_id: $tenant_id})
                    MATCH (e:Entity {id: p.entity_id, tenant_id: $tenant_id})
                    MERGE (d)-[:PROVENANCE]->(e)
                    SET e.tracked_by_provenance = true
                """),
                provenance=batch,
                tenant_id=self.agent_id,
            )
            return len(batch)

        async def _write_relations(tx, batch: List[Dict[str, Any]]) -> int:
            await tx.run(
                cast(LiteralString, """
                    UNWIND $relations AS rel
                    MATCH (s:Entity {id: rel.source_id, tenant_id: $tenant_id})
                    MATCH (t:Entity {id: rel.target_id, tenant_id: $tenant_id})
                    MERGE (s)-[r:RELATED_TO {type: rel.rel_type}]->(t)
                    ON CREATE SET
                        r.weight = rel.weight,
                        r.created_at = datetime(),
                        r.source_files = rel.source_files
                    ON MATCH SET r.source_files = CASE
                        WHEN rel.source_files IS NULL THEN r.source_files
                        WHEN r.source_files IS NULL THEN rel.source_files
                        ELSE [x IN r.source_files WHERE NOT x IN rel.source_files] + rel.source_files
                    END
                """),
                relations=batch,
                tenant_id=self.agent_id,
            )
            return len(batch)

        async def _write_similar(tx, batch: List[Dict[str, Any]]) -> int:
            await tx.run(
                cast(LiteralString, f"""
                    UNWIND $similar AS sim
                    MATCH (a:Document {{id: sim.doc_id, tenant_id: $tenant_id}})
                    MATCH (b:Document {{id: sim.other_id, tenant_id: $tenant_id}})
                    MERGE (a)-[r:{relation}]->(b)
                    SET r.score = sim.score, r.updated_at = datetime()
                """),
                similar=batch,
                tenant_id=self.agent_id,
            )
            return len(batch)

        processed = 0
        async with self._get_session() as session:
            for batch in _chunk_write_batches(entities):
                processed += await session.execute_write(
                    lambda tx, batch=batch: _write_entities(tx, batch)
                )
            for batch in _chunk_write_batches(mentions):
                await session.execute_write(
                    lambda tx, batch=batch: _write_mentions(tx, batch)
                )
            for batch in _chunk_write_batches(provenance):
                await session.execute_write(
                    lambda tx, batch=batch: _write_provenance(tx, batch)
                )
            for batch in _chunk_write_batches(relations):
                processed += await session.execute_write(
                    lambda tx, batch=batch: _write_relations(tx, batch)
                )
            for batch in _chunk_write_batches(similar):
                await session.execute_write(
                    lambda tx, batch=batch: _write_similar(tx, batch)
                )
        return {"processed": processed}

    async def _write_concept_clone(
        self,
        artifacts: Dict[str, List[Dict[str, Any]]],
        doc_map: Dict[str, str],
        new_key: str,
        names: Dict[str, str],
        entity_map: Dict[str, str],
        concept_gen: str,
    ) -> Dict[str, int]:
        """Write the cloned concept artifacts for the new source in bounded slices.

        Writes through the source handler (``self``) using the source generation's versioned names. Every
        agent-dependent identifier is remapped to the source tenant: entity ids via ``entity_map``, document ids
        via ``doc_map``, ``source_documents`` via ``doc_map`` and ``source_files`` to ``new_key``. Every concept
        node/edge is tagged with the SOURCE's ``concept_gen`` (never the donor's) and entity
        ``concept_gen_active`` is cleared to null, matching ``_store_concept_relations``. On match, only nodes that
        already carry a ``concept_gen`` are retagged: a pre-existing NER-owned entity (``concept_gen IS NULL``)
        stays untagged, following the same ownership rule as ``_store_concept_relations``. Entities, provenance,
        relations and similar edges are split independently into sequential slices of at most
        ``GRAPH_WRITE_BATCH_MAX_ITEMS`` items, one ``session.execute_write`` per slice (below the guard every list
        is a single transaction); above it the writes still run one after another, never concurrently.
        """
        entity_embedding_prop = names["entity_embedding_prop"]
        relation = names["relation"]
        entities_by_id: Dict[str, Dict[str, Any]] = {}
        for ent in artifacts["entities"]:
            mapped_id = entity_map.get(ent["id"])
            if mapped_id is None:
                continue
            mapped_meta = self._mapped_entity_metadata(ent.get("metadata"), doc_map)
            current = entities_by_id.get(mapped_id)
            if current is not None:
                current["metadata"] = json.dumps(
                    _merge_entity_metadata(current["metadata"], json.loads(mapped_meta))
                )
                if current.get("embedding") is None and ent.get("embedding") is not None:
                    current["embedding"] = ent.get("embedding")
                continue
            entities_by_id[mapped_id] = {
                "id": mapped_id,
                "name": ent.get("name"),
                "type": ent.get("type"),
                "types": ent.get("types"),
                "metadata": mapped_meta,
                "concept_gen": concept_gen,
                "concept_gen_active": None,
                "embedding": ent.get("embedding"),
            }
        entities = list(entities_by_id.values())
        provenance = []
        for p in artifacts["provenance"]:
            doc_id = doc_map.get(p["doc_id"])
            entity_id = entity_map.get(p["entity_id"])
            if doc_id is None or entity_id is None:
                continue
            provenance.append({"doc_id": doc_id, "entity_id": entity_id})
        relations = []
        for r in artifacts["relations"]:
            source_id = entity_map.get(r["source_id"])
            target_id = entity_map.get(r["target_id"])
            if source_id is None or target_id is None or source_id == target_id:
                continue
            relations.append({
                "source_id": source_id,
                "target_id": target_id,
                "rel_type": r["rel_type"],
                "weight": r.get("weight"),
                "text": r.get("text"),
                "concept_gen": concept_gen,
                "source_files": [new_key],
            })
        similar = self._map_similar_edges(artifacts["similar"], doc_map)

        async def _write_entities(tx, batch: List[Dict[str, Any]]) -> int:
            await self._merge_existing_entity_metadata(tx, batch)
            await tx.run(
                cast(LiteralString, f"""
                    UNWIND $entities AS ent
                    MERGE (e:Entity {{id: ent.id, tenant_id: $tenant_id}})
                    ON CREATE SET
                        e.name = ent.name,
                        e.type = ent.type,
                        e.types = ent.types,
                        e.metadata = ent.metadata,
                        e.concept_gen = ent.concept_gen,
                        e.concept_gen_active = ent.concept_gen_active,
                        e.{entity_embedding_prop} = ent.embedding
                    ON MATCH SET
                        e.metadata = ent.metadata,
                        e.concept_gen = CASE WHEN e.concept_gen IS NOT NULL THEN ent.concept_gen ELSE e.concept_gen END,
                        e.concept_gen_active = CASE WHEN e.concept_gen IS NOT NULL THEN ent.concept_gen_active ELSE e.concept_gen_active END,
                        e.{entity_embedding_prop} = coalesce(e.{entity_embedding_prop}, ent.embedding)
                """),
                entities=batch,
                tenant_id=self.agent_id,
            )
            return 0  # concept processed count is the relation count (as before)

        async def _write_provenance(tx, batch: List[Dict[str, Any]]) -> int:
            await tx.run(
                cast(LiteralString, """
                    UNWIND $provenance AS p
                    MATCH (d:Document {id: p.doc_id, tenant_id: $tenant_id})
                    MATCH (e:Entity {id: p.entity_id, tenant_id: $tenant_id})
                    MERGE (d)-[:PROVENANCE]->(e)
                    SET e.tracked_by_provenance = true
                """),
                provenance=batch,
                tenant_id=self.agent_id,
            )
            return len(batch)

        async def _write_relations(tx, batch: List[Dict[str, Any]]) -> int:
            await tx.run(
                cast(LiteralString, """
                    UNWIND $relations AS rel
                    MATCH (s:Entity {id: rel.source_id, tenant_id: $tenant_id})
                    MATCH (t:Entity {id: rel.target_id, tenant_id: $tenant_id})
                    MERGE (s)-[r:RELATED_TO {type: rel.rel_type}]->(t)
                    SET r.concept_gen = rel.concept_gen
                    SET r.weight = coalesce(r.weight, rel.weight)
                    SET r.text = rel.text
                    SET r.source_files = CASE
                        WHEN rel.source_files IS NULL THEN r.source_files
                        WHEN r.source_files IS NULL THEN rel.source_files
                        ELSE [x IN r.source_files WHERE NOT x IN rel.source_files] + rel.source_files
                    END
                """),
                relations=batch,
                tenant_id=self.agent_id,
            )
            return len(batch)

        async def _write_similar(tx, batch: List[Dict[str, Any]]) -> int:
            await tx.run(
                cast(LiteralString, f"""
                    UNWIND $similar AS sim
                    MATCH (a:Document {{id: sim.doc_id, tenant_id: $tenant_id}})
                    MATCH (b:Document {{id: sim.other_id, tenant_id: $tenant_id}})
                    MERGE (a)-[r:{relation}]->(b)
                    SET r.score = sim.score, r.updated_at = datetime()
                """),
                similar=batch,
                tenant_id=self.agent_id,
            )
            return len(batch)

        processed = 0
        async with self._get_session() as session:
            for batch in _chunk_write_batches(entities):
                processed += await session.execute_write(
                    lambda tx, batch=batch: _write_entities(tx, batch)
                )
            for batch in _chunk_write_batches(provenance):
                await session.execute_write(
                    lambda tx, batch=batch: _write_provenance(tx, batch)
                )
            for batch in _chunk_write_batches(relations):
                processed += await session.execute_write(
                    lambda tx, batch=batch: _write_relations(tx, batch)
                )
            for batch in _chunk_write_batches(similar):
                await session.execute_write(
                    lambda tx, batch=batch: _write_similar(tx, batch)
                )
        return {"processed": processed}

    async def _donor_concept_generation(
        self,
        donor: "GraphRAGHandler",
        doc_ids: List[str],
        donor_key: str,
    ) -> str:
        """Validate and return the donor's active concept generation.

        The retrieval gate treats the persisted Collection marker as active when present, else the current
        fingerprint. A marker that differs from the fingerprint, or visible concepts tagged with another generation,
        means the donor's concepts are stale: raise ``ReuseStale`` so the source falls back to processing instead of
        copying them.
        """
        from cat.rabbit_hole.phases import ReuseStale

        donor_fp = await donor._concept_fingerprint()
        donor_active_gen = await donor._active_concept_gen(donor_fp)
        if donor_active_gen != donor_fp:
            raise ReuseStale(
                f"the graph donor {donor.agent_id} has stale concept generation "
                f"{donor_active_gen!r} (current fingerprint {donor_fp!r})"
            )
        await donor._ensure_connected()
        async with donor._get_session() as session:
            result = await session.run(
                cast(LiteralString, STALE_DONOR_CONCEPTS_QUERY),
                tenant_id=donor.agent_id,
                doc_ids=doc_ids,
                donor_key=donor_key,
                donor_gen=donor_fp,
            )
            if await result.single() is not None:
                raise ReuseStale(
                    f"the graph donor {donor.agent_id} has stale visible concept generation"
                )
        return donor_fp

    @tenant_write_locked("clone source graph")
    async def clone_source_graph(
        self,
        donor_source: str,
        donor_collection: str,
        donor_chat_id: Optional[str],
        source: str,
        collection_name: str,
        chat_id: Optional[str],
        phase: str,
        expected_hash: Optional[str],
        donor_handler: Optional["GraphRAGHandler"] = None,
        donor_generation: Optional[str] = None,
        source_generation: Optional[str] = None,
    ) -> Optional[Dict[str, int]]:
        """Clone the graph artifacts of ``donor_source`` for ``source``, without extraction.

        Reads the donor through ``donor_handler`` (defaults to ``self``, the same-agent case) and its generation's
        versioned names; writes through ``self`` (the source handler) and the source generation's versioned names.
        Read-only donor queries first: the donor's Document metadata hash must equal ``expected_hash`` (the stored
        chunks hash of the source), otherwise ``ReuseStale`` is raised before any write. The new source's Document
        nodes are created by the embedding phase copy; this method maps the donor documents to them by content and
        chunk position and clones the phase's artifacts (spaCy: entities, MENTIONS/PROVENANCE/RELATED_TO/SIMILAR_TO;
        concept: concept entities, PROVENANCE/RELATED_TO/SIMILAR_TO), preserving the versioned embedding properties
        and relation name of the stored generation. For the spaCy phase the donor's ``spacy_phase_settings`` must
        equal the source's, otherwise ``ReuseStale`` is raised (a donor entry left by different spaCy settings is
        stale). For the concept phase the donor's active concept generation is validated against its fingerprint,
        must equal the source's current fingerprint (otherwise ``ReuseStale``), and only that generation is read;
        the source's concepts are tagged with the source's own fingerprint (never the donor's) and the source marker
        gate must accept it (absent or equal marker; a different marker returns None so the phase processes instead
        of writing invisible concepts). Accepted limitation: technology entities copied from a donor follow the
        donor's technology patterns; saving the source's patterns refreshes them through
        ``refresh_technology_entities``. Returns counts, or None when cloning is not feasible.
        """
        from cat.rabbit_hole.phases import ReuseStale
        from .phases import GRAPH_LLM_PHASE, GRAPH_SPACY_PHASE

        if expected_hash is None:
            return None
        await self._ensure_connected()
        donor = donor_handler or self
        if donor is self:
            if source_generation is None:
                source_generation = (
                    donor_generation if donor_generation is not None else await self._peek_generation()
                )
            if donor_generation is None:
                donor_generation = source_generation
        else:
            if donor_generation is None:
                donor_generation = await donor._peek_generation()
            if source_generation is None:
                source_generation = await self._peek_generation()
        donor_names = donor._versioned_names(donor_generation, donor.agent_id)
        source_names = self._versioned_names(source_generation, self.agent_id)

        donor_docs = await self._read_source_documents(
            donor_source, donor_collection, donor_chat_id, handler=donor,
        )
        if not donor_docs:
            raise ReuseStale(f"the graph donor {donor_source} has no documents")
        donor_hashes = {_stored_metadata(doc.get("metadata")).get("hash") for doc in donor_docs}
        if donor_hashes != {expected_hash}:
            raise ReuseStale(f"the graph donor {donor_source} no longer holds these bytes")
        new_docs = await self._read_source_documents(source, collection_name, chat_id)
        if not new_docs:
            return None
        doc_map = self._map_donor_documents(donor_docs, new_docs)
        if doc_map is None:
            raise ReuseStale(f"the graph donor {donor_source} does not match the documents of {source}")
        donor_key = provenance_key(donor_source, donor_chat_id)
        new_key = provenance_key(source, chat_id)
        if phase == GRAPH_SPACY_PHASE:
            if donor.spacy_phase_settings() != self.spacy_phase_settings():
                raise ReuseStale(
                    f"the graph donor {donor_source} has different spaCy phase settings"
                )
            artifacts = await self._read_spacy_artifacts(
                list(doc_map.keys()), donor_key, donor_names, handler=donor,
            )
            entity_map = self._build_entity_map(
                artifacts["entities"], artifacts["relations"], self.agent_id,
            )
            return await self._write_spacy_clone(
                artifacts, doc_map, new_key, source_names, entity_map,
            )
        if phase == GRAPH_LLM_PHASE:
            source_gen = await self._concept_fingerprint()
            if await self._active_concept_gen(source_gen) != source_gen:
                return None
            donor_gen = await self._donor_concept_generation(
                donor, list(doc_map.keys()), donor_key,
            )
            if donor_gen != source_gen:
                raise ReuseStale(
                    f"the graph donor {donor_source} has concept generation {donor_gen!r} "
                    f"different from the source's {source_gen!r}"
                )
            artifacts = await self._read_concept_artifacts(
                list(doc_map.keys()), donor_key, donor_names, donor_gen, handler=donor,
            )
            entity_map = self._build_entity_map(
                artifacts["entities"], artifacts["relations"], self.agent_id,
            )
            return await self._write_concept_clone(
                artifacts, doc_map, new_key, source_names, entity_map,
                concept_gen=source_gen,
            )
        return None

    def spacy_phase_settings(self) -> Dict[str, Any]:
        """The material settings of the spaCy phase (its tag): the models and the two extraction toggles.

        The concept-relations toggle is here too: turning it off must re-run the spaCy phase, and the LLM phase
        after it purges the concepts it wrote before (it is then ``skipped`` and writes nothing), otherwise the
        concepts extracted before would stay. The technology patterns are left out: saving
        them refreshes the technology entities of every document (``refresh_technology_entities``), so a re-run of
        the phase would repeat that work, and the LLM phase after it. Accepted limitation: technology entities
        copied from a donor follow the donor's technology patterns; saving the source's patterns refreshes them
        through ``refresh_technology_entities``.
        """
        return {
            "spacy_models": dict(sorted((self._spacy_models or {}).items())),
            "entity_extraction": bool(self._enable_entity_extraction),
            "concept_relations": bool(self._enable_concept_relations),
        }

    async def concept_phase_settings(self) -> Dict[str, Any]:
        """The material settings of the LLM phase: the canonical material ``_concept_fingerprint`` hashes.

        Holds the parsed concept/relation definitions, the whitespace-stripped prompt, the agent's LLM identity,
        the concept-relations toggle and every batched-extraction setting (batch/group/cap/split/ranking numbers,
        importance guidance and the batch pipeline version): every one of them changes the extracted concepts, so
        the phase tag and reuse key must move with them. Technology patterns and display-only toggles are not
        material here. Migration impact: existing phase tags, reuse keys and ``concept_gen`` tokens were computed
        without this material and are intentionally invalidated once; affected sources re-run the phase and
        concepts are recomputed under the new fingerprint.
        """
        return {
            "concept_definitions": dict(self._concept_definitions),
            "relation_definitions": dict(self._relation_definitions),
            "concept_relations_prompt": (self._concept_relations_prompt or "").strip(),
            "llm_identity": await self._resolve_agent_llm_identity(),
            "concept_relations": bool(self._enable_concept_relations),
            "concept_extraction_batch_chars": int(self._concept_extraction_batch_chars),
            "concept_extraction_max_batches": int(self._concept_extraction_max_batches),
            "concept_extraction_batch_overlap_chars": int(self._concept_extraction_batch_overlap_chars),
            "concept_extraction_max_concepts_per_batch": int(self._concept_extraction_max_concepts_per_batch),
            "concept_relation_max_per_call": int(self._concept_relation_max_per_call),
            "concept_relation_group_concepts": int(self._concept_relation_group_concepts),
            "concept_relation_group_overlap": int(self._concept_relation_group_overlap),
            "concept_relation_max_calls": int(self._concept_relation_max_calls),
            "concept_extraction_max_output_tokens": int(self._concept_extraction_max_output_tokens),
            "concept_extraction_min_split_chars": int(self._concept_extraction_min_split_chars),
            "concept_extraction_max_split_depth": int(self._concept_extraction_max_split_depth),
            "concept_relation_text_chars": int(self._concept_relation_text_chars),
            "concept_extraction_known_concepts_max": int(self._concept_extraction_known_concepts_max),
            "concept_extraction_progress_ttl_seconds": int(self._concept_extraction_progress_ttl_seconds),
            "concept_importance_guidance": self._concept_importance_guidance,
            "relation_importance_guidance": self._relation_importance_guidance,
            "batch_pipeline_version": CONCEPT_BATCH_PIPELINE_VERSION,
        }

    async def _extract_document_graph(
        self,
        document_id: str,
        content: str,
        metadata: Dict,
    ) -> Optional[Dict[str, List[Dict]]]:
        """Extract entities/mentions/relations for ONE document (NO DB writes).

        Pure extraction: spaCy is CPU-bound and takes no Neo4j locks, so this
        may run concurrently for every chunk of a source. The write is deferred
        to ``_write_source_graph`` (one transaction per source).
        """
        # Which file produced this document? Used for the per-edge provenance
        # list on RELATED_TO relations (None for non-file memories such as
        # episodic points, which are never wiped per-source).
        _doc_source = (metadata or {}).get("source")
        _source_files = [provenance_key(_doc_source, (metadata or {}).get("chat_id"))] if _doc_source else None

        extracted = await self._entity_extractor.extract(
            content, document_id, metadata
        )
        if not extracted.entities:
            return None

        entity_type_map = {e.name: e.type for e in extracted.entities}

        # Build batch payload for entities and mentions in one pass.
        entities_batch = []
        mentions_batch = []
        for entity in extracted.entities:
            entity_id = self._entity_extractor.get_entity_hash(
                entity.name, entity.type, self.agent_id
            )
            entities_batch.append({
                "id":        entity_id,
                "name":      _normalize_entity_name(entity.name),
                "type":      entity.type.value,
                # Serialise to JSON string: Neo4j does not support Map-type
                # node properties (only primitives / arrays are allowed).
                # Accumulated shape {"source_documents": [...],
                # "confidence": <max>} — merged against the node's existing
                # metadata inside _write_graph_plan_in_tx before it is persisted.
                "metadata":  json.dumps({"source_documents": [document_id], "confidence": entity.confidence}),
                "embedding": None,  # populated below when enable_entity_embeddings=True
            })
            mentions_batch.append({
                "doc_id":     document_id,
                "entity_id":  entity_id,
                "confidence": entity.confidence,
            })

        # Batch-embed the entity names in slices of embed_batch_size(), on the
        # core's ingestion lane (part of an ingestion: de-prioritized threads,
        # never the chats' ones). The 1:1 entity/embedding mapping and order are
        # preserved; a failure in any slice leaves every embedding unset.
        if self._enable_entity_embeddings and self._embedder is not None:
            try:
                from cat.rabbit_hole import run_in_ingestion_executor

                batch_size = _embed_batch_size()
                assignments = []
                for start in range(0, len(entities_batch), batch_size):
                    slice_entities = entities_batch[start:start + batch_size]
                    names = [ent["name"] for ent in slice_entities]
                    embeddings = await run_in_ingestion_executor(
                        self._embedder.embed_documents, names
                    )
                    assignments.extend(zip(slice_entities, embeddings))
                for ent, emb in assignments:
                    if self._is_valid_vector(emb):
                        ent["embedding"] = emb
                    else:
                        log.warning(
                            f"[GraphRAG] Skipping entity embedding for {ent['name']}: "
                            "zero or non-finite vector"
                        )
            except Exception as emb_err:
                log.warning(f"[GraphRAG] Entity embedding skipped: {emb_err}")

        # Build and deduplicate relation payload (average weights on collision)
        rel_map: Dict[Tuple, Dict] = {}
        for relation in extracted.relations:
            source_type = entity_type_map.get(relation.source_entity, EntityType.UNKNOWN)
            target_type = entity_type_map.get(relation.target_entity, EntityType.UNKNOWN)
            source_id = self._entity_extractor.get_entity_hash(
                relation.source_entity, source_type, self.agent_id
            )
            target_id = self._entity_extractor.get_entity_hash(
                relation.target_entity, target_type, self.agent_id
            )
            if not source_id or not target_id or source_id == target_id:
                continue
            key = (source_id, target_id, relation.relation_type)
            if key in rel_map:
                rel_map[key]["weight"] = (rel_map[key]["weight"] + relation.weight) / 2
            else:
                rel_map[key] = {
                    "source_id": source_id,
                    "target_id": target_id,
                    "rel_type":  relation.relation_type,
                    "weight":    relation.weight,
                    "source_files": _source_files,
                }

        return {
            "entities": entities_batch,
            "mentions": mentions_batch,
            "relations": list(rel_map.values()),
        }

    @tenant_write_locked("write source graph")
    async def _write_source_graph(
        self,
        entities: List[Dict],
        mentions: List[Dict],
        relations: List[Dict],
        operation: str = "write source graph",
    ) -> int:
        """Write ONE source's graph in ONE transaction (sequential above guard).

        Extraction stays parallel and lock-free; this is the single serialised
        writer. ``source_graph_writer.write_source_graph`` deduplicates the
        accumulated chunks (entities by id, relations by
        ``(source_id, target_id, rel_type)``) and plans the transaction(s).
        Below ``GRAPH_WRITE_BATCH_MAX_ITEMS`` that is exactly one transaction;
        above it, transactions run strictly one after another, never concurrent.
        """
        if not entities and not relations:
            return 0

        async def _execute_plan(plan: Dict[str, List[Dict]]) -> None:
            async with self._get_session() as session:
                await session.execute_write(
                    lambda tx: self._write_graph_plan_in_tx(tx, plan)
                )

        async def _execute_with_retry(plan: Dict[str, List[Dict]]) -> None:
            # ``with_transient_retry`` stays the INNER layer of each batch.
            await with_transient_retry(
                lambda: _execute_plan(plan),
                operation=operation,
            )

        count = await write_source_graph(
            entities,
            mentions,
            relations,
            _execute_with_retry,
            max_items=GRAPH_WRITE_BATCH_MAX_ITEMS,
        )
        log.debug(
            f"[GraphRAG] Source graph written in {count} transaction(s) "
            f"({len(entities)} entities, {len(relations)} relations): {operation}"
        )
        return count

    async def _write_graph_plan_in_tx(self, tx, plan: Dict[str, List[Dict]]) -> None:
        """Execute one planned transaction body (entities+mentions+relations)."""
        entity_embedding_prop = self._names["entity_embedding_prop"]
        entities = plan["entities"]
        mentions = plan["mentions"]
        relations = plan["relations"]

        if entities:
            # Metadata accumulation inside the write transaction: read each
            # entity's existing metadata, merge the incoming (already deduped
            # across chunks) payload and let ON CREATE / ON MATCH persist the
            # accumulated {"source_documents": [...], "confidence": <max>}.
            meta_result = await tx.run(
                cast(
                    LiteralString,
                    """
                    UNWIND $ids AS id
                    MATCH (e:Entity {id: id, tenant_id: $tenant_id})
                    RETURN id AS id, e.metadata AS metadata
                    """,
                ),
                ids=[ent["id"] for ent in entities],
                tenant_id=self.agent_id,
            )
            existing_metadata = {
                rec["id"]: rec["metadata"]
                async for rec in meta_result
            }
            for ent in entities:
                ent["metadata"] = json.dumps(
                    _merge_entity_metadata(
                        existing_metadata.get(ent["id"]),
                        json.loads(ent["metadata"]),
                    )
                )

            await tx.run(
                cast(
                    LiteralString,
                    f"""
                    UNWIND $entities AS ent
                    MERGE (e:Entity {{id: ent.id, tenant_id: $tenant_id}})
                    ON CREATE SET
                        e.name       = ent.name,
                        e.type       = ent.type,
                        e.types      = [ent.type],
                        e.created_at = datetime(),
                        e.metadata   = ent.metadata,
                        e.{entity_embedding_prop} = ent.embedding
                    ON MATCH SET
                        e.last_seen  = datetime(),
                        e.name       = ent.name,
                        e.types      = CASE WHEN ent.type IN coalesce(e.types, [])
                            THEN e.types ELSE coalesce(e.types, []) + ent.type END,
                        e.metadata   = ent.metadata,
                        e.{entity_embedding_prop} = CASE WHEN ent.embedding IS NOT NULL
                            THEN ent.embedding ELSE e.{entity_embedding_prop} END
                    REMOVE e.concept_gen, e.concept_gen_active
                    """,
                ),
                entities=entities,
                tenant_id=self.agent_id,
            )

        if mentions:
            # MENTIONS and PROVENANCE are per (document, entity): the document
            # id rides in each mention so one transaction can cover every chunk
            # of the source.
            await tx.run(
                cast(
                    LiteralString,
                    """
                    UNWIND $mentions AS m
                    MATCH (d:Document {id: m.doc_id, tenant_id: $tenant_id})
                    MATCH (e:Entity {id: m.entity_id, tenant_id: $tenant_id})
                    MERGE (d)-[r:MENTIONS]->(e)
                    ON CREATE SET r.created_at  = datetime(), r.confidence = m.confidence
                    ON MATCH SET  r.last_seen   = datetime(), r.confidence = m.confidence
                    """,
                ),
                mentions=mentions,
                tenant_id=self.agent_id,
            )
            await tx.run(
                cast(
                    LiteralString,
                    """
                    UNWIND $mentions AS m
                    MATCH (d:Document {id: m.doc_id, tenant_id: $tenant_id})
                    MATCH (e:Entity {id: m.entity_id, tenant_id: $tenant_id})
                    MERGE (d)-[:PROVENANCE]->(e)
                    SET e.tracked_by_provenance = true
                    """,
                ),
                mentions=mentions,
                tenant_id=self.agent_id,
            )

        if relations:
            await tx.run(
                cast(
                    LiteralString,
                    """
                    UNWIND $relations AS rel
                    MATCH (s:Entity {id: rel.source_id, tenant_id: $tenant_id})
                    MATCH (t:Entity {id: rel.target_id, tenant_id: $tenant_id})
                    MERGE (s)-[r:RELATED_TO {type: rel.rel_type}]->(t)
                    ON CREATE SET
                        r.weight = rel.weight,
                        r.created_at = datetime(),
                        r.source_files = rel.source_files
                    ON MATCH SET
                        r.weight = (r.weight + rel.weight) / 2,
                        r.source_files = CASE
                            WHEN rel.source_files IS NULL THEN r.source_files
                            WHEN r.source_files IS NULL THEN rel.source_files
                            ELSE [x IN r.source_files WHERE NOT x IN rel.source_files] + rel.source_files
                        END
                    """,
                ),
                relations=relations,
                tenant_id=self.agent_id,
            )

    @tenant_write_locked("refresh technology entities")
    async def refresh_technology_entities(self, tenant_id: str) -> None:
        """
        Refreshes the Technology-entity subgraph for a single tenant.

        Re-runs ``extract_technologies_regex`` (pure regex — no spaCy NER) over
        the stored ``Document`` contents of *tenant_id* and reconciles the
        graph: MERGE Technology entities + MENTIONS edges for newly matched
        terms, delete MENTIONS edges to Technology entities that are no longer
        matched, and prune Technology Entity nodes that lost their last MENTION.

        The tenant's Documents are keyset-paged (``d.id > $last_id ORDER BY d.id
        LIMIT $batch``, ``batch=point_batch_size()``): each page's regex terms
        and entity/mention reconcile queries run in one transaction per page
        (the metadata merge is an idempotent union/max and the stale-mention
        removal is per-document), then the orphan cleanup runs once at the end.

        Graph-only: no re-ingest, no re-embed, no full wipe. Idempotent —
        re-running with the same patterns is a no-op. All queries are filtered
        by ``tenant_id`` so other agents' graphs are never touched.
        """
        if not self._entity_extractor:
            return

        # Sync the versioned names with the CURRENT generation before writing
        # the entity embedding property (a concurrent re-embed swap may have
        # flipped the Epoch token since __init__).
        gen = await self._read_generation(tenant_id)
        names = self._versioned_names(gen, tenant_id)
        if tenant_id == self.agent_id and (gen != self._generation or not self._names):
            self._rebuild_for_generation(gen, tenant_id)

        # 4. Write in a managed write transaction per page (auto-retried by the
        #    driver on TransientError), capped by the shared write semaphore.
        batch_entity_query = f"""
        UNWIND $entities AS ent
        MERGE (e:Entity {{id: ent.id, tenant_id: $tenant_id}})
        ON CREATE SET
            e.name       = ent.name,
            e.type       = ent.type,
            e.types      = [ent.type],
            e.created_at = datetime(),
            e.metadata   = ent.metadata,
            e.{names["entity_embedding_prop"]} = ent.embedding
        ON MATCH SET
            e.last_seen  = datetime(),
            e.name       = ent.name,
            e.type       = coalesce(e.type, ent.type),
            e.types      = CASE
                WHEN e.types IS NULL THEN [ent.type]
                WHEN ent.type IN e.types THEN e.types
                ELSE e.types + ent.type
            END,
            e.metadata   = ent.metadata,
            e.{names["entity_embedding_prop"]} = CASE WHEN ent.embedding IS NOT NULL
                THEN ent.embedding ELSE e.{names["entity_embedding_prop"]} END
        """

        batch_mention_query = """
        UNWIND $mentions AS m
        MATCH (d:Document {id: m.doc_id, tenant_id: $tenant_id})
        MATCH (e:Entity {id: m.entity_id, tenant_id: $tenant_id})
        MERGE (d)-[r:MENTIONS]->(e)
        ON CREATE SET r.created_at  = datetime(), r.confidence = m.confidence
        ON MATCH SET  r.last_seen   = datetime(), r.confidence = m.confidence
        """

        # File-provenance edges for the (re-)matched Technology entities, so
        # they participate in the per-source deletion cascade like NER/CONCEPT
        # entities do.
        batch_provenance_query = """
        UNWIND $mentions AS m
        MATCH (d:Document {id: m.doc_id, tenant_id: $tenant_id})
        MATCH (e:Entity {id: m.entity_id, tenant_id: $tenant_id})
        MERGE (d)-[:PROVENANCE]->(e)
        SET e.tracked_by_provenance = true
        """

        # Remove MENTIONS edges from each doc to Technology entities that are no
        # longer matched by the current patterns. Membership-aware: entities
        # whose primary type is TECHNOLOGY OR whose types[] already carry
        # TECHNOLOGY are touched — merged concept-owned tech nodes included;
        # other entity types (and their MENTIONS) are preserved.
        delete_stale_mentions_query = """
        UNWIND $doc_terms AS d
        MATCH (doc:Document {id: d.doc_id, tenant_id: $tenant_id})
        MATCH (doc)-[r:MENTIONS]->(e:Entity {tenant_id: $tenant_id})
        WHERE (e.type = 'TECHNOLOGY' OR 'TECHNOLOGY' IN e.types)
          AND NOT e.id IN d.entity_ids
        DELETE r
        """

        # Prune Technology Entity nodes that lost their last MENTION (mirrors the
        # orphan logic in _drop_tenant_data_in_session). Membership-aware like
        # the stale-mention deletion, and provenance-guarded: a node that still
        # carries a PROVENANCE edge (e.g. a merged concept-owned node) is NEVER
        # deleted by this refresh — only genuinely tech-owned nodes without
        # provenance are pruned.
        prune_orphan_tech_query = """
        MATCH (e:Entity {tenant_id: $tenant_id})
        WHERE (e.type = 'TECHNOLOGY' OR 'TECHNOLOGY' IN e.types)
          AND NOT (e)<-[:MENTIONS]-()
          AND NOT (e)<-[:PROVENANCE]-()
        DETACH DELETE e
        """

        batch_size = _point_batch_size()
        last_id: Optional[str] = None
        any_docs = False
        total_entities = 0
        total_mentions = 0
        # The all-at-once refresh contributed the FIRST document that mentioned
        # an entity to its fresh metadata (``setdefault``); remember it across
        # pages so the per-page metadata merges stay idempotent and converge to
        # the same final metadata.
        first_doc_by_entity: Dict[str, str] = {}

        while True:
            # 1. Keyset-page the tenant's stored Documents (content = page_content).
            async with self._neo4j_write_semaphore:
                async with self._get_session() as session:
                    result = await session.run(
                        cast(
                            LiteralString,
                            """
                            MATCH (d:Document {tenant_id: $tenant_id})
                            WHERE d.id IS NOT NULL AND ($last_id IS NULL OR d.id > $last_id)
                            RETURN d.id AS id, d.content AS content
                            ORDER BY d.id
                            LIMIT $batch
                            """,
                        ),
                        tenant_id=tenant_id,
                        last_id=last_id,
                        batch=batch_size,
                    )
                    docs = [
                        (record["id"], record["content"] or "")
                        async for record in result
                    ]
            if not docs:
                break
            any_docs = True

            # 2. Re-run the regex technology extraction per document (no spaCy).
            #    Terms are deduplicated per doc (a term may match several patterns).
            doc_terms: Dict[str, List[str]] = {}
            for doc_id, content in docs:
                seen: set = set()
                unique: List[str] = []
                for term in self._entity_extractor.extract_technologies_regex(content):
                    # Fully-normalized name (lower + strip + leading-article strip):
                    # the EXACT string the name-only entity hash is computed over,
                    # so the stored `name` always equals the identity input.
                    name = _normalize_entity_name(term.name)
                    if name not in seen:
                        seen.add(name)
                        unique.append(name)
                doc_terms[doc_id] = unique

            # 3. Build the page's batch payloads (entity nodes + MENTIONS edges +
            #    per-doc current entity-id sets for stale-edge removal).
            entities_batch: List[Dict] = []
            mentions_batch: List[Dict] = []
            doc_terms_payload: List[Dict] = []
            entities_by_id: Dict[str, Dict] = {}
            mentions_seen: set = set()
            for doc_id, terms in doc_terms.items():
                entity_ids: List[str] = []
                for term in terms:
                    entity_id = self._entity_extractor.get_entity_hash(
                        term, EntityType.TECHNOLOGY, tenant_id
                    )
                    entity_ids.append(entity_id)
                    first_doc = first_doc_by_entity.setdefault(entity_id, doc_id)
                    entities_by_id.setdefault(entity_id, {
                        "id":        entity_id,
                        "name":      term,
                        "type":      EntityType.TECHNOLOGY.value,
                        # Serialise to JSON string: Neo4j does not support Map-type
                        # node properties (only primitives / arrays are allowed).
                        # Unified metadata shape (source_documents + confidence) —
                        # merged with the node's existing metadata inside the write
                        # transaction below (dedup union + running max confidence).
                        "metadata":  json.dumps({
                            "source_documents": [first_doc],
                            "confidence": 0.85,
                        }),
                        "embedding": None,  # no re-embed during a terminology refresh
                    })
                    mention_key = (doc_id, entity_id)
                    if mention_key not in mentions_seen:
                        mentions_seen.add(mention_key)
                        mentions_batch.append({
                            "doc_id":     doc_id,
                            "entity_id":  entity_id,
                            "confidence": 0.85,
                        })
                doc_terms_payload.append({
                    "doc_id":     doc_id,
                    "entity_ids": sorted(set(entity_ids)),
                })

            entities_batch = sorted(entities_by_id.values(), key=lambda e: e["id"])
            mentions_batch.sort(key=lambda m: (m["doc_id"], m["entity_id"]))

            async def _write_page(
                tx,
                entities_batch=entities_batch,
                mentions_batch=mentions_batch,
                doc_terms_payload=doc_terms_payload,
            ):
                if entities_batch:
                    # Metadata accumulation (same in-tx pattern as the extractor
                    # path): read the nodes' current metadata, merge each fresh
                    # per-document contribution (source_documents dedup union +
                    # running max confidence) and write the merged JSON back in the
                    # batch MERGE below.
                    existing_metadata: Dict[str, str] = {}
                    result = await tx.run(
                        cast(
                            LiteralString,
                            """
                            UNWIND $ids AS eid
                            MATCH (e:Entity {id: eid, tenant_id: $tenant_id})
                            RETURN e.id AS id, e.metadata AS metadata
                            """,
                        ),
                        ids=[ent["id"] for ent in entities_batch],
                        tenant_id=tenant_id,
                    )
                    async for record in result:
                        existing_metadata[record["id"]] = record["metadata"]
                    for ent in entities_batch:
                        ent["metadata"] = json.dumps(
                            _merge_entity_metadata(
                                existing_metadata.get(ent["id"]),
                                json.loads(ent["metadata"]),
                            )
                        )
                    await tx.run(
                        cast(LiteralString, batch_entity_query),
                        entities=entities_batch,
                        tenant_id=tenant_id,
                    )
                if mentions_batch:
                    await tx.run(
                        cast(LiteralString, batch_mention_query),
                        mentions=mentions_batch,
                        tenant_id=tenant_id,
                    )
                    await tx.run(
                        cast(LiteralString, batch_provenance_query),
                        mentions=mentions_batch,
                        tenant_id=tenant_id,
                    )
                await tx.run(
                    cast(LiteralString, delete_stale_mentions_query),
                    doc_terms=doc_terms_payload,
                    tenant_id=tenant_id,
                )

            async def _write_all(_write_page=_write_page):
                async with self._neo4j_write_semaphore:
                    async with self._get_session() as session:
                        await session.execute_write(_write_page)

            await with_transient_retry(
                _write_all,
                operation=f"refresh technology entities for tenant {tenant_id}",
            )
            total_entities += len(entities_batch)
            total_mentions += len(mentions_batch)
            if len(docs) < batch_size:
                break
            last_id = docs[-1][0]

        if not any_docs:
            return

        # 5. Final orphan cleanup once, after every page was reconciled.
        async def _prune_tx(tx):
            await tx.run(
                cast(LiteralString, prune_orphan_tech_query),
                tenant_id=tenant_id,
            )

        async def _prune_all():
            async with self._neo4j_write_semaphore:
                async with self._get_session() as session:
                    await session.execute_write(_prune_tx)

        await with_transient_retry(
            _prune_all,
            operation=f"refresh technology entities for tenant {tenant_id}",
        )

        log.info(
            f"[GraphRAG] Refreshed Technology entities for tenant_id={tenant_id} "
            f"({total_entities} entities, {total_mentions} mentions)"
        )

    @tenant_write_locked("recompute provenance")
    async def recompute_provenance(self, tenant_id: str | None = None) -> None:
        """One-time backfill of provenance metadata for legacy (pre-migration) data.

        Idempotent migration for tenants whose entities/relations were created
        before the PROVENANCE / ``source_files`` tracking existed. It derives
        the missing metadata from the graph itself — NO re-ingest, NO re-embed,
        NO LLM calls:

          Phase A (one query): create ``(Document)-[:PROVENANCE]->(Entity)``
            edges from the existing ``MENTIONS`` edges and set
            ``tracked_by_provenance`` on the entities (legacy documents
            already carry MENTIONS from the original ingestion).
          Phase B (python): backfill ``source_files`` on ``RELATED_TO`` edges
            that lack it, derived from the source files of the documents that
            MENTION BOTH endpoints (the same co-mention signal that produced
            the relation).
          Phase C (one query): unprovenanced ``CONCEPT`` entities (they never
            receive MENTIONS edges) are linked as provenance of the documents
            whose content mentions their name (>= 3 chars, to keep the match
            meaningful).

        Finally sets the ``provenance_reconciled`` marker on every Collection
        of the tenant, so subsequent boots skip it with a single count query.
        Safe to run at boot for every agent — self-skips non-legacy tenants.
        """
        tenant_id = tenant_id or self.agent_id
        await self._ensure_connected()

        # ── Fast-path: already reconciled → single cheap count → skip ──
        async with self._get_session() as session:
            result = await session.run(
                cast(
                    LiteralString,
                    """
                    MATCH (c:Collection {tenant_id: $tenant_id})
                    RETURN count(c) AS total,
                           sum(CASE WHEN c.provenance_reconciled = true THEN 1 ELSE 0 END) AS done
                    """,
                ),
                tenant_id=tenant_id,
            )
            rec = await result.single()
            total = rec["total"] if rec else 0
            done = rec["done"] if rec else 0
            if total == 0:
                log.debug(f"[GraphRAG] Provenance: no collections for {tenant_id}, skip")
                return
            if done == total:
                log.debug(f"[GraphRAG] Provenance already reconciled for {tenant_id}")
                return

        # ── Phase A: derive PROVENANCE edges from existing MENTIONS ──────
        try:
            async with self._neo4j_write_semaphore:
                async with self._get_session() as session:
                    await session.run(
                        cast(
                            LiteralString,
                            """
                            MATCH (d:Document {tenant_id: $tenant_id})-[:MENTIONS]->(e:Entity {tenant_id: $tenant_id})
                            MERGE (d)-[:PROVENANCE]->(e)
                            SET e.tracked_by_provenance = true
                            """,
                        ),
                        tenant_id=tenant_id,
                    )

                    # ── Phase C: CONCEPT entities ← documents citing their name ──
                    await session.run(
                        cast(
                            LiteralString,
                            """
                            MATCH (e:Entity {tenant_id: $tenant_id, type: 'CONCEPT'})
                            WHERE NOT (e)<-[:PROVENANCE]-()
                            WITH e, toLower(e.name) AS lname
                            WHERE size(lname) >= 3
                            MATCH (d:Document {tenant_id: $tenant_id})
                            WHERE toLower(d.content) CONTAINS lname
                            MERGE (d)-[:PROVENANCE]->(e)
                            SET e.tracked_by_provenance = true
                            """,
                        ),
                        tenant_id=tenant_id,
                    )

        except Exception as e:
            log.error(f"[GraphRAG] Provenance phases A/C failed for {tenant_id}: {e}")
            return

        # ── Phase B: backfill source_files on legacy RELATED_TO edges ─────
        try:
            async with self._get_session() as session:
                result = await session.run(
                    cast(
                        LiteralString,
                        """
                        MATCH (s:Entity {tenant_id: $tenant_id})-[r:RELATED_TO]->(t:Entity {tenant_id: $tenant_id})
                        WHERE r.source_files IS NULL
                        RETURN s.id AS s, t.id AS t
                        """,
                    ),
                    tenant_id=tenant_id,
                )
                legacy_edges = [(rec["s"], rec["t"]) async for rec in result]

            if legacy_edges:
                async with self._get_session() as session:
                    # Document id → source file (metadata is a JSON string).
                    result = await session.run(
                        cast(
                            LiteralString,
                            """
                            MATCH (d:Document {tenant_id: $tenant_id})
                            RETURN d.id AS id, d.metadata AS metadata
                            """,
                        ),
                        tenant_id=tenant_id,
                    )
                    doc_sources: Dict[str, str] = {}
                    async for rec in result:
                        try:
                            meta = json.loads(rec["metadata"])
                            src = meta.get("source")
                            if src:
                                doc_sources[rec["id"]] = provenance_key(str(src), meta.get("chat_id"))
                        except (TypeError, ValueError):
                            continue  # metadata not a JSON string / unparsable

                    # Entity id → set of documents that MENTION it.
                    result = await session.run(
                        cast(
                            LiteralString,
                            """
                            MATCH (d:Document {tenant_id: $tenant_id})-[:MENTIONS]->(e:Entity {tenant_id: $tenant_id})
                            RETURN d.id AS did, e.id AS eid
                            """,
                        ),
                        tenant_id=tenant_id,
                    )
                    entity_docs: Dict[str, set] = {}
                    async for rec in result:
                        entity_docs.setdefault(rec["eid"], set()).add(rec["did"])

                # Provenance of an edge = files of the docs mentioning both ends.
                edge_payload = []
                for s_id, t_id in legacy_edges:
                    common = entity_docs.get(s_id, set()) & entity_docs.get(t_id, set())
                    files = sorted({doc_sources[did] for did in common if did in doc_sources})
                    if files:
                        edge_payload.append({"s": s_id, "t": t_id, "files": files})
                edge_payload.sort(key=lambda e: (e["s"], e["t"]))  # lock ordering

                if edge_payload:
                    async with self._neo4j_write_semaphore:
                        async with self._get_session() as session:
                            await session.run(
                                cast(
                                    LiteralString,
                                    """
                                    UNWIND $edges AS e
                                    MATCH (s:Entity {id: e.s, tenant_id: $tenant_id})-[r:RELATED_TO]->(t:Entity {id: e.t, tenant_id: $tenant_id})
                                    WHERE r.source_files IS NULL
                                    SET r.source_files = e.files
                                    """,
                                ),
                                edges=edge_payload,
                                tenant_id=tenant_id,
                            )
                    log.info(
                        f"[GraphRAG] Provenance: backfilled source_files on "
                        f"{len(edge_payload)} RELATED_TO edges for {tenant_id}"
                    )
        except Exception as e:
            log.error(f"[GraphRAG] Provenance phase B failed for {tenant_id}: {e}")
            return

        # ── Mark the tenant as reconciled ────────────────────────────────
        try:
            async with self._neo4j_write_semaphore:
                async with self._get_session() as session:
                    await session.run(
                        cast(
                            LiteralString,
                            """
                            MATCH (c:Collection {tenant_id: $tenant_id})
                            SET c.provenance_reconciled = true
                            """,
                        ),
                        tenant_id=tenant_id,
                    )
            log.info(f"[GraphRAG] Provenance reconciled for tenant_id={tenant_id}")
        except Exception as e:
            log.error(f"[GraphRAG] Provenance marker failed for {tenant_id}: {e}")

    @retry_on_generation_change
    @tenant_write_locked("create similarity relationships")
    async def _create_similarity_relationships(self, point_id: str, vector: List[float], collection_name: str):
        """
        Creates bidirectional SIMILAR_TO relationships between similar documents.

        Both directions (a→b and b→a) are stored so graph traversal never misses
        a link regardless of the direction used by future queries.
        A single UNWIND query replaces the previous one-round-trip-per-document loop.

        Versioned (todo 11, P4): the vector index and the SIMILAR_TO relation
        name are suffixed with the current generation token; the whole method
        is re-run once by the decorator if the generation flips mid-run.
        """
        # ── Guard: reject zero / non-finite vectors before hitting Neo4j ──────
        if not self._is_valid_vector(vector):
            log.warning(
                f"[GraphRAG] Skipping similarity search for {point_id}: "
                "vector has zero or non-finite L2-norm."
            )
            return

        try:
            # Read phase — auto-commit, read-only, no write locks acquired.
            similar = await self._run_cached(
                "find_similar",
                self._generation,
                {
                    "collection_name": collection_name,
                    "tenant_id": self.agent_id,
                    "vector": vector,
                    "point_id": point_id,
                    "threshold": self._vector_similarity_threshold,
                },
                tenant_id=self.agent_id,
            )

            if not similar:
                log.debug(f"No similar documents found for {point_id}")
                return

            # Sort by document id so every concurrent writer acquires
            # node relationship-group locks in the same order, breaking
            # circular wait chains between writers.
            similar.sort(key=lambda s: s["id"])

            # Write phase — plain auto-commit session.run (no managed
            # transaction), so transient errors (e.g. DeadlockDetected) are
            # retried explicitly by with_transient_retry. The semaphore caps
            # concurrent writers to reduce contention.
            async def _write_similarity():
                async with self._neo4j_write_semaphore:
                    async with self._get_session() as session:
                        await session.run(
                            cast(
                                LiteralString,
                                self._compile_query(
                                    "create_similar_rel", self._generation, self.agent_id
                                ),
                            ),
                            similar=similar,
                            point_id=point_id,
                        )

            await with_transient_retry(
                _write_similarity,
                operation=f"create similarity relationships for {point_id}",
            )

            log.debug(f"Created {len(similar) * 2} similarity relationships for {point_id}")

        except Exception as e:
            log.error(f"Failed to create similarity relationships: {e}")
            raise

    async def add_points_to_tenant(
        self, collection_name: str, points: List[PointStruct]
    ) -> UpdateResult:
        await self._ensure_connected()

        operation_id = random.randint(1, 100000)

        if points:
            await self._ensure_current_embedder()

        routes = await self._graph_routes(collection_name, [(p.payload or {}).get("metadata") or {} for p in points])

        # Discriminate the legacy EMPTY-VECTOR STAGING PASS, not vector validity: that pass wrote every point with
        # ``vector={}`` and owns no graph, while the ``embedding`` pass (real vectors or payload-only) owns it. The
        # phase read is cached per (source, chat, empty-mapping) scope, not per point; the empty-mapping signal is
        # per point and never appears on the current core's single-write path (see ``_is_empty_mapping``).
        staging_cache: Dict[Tuple[Optional[str], Optional[str], bool], bool] = {}
        staging_flags: List[bool] = []
        for point in points:
            meta = (point.payload or {}).get("metadata", {}) or {}
            key = (meta.get("source"), meta.get("chat_id"), self._is_empty_mapping(point.vector))
            if key not in staging_cache:
                staging_cache[key] = await self._is_empty_vector_staging_pass(
                    meta.get("source"), meta, point.vector
                )
            staging_flags.append(staging_cache[key])

        # Build the Document rows of this call (per-point guards preserved) and write them in UNWIND slices of
        # ``point_batch_size()``: the core's embedding phase calls this method once per embedding batch.
        rows: List[Dict[str, Any]] = []
        for index, (point, is_staging) in enumerate(zip(points, staging_flags)):
            metadata = (point.payload or {}).get("metadata", {}) or {}
            content = (point.payload or {}).get("page_content", "")
            point_id = str(point.id)
            if not content or not content.strip():
                log.warning(
                    f"[GraphRAG] Skipping point {point_id}: content is empty or whitespace-only. "
                    "Check the document splitter / loader upstream."
                )
                continue
            vector_list = list(point.vector)
            vector_valid = self._is_valid_vector(vector_list)
            if not vector_valid:
                self._log_zero_norm(point_id, metadata, index)
            rows.append({
                "id": point_id,
                "content": content,
                "metadata": json.dumps(_document_metadata(metadata)),
                "vector": vector_list,
                "vector_valid": vector_valid,
                "metadata_dict": metadata,
                "route": routes[_route_key(metadata)],
                "point_index": index,
                "is_staging": is_staging,
            })

        created_rows: List[Dict[str, Any]] = []
        if rows:
            batch_size = _point_batch_size()
            for start in range(0, len(rows), batch_size):
                created_rows.extend(
                    await self._write_document_rows(collection_name, rows[start:start + batch_size])
                )

        for row in created_rows:
            if row["vector_valid"] and row["route"] == _ROUTE_SIMILARITY:
                self._spawn_similarity_task(
                    row["id"], row["vector"], collection_name, row["metadata_dict"]
                )

        self._pending_entity_tasks = [t for t in self._pending_entity_tasks if not t.done()]

        # Derived structure graph (SourceFile / NEXT / Section / ...). The
        # entity and concept graph is built by the graph phases (phases.py).
        # a knowledge base file and a chat file with the same name are two sources: two structures
        # A source whose every point belongs to the legacy staging pass builds no graph at all.
        sources: Dict[Tuple[str, Optional[str]], List[PointStruct]] = {}
        staging_by_source: Dict[Tuple[str, Optional[str]], List[bool]] = {}
        for point, is_staging in zip(points, staging_flags):
            meta = (point.payload or {}).get("metadata", {}) or {}
            src = meta.get("source")
            if src:
                key = (src, meta.get("chat_id"))
                sources.setdefault(key, []).append(point)
                staging_by_source.setdefault(key, []).append(is_staging)
        for (source, chat_id), src_points in sources.items():
            if all(staging_by_source[(source, chat_id)]):
                continue
            # The ingestion/reindex embedding route (``_ROUTE_PHASE``) builds the derived graph ONCE after the last
            # batch: the core calls ``finalize_source_graph`` after every batch is stored and the stale points are
            # gone. Every other route (outside writes, memory API, mixed/unknown) keeps the per-call build.
            non_staging_routes = {
                routes[_route_key((point.payload or {}).get("metadata") or {})]
                for point, is_staging in zip(src_points, staging_by_source[(source, chat_id)])
                if not is_staging
            }
            if non_staging_routes == {_ROUTE_PHASE}:
                continue
            await self.create_derived_graph_for_source(
                source, src_points, chat_id, collection_name=collection_name
            )

        await self._after_outside_writes(collection_name, routes)
        return UpdateResult(status="completed", operation_id=operation_id)

    async def _graph_routes(
        self, collection_name: str, metadatas: List[Dict]
    ) -> Dict[Tuple[Optional[str], Optional[str]], str]:
        """How the graph of each source of a write gets built, by the source's state row (core
        ``cat.db.cruds.ingestions``):

        - the source's ingestion is writing (row ``processing`` or ``reindexing`` on the embedding phase):
          ``_ROUTE_PHASE``, the extraction tasks the spaCy phase joins;
        - the source has a row but no ingestion runs (e.g. a cloned agent, completed or in error, a vector-database
          transfer): ``_ROUTE_RESUME``, its graph phases are made due and the plugin's worker reruns them through the
          core (the automatic resume covers a completed row if the pod dies first);
        - no row (e.g. a memory dump, ``store_documents``, the memory API, whose source is the user by default):
          ``_ROUTE_JOB``, the worker rebuilds the graph of the whole source (a burst of writes once);
        - no source (no graph phase ever runs for it): ``_ROUTE_SIMILARITY``, its similarity edges only;
        - the procedures (not knowledge, never in the graph): ``_ROUTE_NONE``, nothing.
        """
        from cat.db.cruds import ingestions as crud_ingestions

        routes: Dict[Tuple[Optional[str], Optional[str]], str] = {}
        for metadata in metadatas:
            key = _route_key(metadata)
            if key in routes:
                continue
            if collection_name == str(VectorMemoryType.PROCEDURAL):
                routes[key] = _ROUTE_NONE
                continue
            if key[0] is None:
                routes[key] = _ROUTE_SIMILARITY
                continue
            row = await crud_ingestions.get_status(self.agent_id, key[1], key[0])
            if row is None:
                routes[key] = _ROUTE_JOB
            elif row.get("status") in ("processing", "reindexing") and row.get("phase") == "embedding":
                routes[key] = _ROUTE_PHASE
            else:
                routes[key] = _ROUTE_RESUME
        return routes

    async def _after_outside_writes(
        self, collection_name: str, routes: Dict[Tuple[Optional[str], Optional[str]], str]
    ) -> None:
        """Get the graph of the sources written outside their ingestion built (see ``_graph_routes``).

        During a transfer to another vector database (recorded by the core) the sources with a row are left to the
        transfer: a change of their row would make the core embed them again after the copy (it re-embeds the rows
        updated since the start), and the transfer hook rebuilds their graph once the copy is done
        (``main._rebuild_graph_after_transfer``)."""
        from cat.db.cruds import ingestions as crud_ingestions

        if any(route == _ROUTE_RESUME for route in routes.values()):
            try:
                transferring = await crud_ingestions.get_vector_transfer(self.agent_id) is not None
            except Exception as e:  # noqa: BLE001 - not known: the graph is made due (worst case: embedded again)
                log.warning(f"[GraphRAG] Could not read the vector transfer of {self.agent_id}: {e}")
                transferring = False
        else:
            transferring = False
        for (source, chat_id), route in routes.items():
            if route == _ROUTE_RESUME:
                if transferring:
                    continue

                from .phases import GRAPH_LLM_PHASE, GRAPH_SPACY_PHASE

                # state first: if this pod dies before the rebuild, the automatic resume finds the phases due
                try:
                    await crud_ingestions.reset_phase_entries(
                        self.agent_id, chat_id, source, [GRAPH_SPACY_PHASE, GRAPH_LLM_PHASE],
                    )
                except Exception as e:  # noqa: BLE001 - the points are stored: their graph waits for a later rebuild
                    log.warning(f"[GraphRAG] Could not make the graph of '{source}' due again: {e}")
                    continue
                _schedule_outside_work(self.agent_id, collection_name, source, chat_id, route)
            elif route == _ROUTE_JOB:
                _schedule_outside_work(self.agent_id, collection_name, source, chat_id, route)

    async def _system_embedder(self) -> Optional[Embeddings]:
        """The embedder of the system (embedders are system-level), or None when it cannot be resolved."""
        try:
            from cat.looking_glass.bill_the_lizard import BillTheLizard

            return await BillTheLizard().embedder()
        except Exception as e:  # noqa: BLE001 - keep the injected one
            log.warning(f"[GraphRAG] Could not resolve the system embedder: {e}")
            return None

    async def _refresh_system_embedder(self) -> None:
        """Adopt the current system embedder; keep the injected one when it cannot be resolved."""
        embedder = await self._system_embedder()
        if embedder is not None:
            self._embedder = embedder

    async def _ensure_current_embedder(self) -> None:
        """Before any entity extraction: the entities are embedded with ``self._embedder``, which must be the CURRENT
        system embedder. No hook injects it outside the parsing and the recall, while both extraction paths run
        without them: the ``embedding`` phase (an embedder change, a resume) and a spaCy phase re-run on a fresh
        handler (a settings change, a resume). A no-op when the entities are not embedded."""
        if self._enable_entity_extraction and self._enable_entity_embeddings:
            await self._refresh_system_embedder()

    @tenant_write_locked("delete tenant points")
    async def delete_tenant_points(self, collection_name: str, metadata: Dict | None = None) -> UpdateResult:
        await self._ensure_connected()
        # The source is being deleted: any pending extraction result for it is
        # irrelevant (the chunks and their artifacts are going away).
        self._drop_source_tasks((metadata or {}).get("source"), (metadata or {}).get("chat_id"))

        operation_id = random.randint(1, 100000)

        conditions: List[str] = []
        params: Dict = {"tenant_id": self.agent_id, "collection_name": collection_name}

        if metadata:
            for k, v in metadata.items():
                safe_param = f"meta_{k.replace('-', '_').replace('.', '_')}"
                # Same CONTAINS strategy as get_all_tenant_points: match the
                # exact JSON fragment that json.dumps produces for this pair.
                conditions.append(f"d.metadata CONTAINS ${safe_param}")
                params[safe_param] = f'"{k}": {json.dumps(v)}'

        where_clause = ("WHERE " + " AND ".join(conditions)) if conditions else ""

        # Resolve the matching Document ids with a read, then delete them in
        # bounded, strictly sequential transactions. A single DETACH DELETE of
        # a whole large source exceeded Neo4j's transaction memory limit (529
        # points-with-edges ≈ 714 MiB against the 716.8 MiB cap), so the delete
        # is split by DELETE_BATCH_MAX_ITEMS (see batched_delete.py).
        resolve_query = f"""
        MATCH (c:Collection {{name: $collection_name, tenant_id: $tenant_id}})<-[:BELONGS_TO]-(d:Document)
        {where_clause}
        RETURN d.id AS id
        """

        # ── File-deletion cascade (provenance-based graph cleanup) ──────────
        # The core deletes points per-source with metadata {"source": <name>}.
        # 1. Strip the deleted source from each RELATED_TO edge's provenance
        #    list, then delete the edges whose list becomes empty (the relation
        #    existed only because of this file).
        # 2. Prune entities that lost ALL their provenance edges. Only
        #    provenance-tracked entities are touched, so legacy entities
        #    created before this migration are never wiped by mistake.
        source = (metadata or {}).get("source")

        async with self._get_session() as session:
            result = await session.run(cast(LiteralString, resolve_query), **params)
            document_ids = [
                record["id"] async for record in result if record["id"] is not None
            ]

            async def _delete_documents(batch: List[str]) -> None:
                await (
                    await session.run(
                        cast(LiteralString, """
                        MATCH (c:Collection {name: $collection_name, tenant_id: $tenant_id})<-[:BELONGS_TO]-(d:Document)
                        WHERE d.id IN $ids
                        DETACH DELETE d
                        """),
                        collection_name=collection_name,
                        tenant_id=self.agent_id,
                        ids=batch,
                    )
                ).consume()

            await delete_in_batches(document_ids, _delete_documents)

            chat_id = (metadata or {}).get("chat_id")
            if source:  # a source deleted: its own provenance key
                await self._strip_provenance(session, key=provenance_key(source, chat_id))
            elif metadata and set(metadata) == {"chat_id"}:  # a chat destroyed (core destroy_chat): its keys
                await self._strip_provenance(session, prefix=provenance_key("", chat_id))
            elif not metadata and collection_name == str(VectorMemoryType.DECLARATIVE):
                await self._strip_provenance(session, knowledge_base=True)  # the whole knowledge base deleted
            elif not metadata and collection_name == str(VectorMemoryType.EPISODIC):
                await self._strip_provenance(session, prefix=_CHAT_PROVENANCE_PREFIX)  # every chat's memory deleted
            # any other collection (e.g. procedural, deleted at every plugin toggle) holds no source: nothing to strip

            # Entity pruning:
            # - Per-file deletion (source set): keep the provenance-tracked
            #   filter — only entities that lost ALL their PROVENANCE edges are
            #   removed; legacy untracked entities are never wiped by mistake.
            # - Full agent destroy (no source): the whole tenant is being wiped,
            #   so prune UNCONDITIONALLY — every entity with no remaining
            #   MENTIONS and no remaining PROVENANCE edge (all relationships
            #   were detached when the tenant's documents were deleted). Same
            #   rule as delete_collection / _drop_tenant_data_in_session; this
            #   is what makes agent destroy actually empty the graph (entities
            #   created by older plugin versions without tracked_by_provenance
            #   used to survive forever as ghosts).
            if source:
                prune_resolve = """
                MATCH (e:Entity {tenant_id: $tenant_id})
                WHERE e.tracked_by_provenance = true
                  AND NOT (e)<-[:PROVENANCE]-()
                RETURN e.id AS id
                """
                prune_delete = """
                MATCH (e:Entity {tenant_id: $tenant_id})
                WHERE e.id IN $ids
                  AND e.tracked_by_provenance = true
                  AND NOT (e)<-[:PROVENANCE]-()
                DETACH DELETE e
                """
            else:
                prune_resolve = """
                MATCH (e:Entity {tenant_id: $tenant_id})
                WHERE NOT (e)<-[:MENTIONS]-() AND NOT (e)<-[:PROVENANCE]-()
                RETURN e.id AS id
                """
                prune_delete = """
                MATCH (e:Entity {tenant_id: $tenant_id})
                WHERE e.id IN $ids
                  AND NOT (e)<-[:MENTIONS]-() AND NOT (e)<-[:PROVENANCE]-()
                DETACH DELETE e
                """

            result = await session.run(prune_resolve, tenant_id=self.agent_id)
            entity_ids = [
                record["id"] async for record in result if record["id"] is not None
            ]

            async def _prune_entities(batch: List[str]) -> None:
                await (
                    await session.run(
                        prune_delete, ids=batch, tenant_id=self.agent_id
                    )
                ).consume()

            await delete_in_batches(entity_ids, _prune_entities)

        async with self._get_session() as session:
            await self._sweep_orphan_source_files(session)

        return UpdateResult(status="completed", operation_id=operation_id)

    async def _sweep_orphan_source_files(self, session) -> None:
        """Delete the tenant's SourceFile nodes left without a piece (no PART_OF), by node: a knowledge base file and
        a chat file with the same name have one node each, and only the orphan one goes. Bounded sequential batches;
        the orphan condition is checked again when deleting (a piece may have been linked meanwhile)."""
        result = await session.run(
            cast(LiteralString, """
            MATCH (sf:SourceFile {tenant_id: $tenant_id})
            WHERE NOT (sf)<-[:PART_OF]-()
            RETURN elementId(sf) AS sid
            """),
            tenant_id=self.agent_id,
        )
        orphan_ids = [record["sid"] async for record in result if record["sid"] is not None]

        async def _delete(batch: List[str]) -> None:
            await (
                await session.run(
                    cast(LiteralString, """
                    MATCH (sf:SourceFile {tenant_id: $tenant_id})
                    WHERE elementId(sf) IN $sids AND NOT (sf)<-[:PART_OF]-()
                    DETACH DELETE sf
                    """),
                    sids=batch,
                    tenant_id=self.agent_id,
                )
            ).consume()

        await delete_in_batches(orphan_ids, _delete)

    async def _strip_provenance(
        self, session, key: Optional[str] = None, prefix: Optional[str] = None, knowledge_base: bool = False,
        concept_gen: Optional[bool] = None,
    ) -> None:
        """Remove provenance keys from the tenant's RELATED_TO edges, then delete the edges left without one (they
        existed only because of what is being removed): ``key`` (one source), every key starting with ``prefix`` (a
        chat), or with ``knowledge_base`` every key of the knowledge base (not of a chat). ``concept_gen`` restricts
        the edges to one phase's product (``True``: the LLM concepts, ``False``: the spaCy relations, ``None``: both).
        Bounded candidate loop: each iteration fetches at most ``DELETE_BATCH_MAX_ITEMS`` edge ids
        (``RETURN elementId(r) AS rid LIMIT $batch``, no full id list in memory), strips/deletes that batch and
        repeats until the fresh query returns no rows."""
        scope = {
            "key": key, "prefix": prefix, "kb": knowledge_base, "chat_prefix": _CHAT_PROVENANCE_PREFIX,
            "concept_gen": concept_gen,
        }
        removed = (
            "(($key IS NOT NULL AND x = $key) OR ($prefix IS NOT NULL AND x STARTS WITH $prefix)"
            " OR ($kb AND NOT x STARTS WITH $chat_prefix))"
        )
        owned = "($concept_gen IS NULL OR (r.concept_gen IS NOT NULL) = $concept_gen)"
        batch_size = DELETE_BATCH_MAX_ITEMS

        async def _strip(batch: List[str]) -> None:
            await (
                await session.run(
                    cast(LiteralString, f"""
                    MATCH (:Entity {{tenant_id: $tenant_id}})-[r:RELATED_TO]->(:Entity {{tenant_id: $tenant_id}})
                    WHERE elementId(r) IN $rids AND {owned}
                    SET r.source_files = [x IN r.source_files WHERE NOT {removed}]
                    WITH r WHERE size(r.source_files) = 0
                    DELETE r
                    """),
                    tenant_id=self.agent_id,
                    rids=batch,
                    **scope,
                )
            ).consume()

        while True:
            result = await session.run(
                cast(LiteralString, f"""
                MATCH (:Entity {{tenant_id: $tenant_id}})-[r:RELATED_TO]->(:Entity {{tenant_id: $tenant_id}})
                WHERE r.source_files IS NOT NULL AND any(x IN r.source_files WHERE {removed}) AND {owned}
                RETURN elementId(r) AS rid
                LIMIT $batch
                """),
                tenant_id=self.agent_id,
                batch=batch_size,
                **scope,
            )
            batch = [record["rid"] async for record in result if record["rid"] is not None]
            if not batch:
                break
            await _strip(batch)

    @tenant_write_locked("wipe tenant graph")
    async def wipe_tenant_graph(self) -> None:
        """Delete everything the graph phases derived for this tenant: the entity edges (MENTIONS, PROVENANCE), the
        similarity edges (SIMILAR_TO_*), the RELATED_TO edges, then every entity left without edges.

        Used by the maintenance rebuild of the graph (``--graph``), which then runs the graph phases of every source
        again: unlike the per-source purge, it also removes what no source owns anymore (e.g. the leftovers of a
        source deleted before the graph phases existed). The Documents, the SourceFile / Collection structure and the
        other tenants are untouched. Every statement deletes in batches of its own transactions: a large tenant
        exceeds the transaction memory of Neo4j in a single one.
        """
        await self._ensure_connected()
        statements = [
            "MATCH (:Entity {tenant_id: $tenant_id})-[r:RELATED_TO]-() "
            "CALL (r) { DELETE r } IN TRANSACTIONS OF 5000 ROWS",
            "MATCH (:Document {tenant_id: $tenant_id})-[r:MENTIONS|PROVENANCE]->() "
            "CALL (r) { DELETE r } IN TRANSACTIONS OF 5000 ROWS",
            "MATCH (:Document {tenant_id: $tenant_id})-[r]->(:Document {tenant_id: $tenant_id}) "
            "WHERE type(r) STARTS WITH 'SIMILAR_TO_' "
            "CALL (r) { DELETE r } IN TRANSACTIONS OF 5000 ROWS",
            "MATCH (e:Entity {tenant_id: $tenant_id}) WHERE NOT (e)--() "
            "CALL (e) { DELETE e } IN TRANSACTIONS OF 5000 ROWS",
        ]
        async with self._get_session() as session:
            for statement in statements:
                await (await session.run(cast(LiteralString, statement), tenant_id=self.agent_id)).consume()

    @tenant_write_locked("purge source graph artifacts")
    async def purge_source_graph_artifacts(
        self, source: str, collection_name: str, chat_id: Optional[str] = None, phase: Optional[str] = None
    ) -> int:
        """Delete the graph artifacts ONE source contributed to this tenant.

        The source is ``source`` in ``collection_name`` (the knowledge base, or
        the episodic memory of the chat ``chat_id``): a file with the same name
        in the knowledge base and in a chat are two sources. Used by each graph
        phase before it writes its product again (the phase replaces it) and by
        the deletion of the graph phases. ``phase`` scopes the purge to one
        phase's product: ``graph_spacy_extraction`` removes the untagged
        nodes/edges (``concept_gen IS NULL``), ``graph_llm_extraction`` the
        concept-tagged ones (``concept_gen IS NOT NULL``); ``None`` removes
        both (a full source deletion). It removes ONLY what the graph phases
        derived from the source's Documents and leaves:
          - the chunk Documents themselves (owned by the embedding phase),
          - entities/relations still referenced by OTHER sources,
          - every other tenant's data.

        Steps (all tenant-filtered):
          1. delete PROVENANCE / MENTIONS edges from this source's Documents
             and prune ONLY the entities those edges pointed at once they have
             no other provenance/mention (entities untouched by this source are
             never candidates);
          2. delete SIMILAR_TO_* edges touching this source's Documents (a
             spaCy-phase product: skipped by the LLM purge);
          3. strip the source's provenance key (``provenance_key``: scoped by
             the chat) from RELATED_TO ``source_files`` and drop the edges that
             existed only because of it (only the edges of the purged phase).

        The source's SourceFile node (document structure, built during the
        embedding phase) is kept: it is removed with the source's points.

        Every read and delete below is bounded: the source Documents are
        walked in keyset pages ordered by id, and candidate entities and
        similarity edges are resolved in fresh loops of at most
        ``DELETE_BATCH_MAX_ITEMS`` ids (no full id list is materialised); the
        resolved candidate page has its edges deleted only after the
        candidates were resolved, and is pruned right after.

        Returns the number of Document nodes that belonged to the source (0 is
        a valid "nothing was derived" result, not an error).
        """
        await self._ensure_connected()
        # The source's artifacts are being purged: drop its pending tasks so a
        # late finished result cannot resurrect the graph that was just removed.
        self._drop_source_tasks(source, chat_id)
        tenant_id = self.agent_id
        # Ownership of the graph artifacts: the spaCy phase writes untagged nodes and edges (``concept_gen IS NULL``),
        # the LLM phase tags everything it creates with the concept generation (``concept_gen IS NOT NULL``). A
        # phase-scoped purge removes only its own product; the full purge (``phase=None``) removes both.
        from .phases import GRAPH_LLM_PHASE, GRAPH_SPACY_PHASE

        if phase == GRAPH_LLM_PHASE:
            entity_owned, concept_gen = "e.concept_gen IS NOT NULL", True
        elif phase == GRAPH_SPACY_PHASE:
            entity_owned, concept_gen = "e.concept_gen IS NULL", False
        else:
            entity_owned, concept_gen = "true", None
        scope = {
            "tenant_id": tenant_id,
            "collection_name": collection_name,
            "meta": f'"source": {json.dumps(source)}',
            "chat_meta": f'"chat_id": {json.dumps(chat_id)}' if chat_id else None,
        }
        batch_size = DELETE_BATCH_MAX_ITEMS
        doc_count = 0
        async with self._get_session() as session:
            # Keyset pages of the source's Document ids, ordered by id: the purge
            # never deletes Documents, so a fresh LIMIT query would return the
            # same rows; `d.id > $last_id` advances past what was processed. Every
            # delete/prune below is driven by at most DELETE_BATCH_MAX_ITEMS ids
            # (see batched_delete.DELETE_BATCH_MAX_ITEMS), resolving candidates
            # BEFORE their edges are removed.
            last_doc_id: Optional[str] = None
            while True:
                result = await session.run(
                    """
                    MATCH (c:Collection {name: $collection_name, tenant_id: $tenant_id})<-[:BELONGS_TO]-(d:Document)
                    WHERE d.tenant_id = $tenant_id
                      AND d.metadata CONTAINS $meta
                      AND ($chat_meta IS NULL OR d.metadata CONTAINS $chat_meta)
                      AND d.id IS NOT NULL
                      AND ($last_id IS NULL OR d.id > $last_id)
                    RETURN d.id AS id
                    ORDER BY d.id
                    LIMIT $batch
                    """,
                    **scope,
                    last_id=last_doc_id,
                    batch=batch_size,
                )
                doc_batch = [
                    record["id"] async for record in result if record["id"] is not None
                ]
                if not doc_batch:
                    break
                doc_count += len(doc_batch)
                last_doc_id = doc_batch[-1]

                # Candidates MUST be resolved before their edges are removed:
                # only entities this source pointed at may ever be pruned here.
                # Fresh bounded queries: each page's edges are deleted only
                # after its candidates were resolved; the deleted edges drop
                # those entities out of the next fresh query until none remain.
                while True:
                    result = await session.run(
                        f"""
                        MATCH (d:Document {{tenant_id: $tenant_id}})-[r]->(e:Entity {{tenant_id: $tenant_id}})
                        WHERE d.id IN $doc_ids
                          AND type(r) IN ['PROVENANCE', 'MENTIONS']
                          AND {entity_owned}
                        RETURN DISTINCT e.id AS id
                        LIMIT $batch
                        """,
                        tenant_id=tenant_id,
                        doc_ids=doc_batch,
                        batch=batch_size,
                    )
                    entity_batch = [
                        record["id"] async for record in result if record["id"] is not None
                    ]
                    if not entity_batch:
                        break
                    await (
                        await session.run(
                            f"""
                            MATCH (d:Document {{tenant_id: $tenant_id}})-[r]->(e:Entity {{tenant_id: $tenant_id}})
                            WHERE d.id IN $doc_ids
                              AND e.id IN $ids
                              AND type(r) IN ['PROVENANCE', 'MENTIONS']
                              AND {entity_owned}
                            DELETE r
                            """,
                            tenant_id=tenant_id,
                            doc_ids=doc_batch,
                            ids=entity_batch,
                        )
                    ).consume()
                    await (
                        await session.run(
                            """
                            MATCH (e:Entity {tenant_id: $tenant_id})
                            WHERE e.id IN $ids
                              AND NOT (e)<-[:PROVENANCE]-()
                              AND NOT (e)<-[:MENTIONS]-()
                            DETACH DELETE e
                            """,
                            tenant_id=tenant_id,
                            ids=entity_batch,
                        )
                    ).consume()

                # SIMILAR_TO_* edges are a spaCy-phase product: the LLM purge leaves them.
                if phase != GRAPH_LLM_PHASE:
                    while True:
                        result = await session.run(
                            """
                            MATCH (d:Document {tenant_id: $tenant_id})-[r]-(:Document {tenant_id: $tenant_id})
                            WHERE d.id IN $doc_ids AND type(r) STARTS WITH 'SIMILAR_TO'
                            RETURN DISTINCT elementId(r) AS rid
                            LIMIT $batch
                            """,
                            tenant_id=tenant_id,
                            doc_ids=doc_batch,
                            batch=batch_size,
                        )
                        similar_batch = [
                            record["rid"] async for record in result if record["rid"] is not None
                        ]
                        if not similar_batch:
                            break
                        await (
                            await session.run(
                                """
                                MATCH (a:Document {tenant_id: $tenant_id})-[r]-(b:Document {tenant_id: $tenant_id})
                                WHERE elementId(r) IN $rids
                                  AND type(r) STARTS WITH 'SIMILAR_TO'
                                DELETE r
                                """,
                                tenant_id=tenant_id,
                                rids=similar_batch,
                            )
                        ).consume()

            # RELATED_TO provenance strip (this source's key) + empty-edge delete, chunked.
            await self._strip_provenance(session, key=provenance_key(source, chat_id), concept_gen=concept_gen)
            # The SourceFile node (document structure) is NOT a graph-phase
            # product: the embedding phase builds it, and a re-run of a graph
            # phase does not re-run the embedding. It goes away with the
            # source's points (both point deletes prune orphan SourceFiles).
        log.info(
            f"[GraphRAG] Purged graph artifacts for source '{source}' "
            f"({doc_count} document(s), tenant {tenant_id}, phase {phase or 'all'})"
        )
        return doc_count

    @tenant_write_locked("delete tenant points by ids")
    async def delete_tenant_points_by_ids(self, collection_name: str, points_ids: List) -> UpdateResult:
        await self._ensure_connected()

        operation_id = random.randint(1, 100000)

        # Resolve the matching Document ids with a read, then delete them in
        # bounded sequential transactions (see batched_delete.py). The same
        # batching applies to the orphan entity / SourceFile sweeps below.
        resolve_query = """
        MATCH (c:Collection {name: $collection_name})<-[:BELONGS_TO]-(d:Document)
        WHERE d.id IN $ids AND d.tenant_id = $tenant_id
        RETURN d.id AS id
        """
        async with self._get_session() as session:
            result = await session.run(
                cast(LiteralString, resolve_query),
                collection_name=collection_name,
                ids=points_ids,
                tenant_id=self.agent_id,
            )
            document_ids = [
                record["id"] async for record in result if record["id"] is not None
            ]

            async def _delete_documents(batch: List[str]) -> None:
                await (
                    await session.run(
                        cast(LiteralString, """
                        MATCH (c:Collection {name: $collection_name})<-[:BELONGS_TO]-(d:Document)
                        WHERE d.id IN $ids AND d.tenant_id = $tenant_id
                        DETACH DELETE d
                        """),
                        collection_name=collection_name,
                        ids=batch,
                        tenant_id=self.agent_id,
                    )
                ).consume()

            await delete_in_batches(document_ids, _delete_documents)

            result = await session.run(
                """
                MATCH (e:Entity {tenant_id: $tenant_id})
                WHERE NOT (e)<-[:MENTIONS]-() AND NOT (e)<-[:PROVENANCE]-()
                RETURN e.id AS id
                """,
                tenant_id=self.agent_id,
            )
            orphan_entity_ids = [
                record["id"] async for record in result if record["id"] is not None
            ]

            async def _delete_orphan_entities(batch: List[str]) -> None:
                await (
                    await session.run(
                        cast(LiteralString, """
                        MATCH (e:Entity {tenant_id: $tenant_id})
                        WHERE e.id IN $ids
                          AND NOT (e)<-[:MENTIONS]-() AND NOT (e)<-[:PROVENANCE]-()
                        DETACH DELETE e
                        """),
                        ids=batch,
                        tenant_id=self.agent_id,
                    )
                ).consume()

            await delete_in_batches(orphan_entity_ids, _delete_orphan_entities)

            await self._sweep_orphan_source_files(session)

        return UpdateResult(status="completed", operation_id=operation_id)

    @ensure_version
    async def retrieve_tenant_points(self, collection_name: str, points: List) -> List[Record]:
        await self._ensure_connected()

        records = await self._run_cached(
            "retrieve_tenant_points",
            self._generation,
            {"ids": points, "tenant_id": self.agent_id},
        )

        return [
            Record(
                id=r["id"],
                payload={
                    "id": r["id"],
                    "page_content": r["content"],
                    "metadata": _stored_metadata(r["metadata"]),
                },
                vector=r["embedding"]
            )
            for r in records
        ]

    # ========== MAIN METHOD: HYBRID RECALL ==========

    @retry_on_generation_change
    async def recall_tenant_memory_from_embedding(
        self,
        collection_name: str,
        embedding: List[float],
        metadata: Dict | None = None,
        k: int | None = 5,
        threshold: float | None = None,
    ) -> List[DocumentRecall]:
        """
        GraphRAG hybrid retrieval — four parallel signals, then a smart merge.

        Phase A (entity-first):
          ② Direct lookup — find documents that explicitly MENTION entities
             extracted from the raw user message (spaCy pipeline).
             Score = matched_entities / total_query_entities.
             Only when `enable_entity_expansion=True` and query entities found.
          ③ Related lookup — walk the RELATED_TO graph up to
             `graph_retrieval_depth` hops from the query entities.
             Score decays with hop distance.
             Only when `enable_entity_expansion=True` and query entities found.
          ④ Entity vector search — query the entity embedding index with the
             query embedding; retrieve documents that mention the closest entities.
             Score = max entity-similarity score across matched entities.
             Only when `enable_entity_embeddings=True` and embedder injected.

        Phase B (always active):
          ⑤ Standard HNSW vector search on document embeddings.

        Merge:
          A③ and A④ results are combined into one "indirect evidence" pool
          (max score when the same document appears in both).
          Documents found by both the entity pool and Phase B receive a boost.
          The final list is sorted by composite score and capped at k.
        """
        async def _empty() -> List[Dict]:
            return []

        async def retrieve() -> Tuple[List[Dict], List[Dict], List[Dict], List[Dict]]:
            # A④ and B are always candidates — build their coroutines now
            ev_coro = (
                self._recall_entity_by_vector(collection_name, embedding, k_fetch)
                if self._enable_entity_embeddings and self._embedder is not None
                else _empty()
            )
            vr_coro = self._recall_by_vector(collection_name, embedding, k_fetch, threshold)

            # Entity name expansion (A② + A③) disabled → only A④ + B
            if not self._enable_entity_expansion or not self._entity_extractor:
                ev, vr = await asyncio.gather(ev_coro, vr_coro)
                return [], [], ev, vr

            # ── Phase A ──────────────────────────────────────────────────────
            query_entity_names = await self._extract_query_entities()

            # No recognisable entities in the query → A④ + B only
            if not query_entity_names:
                ev, vr = await asyncio.gather(ev_coro, vr_coro)
                return [], [], ev, vr

            # Run A② + A③ + A④ + B all in parallel — fully independent
            ed, er, ev, vr = await asyncio.gather(
                self._recall_entity_direct(collection_name, query_entity_names, k_fetch),
                self._recall_entity_related(collection_name, query_entity_names, k_fetch, depth, decay),
                ev_coro,
                vr_coro,
            )
            return ed, er, ev, vr

        await self._ensure_connected()

        # ── Guard: reject zero / non-finite / null embeddings from CAT ──────────
        if not embedding or not self._is_valid_vector(embedding):
            log.warning(
                "[GraphRAG] recall_tenant_memory_from_embedding called with "
                "null, zero, or non-finite embedding from CAT — returning empty"
            )
            return []

        threshold = threshold or self._vector_similarity_threshold
        k = k or 5
        depth = self._graph_retrieval_depth
        decay = self._graph_decay_factor
        # Fetch more than k to compensate for post-hoc collection filtering;
        # $param arithmetic is not supported inside Cypher, so pre-compute in Python.
        k_fetch = k * 2

        entity_direct, entity_related, entity_vector, vector_raw = await retrieve()

        # Merge A③ and A④ into one "indirect evidence" pool.
        # Both phases surface documents through associated entities rather than
        # direct name matches; treat them symmetrically and keep the best score
        # when the same document is found by both.
        indirect_map: Dict[str, Dict] = {}
        for r in entity_related:
            indirect_map[r["id"]] = r
        for r in entity_vector:
            if r["id"] not in indirect_map or r["score"] > indirect_map[r["id"]]["score"]:
                indirect_map[r["id"]] = r
        entity_indirect = list(indirect_map.values())

        return self._merge_and_rerank(entity_direct, entity_indirect, vector_raw, k, decay)  # type: ignore[arg-type]

    # ── Phase A helpers ───────────────────────────────────────────────────────

    async def _extract_query_entities(self) -> List[str]:
        """
        Extracts entity names from the current user message using the spaCy
        pipeline already loaded for document ingestion.

        Returns an empty list if the extractor is not ready or no entities
        are found, so callers can safely skip Phase A without failing.
        """
        if not self.user_message or not self._entity_extractor:
            return []

        doc = await self._entity_extractor.extract_doc(self.user_message)

        entities = self._entity_extractor.extract_entities(doc)
        entities += self._entity_extractor.extract_technologies_regex(self.user_message)  # type: ignore[arg-type]
        entities = self._entity_extractor.deduplicate_entities(entities)

        names = [e.name.lower().strip() for e in entities]
        log.debug(f"[GraphRAG] Query entities: {names}")
        return names

    @ensure_version
    async def _recall_entity_direct(
        self,
        collection_name: str,
        entity_names: List[str],
        k: int,
    ) -> List[Dict]:
        """
        Phase A②: finds documents that directly MENTION at least one query entity.

        Score = (number of query entities mentioned in the document) / (total query
        entities).  A document mentioning all query entities scores 1.0; one that
        mentions half scores 0.5. This naturally surfaces the most topically
        complete answers.

        Versioned (todo 11, P4): the embedding property read is suffixed with
        the current generation token.
        """
        return await self._run_cached(
            "recall_entity_direct",
            self._generation,
            {
                "entity_names": entity_names,
                "tenant_id": self.agent_id,
                "collection_name": collection_name,
                "num_entities": len(entity_names),
                "k": k,
            },
        )

    @ensure_version
    async def _recall_entity_related(
        self,
        collection_name: str,
        entity_names: List[str],
        k: int,
        depth: int,
        decay: float,
    ) -> List[Dict]:
        """
        Phase A③: walks the RELATED_TO graph from the query entities and
        retrieves documents that mention the reached entities.

        Score decays with hop distance: decay^1 for 1-hop, decay^2 for 2-hop, etc.
        Documents mentioning entities that are already directly in the query are
        excluded (they are already returned by _recall_entity_direct).

        depth is injected as a literal — Neo4j does not allow parameters in
        variable-length relationship bounds (*min..max).

        Versioned (todo 11, P4): the embedding property read is suffixed with
        the current generation token (depth is part of the cache key since it
        is inlined into the compiled Cypher).

        Concept-generation gate (todo 11, concurrency lifecycle): every
        RELATED_TO edge and Entity node on the traversed path must be either
        untagged (spaCy: ``concept_gen IS NULL``) or tagged with the ACTIVE
        generation. The active gen is read from the PERSISTED marker per
        request (``_read_concept_gen``) — the marker flip is what atomically
        hides superseded concept generations. When no marker exists yet (no
        flip has ever run), the effective active gen is the CURRENT config
        fingerprint, which is what ingestion tags with: pre-feature and
        freshly-ingested content stays visible, and a config save hides the
        old generation as soon as the background recompute lands.
        """
        active_gen = await self._active_concept_gen()
        return await self._run_cached(
            f"recall_entity_related:{depth}",
            self._generation,
            {
                "entity_names": entity_names,
                "tenant_id": self.agent_id,
                "collection_name": collection_name,
                "decay": decay,
                "k": k,
                "active_concept_gen": active_gen,
            },
        )

    # ── Phase A④ helper ──────────────────────────────────────────────────────

    @ensure_version
    async def _recall_entity_by_vector(
        self,
        collection_name: str,
        embedding: List[float],
        k: int,
    ) -> List[Dict]:
        """
        Phase A④: searches the entity vector index with the query embedding.

        Finds entity nodes whose stored embedding is semantically close to the
        query, then returns documents that MENTION those entities.  The score
        for each document is the maximum entity-similarity score across all
        matched entities.

        This phase is complementary to A② (direct name match): it catches
        entities that are semantically related to the query even when spaCy
        did not extract them explicitly (paraphrases, abbreviations, synonyms).

        Only active when `enable_entity_embeddings=True` and entity embeddings
        have been stored during ingestion (requires the embedder to be injected).

        Versioned (todo 11, P4): the embedding property read and the per-agent
        entity vector index are suffixed with the current generation token.
        """
        return await self._run_cached(
            "recall_entity_by_vector",
            self._generation,
            {
                "k": k,
                "vector": embedding,
                "tenant_id": self.agent_id,
                "collection_name": collection_name,
            },
        )

    # ── Phase B helper ────────────────────────────────────────────────────────

    @ensure_version
    async def _recall_by_vector(
        self,
        collection_name: str,
        embedding: List[float],
        k_fetch: int,
        threshold: float | None = None,
    ) -> List[Dict]:
        """
        Phase B: standard HNSW vector search on document embeddings.
        Returns raw Cypher records (dicts) so they can be merged with Phase A results
        before the final conversion to DocumentRecall.

        Versioned (todo 11, P4): the vector index and the embedding property
        read are suffixed with the current generation token.
        """
        return await self._run_cached(
            "recall_by_vector",
            self._generation,
            {
                "k_fetch": k_fetch,
                "vector": embedding,
                "threshold": threshold or 0.0,
                "collection_name": collection_name,
                "tenant_id": self.agent_id,
            },
        )

    # ── Merge ─────────────────────────────────────────────────────────────────

    @staticmethod
    def _merge_and_rerank(
        entity_direct: List[Dict],
        entity_indirect: List[Dict],
        vector_results: List[Dict],
        k: int,
        decay: float,
        boost: float = 1.3,
    ) -> List[DocumentRecall]:
        """
        Merges Phase A and Phase B results into a single ranked list.

        `entity_indirect` is the pre-merged pool of A③ (graph traversal) and
        A④ (entity vector search) results — both surfaces documents through
        associated entities rather than direct name matches.

        Scoring rules (applied in order of priority):
          1. Doc found by entity_direct AND vector   → max(es, vs) × boost        (jackpot)
          2. Doc found by entity_direct only         → entity_score
          3. Doc found by entity_indirect AND vector → max(es, vs) × (boost × decay)
          4. Doc found by entity_indirect only       → entity_score
          5. Doc found by vector only                → vector_score

        The boost (default 1.3, capped at 1.0) rewards documents that are both
        semantically similar to the query AND topically grounded in the graph.
        """
        def get_final_score(info) -> float:
            es = float(info["entity_score"])
            vs = float(info["vector_score"])
            is_direct = info["is_direct"]
            if es > 0 and vs > 0:
                applied_boost = boost if is_direct else boost * decay
                return min(1.0, max(es, vs) * applied_boost)
            return es or vs

        # registry: doc_id → {data, entity_score, vector_score, is_direct}
        registry: Dict[str, Dict] = {
            r["id"]: {
                "data": r,
                "entity_score": r["score"],
                "vector_score": 0.0,
                "is_direct": True,
            } for r in entity_direct
        }

        registry.update({
            r["id"]: {
                "data": r,
                "entity_score": r["score"],
                "vector_score": 0.0,
                "is_direct": False,
            } for r in entity_indirect if r["id"] not in registry  # entity_direct always takes priority
        })

        for r in vector_results:
            if r["id"] in registry:
                registry[r["id"]]["vector_score"] = r["score"]
            else:
                registry[r["id"]] = {
                    "data": r,
                    "entity_score": 0.0,
                    "vector_score": r["score"],
                    "is_direct": False,
                }

        final: List[Tuple[str, float, Dict]] = [
            (doc_id, get_final_score(info), info) for doc_id, info in registry.items()
        ]
        final.sort(key=lambda x: x[1], reverse=True)

        documents = [
            DocumentRecall(
                document=LangChainDocument(
                    page_content=info.get("data", {}).get("content", ""),
                    metadata=_stored_metadata(info.get("data", {}).get("metadata", {})),
                    id=doc_id,
                ),
                vector=info.get("data", {}).get("embedding", []),
                id=doc_id,
                score=final_score,
            ) for doc_id, final_score, info in final[:k]
        ]

        log.debug(
            f"[GraphRAG] Merge: {len(entity_direct)} direct + "
            f"{len(entity_indirect)} indirect (graph+vector) + {len(vector_results)} vector "
            f"→ {len(documents)} final"
        )
        return documents

    @ensure_version
    async def recall_tenant_memory(self, collection_name: str) -> List[DocumentRecall]:
        await self._ensure_connected()

        """Retrieves all memory points."""
        records = await self._run_cached(
            "recall_tenant_memory",
            self._generation,
            {"collection_name": collection_name, "tenant_id": self.agent_id},
        )

        documents = []
        for r in records:
            metadata_dict = _stored_metadata(r["metadata"])
            documents.append(DocumentRecall(
                document=LangChainDocument(
                    page_content=r["content"],
                    metadata=metadata_dict,
                    id=r["id"],
                ),
                vector=r["embedding"],
                id=r["id"],
            ))
        return documents

    # ========== GET ALL METHODS ==========

    @ensure_version
    async def get_all_tenant_points(
        self,
        collection_name: str,
        limit: int | None = None,
        offset: str | None = None,
        metadata: Dict | None = None,
        with_vectors: bool = True,
    ) -> Tuple[List[Record], int | str | None]:
        """The points of ``collection_name`` (filtered by ``metadata``), ordered by id.

        Core contract: ``limit=None`` returns EVERY point (read here page by
        page) and no next offset; with a limit, one page from ``offset`` and
        the offset of the next page (None at the end). The core relies on it:
        its embedding phase replaces the points of a source, and the
        vector-memory transfer copies a whole collection.
        """
        if limit is None:
            every: List[Record] = []
            next_offset: int | str | None = offset
            while True:
                page, next_offset = await self.get_all_tenant_points(
                    collection_name, _PAGE_SIZE, next_offset, metadata, with_vectors
                )
                every.extend(page)
                if next_offset is None:
                    return every, None

        await self._ensure_connected()

        skip = int(offset) if offset and offset.isdigit() else 0
        query_limit = limit

        where_clauses = ["d.tenant_id = $tenant_id", "c.name = $collection_name"]
        params: Dict = {
            "tenant_id": self.agent_id,
            "collection_name": collection_name,
            "skip": skip,
            "limit": query_limit,
        }

        if metadata:
            for k, v in metadata.items():
                safe_param = f"meta_{k.replace('-', '_').replace('.', '_')}"
                # metadata is stored as a JSON string (not a Map property).
                # Use CONTAINS with the exact JSON fragment that json.dumps
                # always produces for this key-value pair so the filter runs
                # server-side without requiring APOC or map-index syntax.
                # e.g.  {"source": "file", ...}  CONTAINS  '"source": "file"'
                where_clauses.append(f"d.metadata CONTAINS ${safe_param}")
                params[safe_param] = f'"{k}": {json.dumps(v)}'

        where_str = " AND ".join(where_clauses)

        query_key = (
            f"get_all_tenant_points:vec:{where_str}"
            if with_vectors
            else f"get_all_tenant_points:novec:{where_str}"
        )
        records = await self._run_cached(
            query_key,
            self._generation,
            params,
        )

        points = []
        for r in records:
            metadata_dict = _stored_metadata(r["metadata"])
            points.append(Record(
                id=r["id"],
                payload={
                    "id": r["id"],
                    "page_content": r["content"],
                    "metadata": metadata_dict,
                },
                vector=r.get("embedding") if with_vectors else None
            ))

        next_offset = str(skip + len(points)) if len(points) == query_limit else None
        return points, next_offset

    @ensure_version
    async def get_all_tenant_sources(
        self,
        collection_name: str,
        limit: int | None = None,
        offset: str | None = None,
    ) -> Tuple[List[Tuple[str, str | None]], int | str | None]:
        """Lightweight listing of the ``(source, chat_id)`` pairs of ``collection_name``.

        Pages like ``get_all_tenant_points``: ``limit=None`` returns every pair
        and no next offset; with a limit, one page from ``offset`` and the
        offset of the next page (None at the end). Uses the APOC projection
        query ``get_all_tenant_sources:<where>``; if that query fails (e.g.
        APOC unavailable), falls back to ``get_all_tenant_points(...,
        with_vectors=False)`` and parses the metadata client-side. Rows without
        a ``source`` are omitted from the returned pairs but still counted for
        paging.
        """
        if limit is None:
            every: List[Tuple[str, str | None]] = []
            next_offset: int | str | None = offset
            while True:
                page, next_offset = await self.get_all_tenant_sources(
                    collection_name, _PAGE_SIZE, next_offset
                )
                every.extend(page)
                if next_offset is None:
                    return every, None

        await self._ensure_connected()

        skip = int(offset) if offset and offset.isdigit() else 0
        where_str = " AND ".join(
            ["d.tenant_id = $tenant_id", "c.name = $collection_name"]
        )
        params: Dict = {
            "tenant_id": self.agent_id,
            "collection_name": collection_name,
            "skip": skip,
            "limit": limit,
        }

        try:
            records = await self._run_cached(
                f"get_all_tenant_sources:{where_str}",
                self._generation,
                params,
            )
            pairs = [
                (r["source"], r.get("chat_id"))
                for r in records
                if r.get("source")
            ]
            next_offset = str(skip + len(records)) if len(records) == limit else None
            return pairs, next_offset
        except Exception as e:  # noqa: BLE001 - fall back to the full point listing
            log.warning(
                f"[GraphRAG] Lightweight source listing failed ({type(e).__name__}); "
                "falling back to get_all_tenant_points"
            )
            points, next_offset = await self.get_all_tenant_points(
                collection_name, limit=limit, offset=offset, with_vectors=False
            )
            pairs = []
            for point in points:
                metadata = point.payload.get("metadata", {}) or {}
                source = metadata.get("source")
                if source:
                    pairs.append((source, metadata.get("chat_id")))
            return pairs, next_offset

    async def get_all_tenant_points_from_web(
        self, collection_name: str, limit: int | None = None, offset: str | None = None
    ) -> Tuple[List[Record], int | str | None]:
        return await self.get_all_tenant_points(
            collection_name, limit, offset, {"source": "http"}, with_vectors=False
        )

    async def get_all_tenant_points_from_files(
        self, collection_name: str, limit: int | None = None, offset: str | None = None
    ) -> Tuple[List[Record], int | str | None]:
        return await self.get_all_tenant_points(
            collection_name, limit, offset, {"source": "file"}, with_vectors=False
        )

    async def get_tenant_vectors_count(self, collection_name: str) -> int:
        await self._ensure_connected()

        query = """
        MATCH (c:Collection {name: $collection_name, tenant_id: $tenant_id})<-[:BELONGS_TO]-(d:Document)
        RETURN count(d) AS count
        """
        async with self._get_session() as session:
            result = await session.run(
                cast(LiteralString, query), collection_name=collection_name, tenant_id=self.agent_id,
            )
            record = await result.single()
            return record["count"] if record else 0

    async def count_source_chunk_points(
        self, collection_name: str, source: str, chat_id: str | None = None
    ) -> int:
        """Count the stored CHUNK points of ONE source (catalogue cards excluded).

        This is the store-grounded freshness probe: the completed-phases diary
        is bookkeeping, not proof the points still exist, so a wipe that leaves
        the diary intact must be detectable. It is ONE bounded query per source
        (``LIMIT 1`` before the count), never a per-chunk query.

        The catalogue card and its segments carry ``is_catalogue_card: true``
        and are NOT chunks: a source whose only stored point is a card must
        read as EMPTY, otherwise a wiped source with an intact diary would look
        populated and its embed phase would never re-run.

        Args:
            collection_name: The vector collection (e.g. ``"declarative"``).
            source: The source file name / URL.
            chat_id: The conversation scope, or None for the agent KB. When
                set, only points of that conversation are counted.

        Returns:
            The number of matching chunk points (0 when none).
        """
        await self._ensure_connected()

        where_clauses = [
            "d.tenant_id = $tenant_id",
            "c.name = $collection_name",
            "d.metadata CONTAINS $source_frag",
            "NOT d.metadata CONTAINS $card_frag",
        ]
        params: Dict = {
            "tenant_id": self.agent_id,
            "collection_name": collection_name,
            "source_frag": f'"source": {json.dumps(source)}',
            "card_frag": '"is_catalogue_card": true',
        }
        if chat_id:
            where_clauses.append("d.metadata CONTAINS $chat_frag")
            params["chat_frag"] = f'"chat_id": {json.dumps(chat_id)}'

        query = f"""
        MATCH (c:Collection {{name: $collection_name, tenant_id: $tenant_id}})<-[:BELONGS_TO]-(d:Document)
        WHERE {' AND '.join(where_clauses)}
        WITH d LIMIT 1
        RETURN count(d) AS count
        """
        async with self._get_session() as session:
            result = await session.run(cast(LiteralString, query), **params)
            record = await result.single()
            return record["count"] if record else 0

    async def count_source_chunk_points_exact(
        self, collection_name: str, source: str, chat_id: str | None = None
    ) -> int:
        """Count the stored CHUNK points of ONE source (catalogue cards excluded), exact.

        Unlike :meth:`count_source_chunk_points` (a 0/1 freshness probe with
        ``LIMIT 1``), this returns the real count so the diagnostic can compare
        it with the source's Document nodes.
        """
        await self._ensure_connected()

        where_clauses = [
            "d.tenant_id = $tenant_id",
            "c.name = $collection_name",
            "d.metadata CONTAINS $source_frag",
            "NOT d.metadata CONTAINS $card_frag",
        ]
        params: Dict = {
            "tenant_id": self.agent_id,
            "collection_name": collection_name,
            "source_frag": f'"source": {json.dumps(source)}',
            "card_frag": '"is_catalogue_card": true',
        }
        if chat_id:
            where_clauses.append("d.metadata CONTAINS $chat_frag")
            params["chat_frag"] = f'"chat_id": {json.dumps(chat_id)}'

        query = f"""
        MATCH (c:Collection {{name: $collection_name, tenant_id: $tenant_id}})<-[:BELONGS_TO]-(d:Document)
        WHERE {' AND '.join(where_clauses)}
        RETURN count(d) AS count
        """
        async with self._get_session() as session:
            result = await session.run(cast(LiteralString, query), **params)
            record = await result.single()
            return record["count"] if record else 0

    def _diagnose_source_filter(
        self, source: str, chat_id: str | None, *, text_points: bool = False
    ) -> Tuple[List[str], Dict[str, Any]]:
        """The WHERE clauses and params that bound a diagnostic query to one source."""
        clauses = [
            "d.metadata CONTAINS $source_frag",
            "NOT d.metadata CONTAINS $card_frag",
        ]
        params: Dict[str, Any] = {
            "tenant_id": self.agent_id,
            "source_frag": f'"source": {json.dumps(source)}',
            "card_frag": '"is_catalogue_card": true',
        }
        if chat_id:
            clauses.append("d.metadata CONTAINS $chat_frag")
            params["chat_frag"] = f'"chat_id": {json.dumps(chat_id)}'
        if text_points:
            clauses.append("NOT d.metadata CONTAINS $image_frag")
            clauses.append("NOT d.metadata CONTAINS $segment_frag")
            params["image_frag"] = '"image": true'
            params["segment_frag"] = '"is_catalogue_card_segment": true'
        return clauses, params

    async def diagnose_generation(self) -> str:
        """Read-only current generation token of the tenant (never creates the Epoch)."""
        return await self._peek_generation()

    async def diagnose_agent_context(
        self, collection_name: str, *, refresh: bool = False
    ) -> dict:
        """Tenant/collection-wide diagnostic context, computed once per generation.

        The doctor runs the same tenant-wide checks (duplicate/orphan entities,
        vector indexes, Collection presence, Epoch generation) for every source
        of an agent. Computing them once and caching the result keyed by
        ``(agent, collection, stored_generation)`` removes the repeated Cypher
        queries; a generation change or the short TTL invalidates the entry.
        """
        await self._ensure_connected()
        stored_gen = await self._peek_generation()
        now = time.monotonic()
        cache = getattr(self, "_diagnose_context_cache", None)
        if cache is None:
            cache = {}
            self._diagnose_context_cache = cache
        key = (self.agent_id, collection_name, stored_gen)
        entry = cache.get(key)
        if not refresh and entry is not None and entry[0] > now:
            return entry[1]

        handler_gen = self._generation if self._generation is not None else stored_gen
        names = self._versioned_names(stored_gen, self.agent_id)
        async with self._get_session() as session:
            collection_result = await session.run(
                cast(
                    LiteralString,
                    "MATCH (c:Collection {name: $collection_name, tenant_id: $tenant_id}) "
                    "RETURN count(c) > 0 AS present",
                ),
                collection_name=collection_name,
                tenant_id=self.agent_id,
            )
            collection_record = await collection_result.single()
            collection_present = bool(collection_record["present"]) if collection_record else False

            duplicate_result = await session.run(
                cast(
                    LiteralString,
                    """
                    MATCH (e:Entity {tenant_id: $tenant_id})
                    WITH toLower(trim(e.name)) AS normalized, count(e) AS entities
                    WHERE entities > 1
                    RETURN count(*) AS count
                    """,
                ),
                tenant_id=self.agent_id,
            )
            duplicate_record = await duplicate_result.single()
            duplicate_entities = int(duplicate_record["count"]) if duplicate_record else 0

            orphan_result = await session.run(
                cast(
                    LiteralString,
                    """
                    MATCH (e:Entity {tenant_id: $tenant_id})
                    WHERE NOT (e)<-[:MENTIONS]-() AND NOT (e)<-[:PROVENANCE]-()
                    RETURN count(e) AS count
                    """,
                ),
                tenant_id=self.agent_id,
            )
            orphan_record = await orphan_result.single()
            orphan_entities = int(orphan_record["count"]) if orphan_record else 0

            document_index_dims = await self._get_index_dimensions(session, names["index"])
            entity_index_dims = await self._get_index_dimensions(session, names["entity_index"])

        context = {
            "collection_name": collection_name,
            "stored_generation": stored_gen,
            "handler_generation": handler_gen,
            "generation_matches": stored_gen == handler_gen,
            "names": names,
            "collection_present": collection_present,
            "duplicate_entities": duplicate_entities,
            "orphan_entities": orphan_entities,
            "document_index_dimensions": document_index_dims,
            "entity_index_dimensions": entity_index_dims,
        }
        cache[key] = (now + DIAGNOSE_CONTEXT_TTL_SECONDS, context)
        return context

    async def diagnose_source(
        self,
        source: str,
        collection_name: str,
        chat_id: str | None,
        phase_id: str,
        embedder_size: int,
        context: dict | None = None,
        refresh: bool = False,
    ) -> dict:
        """Read-only diagnostic of the graph artifacts of one source.

        Counts the source's chunk points and Document nodes, the documents and
        entities missing the current-generation embedding, the tenant-mismatched
        MENTIONS/RELATED_TO/SIMILAR_TO edges, the Collection/BELONGS_TO presence,
        the document/entity vector index presence and dimensions, and the stored vs
        handler generation. Every query is parameterized and bounded by the
        source/tenant; nothing is written and the Epoch is never created.

        Tenant-wide checks (duplicate/orphan entities, indexes, Collection
        presence, generation) come from :meth:`diagnose_agent_context`, computed
        once per agent/collection/generation and passed in by the phases; a
        standalone call builds the context itself.
        """
        await self._ensure_connected()
        if context is None or context.get("collection_name") != collection_name:
            context = await self.diagnose_agent_context(collection_name)
        stored_gen = context["stored_generation"]
        handler_gen = context["handler_generation"]
        names = context["names"]
        embedding_prop = names["embedding_prop"]
        entity_embedding_prop = names["entity_embedding_prop"]
        relation = names["relation"]

        source_cache = getattr(self, "_diagnose_source_cache", None)
        if source_cache is None:
            source_cache = {}
            self._diagnose_source_cache = source_cache
        cache_key = (source, collection_name, chat_id, stored_gen)
        now = time.monotonic()
        cached = source_cache.get(cache_key)
        if not refresh and cached is not None and cached[0] > now:
            result = dict(cached[1])
            result["phase_id"] = phase_id
            result["embedder_size"] = embedder_size
            return result

        clauses, params = self._diagnose_source_filter(source, chat_id)
        where = " AND ".join(clauses)

        chunk_points = await self.count_source_chunk_points_exact(collection_name, source, chat_id)

        async with self._get_session() as session:
            docs_result = await session.run(
                cast(
                    LiteralString,
                    f"""
                    MATCH (d:Document {{tenant_id: $tenant_id}})
                    WHERE {where}
                    OPTIONAL MATCH (d)-[:BELONGS_TO]->(c:Collection {{name: $collection_name, tenant_id: $tenant_id}})
                    RETURN count(DISTINCT d) AS documents,
                           count(DISTINCT CASE WHEN c IS NOT NULL THEN d END) AS linked
                    """,
                ),
                collection_name=collection_name,
                **params,
            )
            docs_record = await docs_result.single()
            documents = int(docs_record["documents"]) if docs_record else 0
            linked = int(docs_record["linked"]) if docs_record else 0
            belongs_to_missing = max(0, documents - linked)
            belongs_to_present = belongs_to_missing == 0

            missing_docs_result = await session.run(
                cast(
                    LiteralString,
                    f"""
                    MATCH (d:Document {{tenant_id: $tenant_id}})
                    WHERE {where}
                      AND (d.{embedding_prop} IS NULL OR size(d.{embedding_prop}) = 0)
                    RETURN count(d) AS count
                    """,
                ),
                **params,
            )
            missing_docs_record = await missing_docs_result.single()
            documents_without_embedding = (
                int(missing_docs_record["count"]) if missing_docs_record else 0
            )

            if belongs_to_missing == 0:
                # Start from the Collection (unique index) instead of scanning
                # every Document of the tenant; fall back to the Document scan
                # when some source Documents are unlinked so they are not missed.
                missing_entities_query = f"""
                    MATCH (c:Collection {{name: $collection_name, tenant_id: $tenant_id}})<-[:BELONGS_TO]-(d:Document)
                    WHERE {where}
                    WITH d
                    MATCH (d)-[:MENTIONS]->(e:Entity {{tenant_id: $tenant_id}})
                    WITH DISTINCT e
                    WHERE (e.{entity_embedding_prop} IS NULL OR size(e.{entity_embedding_prop}) = 0)
                    RETURN count(DISTINCT e) AS count
                    """
                missing_entities_params = {"collection_name": collection_name, **params}
            else:
                missing_entities_query = f"""
                    MATCH (d:Document {{tenant_id: $tenant_id}})-[:MENTIONS]->(e:Entity {{tenant_id: $tenant_id}})
                    WHERE {where}
                    WITH DISTINCT e
                    WHERE (e.{entity_embedding_prop} IS NULL OR size(e.{entity_embedding_prop}) = 0)
                    RETURN count(DISTINCT e) AS count
                    """
                missing_entities_params = params
            missing_entities_result = await session.run(
                cast(LiteralString, missing_entities_query),
                **missing_entities_params,
            )
            missing_entities_record = await missing_entities_result.single()
            entities_without_embedding = (
                int(missing_entities_record["count"]) if missing_entities_record else 0
            )

            mentions_result = await session.run(
                cast(
                    LiteralString,
                    f"""
                    MATCH (d:Document {{tenant_id: $tenant_id}})-[:MENTIONS]->(e:Entity)
                    WHERE {where}
                      AND (e.tenant_id IS NULL OR e.tenant_id <> $tenant_id)
                    RETURN count(*) AS count
                    """,
                ),
                **params,
            )
            mentions_record = await mentions_result.single()
            mentions_dangling = int(mentions_record["count"]) if mentions_record else 0

            related_result = await session.run(
                cast(
                    LiteralString,
                    f"""
                    MATCH (d:Document {{tenant_id: $tenant_id}})-[:MENTIONS]->(e:Entity)
                    WHERE {where}
                    WITH DISTINCT e
                    MATCH (e)-[r:RELATED_TO]-(other:Entity)
                    WHERE e.tenant_id IS NULL OR e.tenant_id <> $tenant_id
                       OR other.tenant_id IS NULL OR other.tenant_id <> $tenant_id
                    RETURN count(DISTINCT r) AS count
                    """,
                ),
                **params,
            )
            related_record = await related_result.single()
            related_to_dangling = int(related_record["count"]) if related_record else 0

            similar_result = await session.run(
                cast(
                    LiteralString,
                    f"""
                    MATCH (d:Document {{tenant_id: $tenant_id}})
                    WHERE {where}
                    MATCH (d)-[r:{relation}]-(other:Document)
                    WHERE other.tenant_id IS NULL OR other.tenant_id <> $tenant_id
                    RETURN count(DISTINCT r) AS count
                    """,
                ),
                **params,
            )
            similar_record = await similar_result.single()
            similar_to_dangling = int(similar_record["count"]) if similar_record else 0

        document_index_dims = context["document_index_dimensions"]
        entity_index_dims = context["entity_index_dimensions"]
        result = {
            "source": source,
            "collection_name": collection_name,
            "chat_id": chat_id,
            "phase_id": phase_id,
            "embedder_size": embedder_size,
            "stored_generation": stored_gen,
            "handler_generation": handler_gen,
            "generation_matches": stored_gen == handler_gen,
            "chunk_points": chunk_points,
            "documents": documents,
            "documents_without_embedding": documents_without_embedding,
            "entities_without_embedding": entities_without_embedding,
            "mentions_dangling": mentions_dangling,
            "related_to_dangling": related_to_dangling,
            "similar_to_dangling": similar_to_dangling,
            "duplicate_entities": context["duplicate_entities"],
            "orphan_entities": context["orphan_entities"],
            "collection_present": context["collection_present"],
            "belongs_to_present": belongs_to_present,
            "belongs_to_missing": belongs_to_missing,
            "document_index_present": document_index_dims is not None,
            "document_index_dimensions": document_index_dims,
            "entity_index_present": entity_index_dims is not None,
            "entity_index_dimensions": entity_index_dims,
            "document_index_name": names["index"],
            "entity_index_name": names["entity_index"],
        }
        source_cache[cache_key] = (now + DIAGNOSE_SOURCE_TTL_SECONDS, dict(result))
        return result

    async def diagnose_source_points(
        self,
        collection_name: str,
        source: str,
        chat_id: str | None,
    ) -> list[dict]:
        """Read-only diagnostic of the text points of one source.

        Returns Finding-shaped dicts for the source's text points: missing
        points, missing/invalid vectors, dimension mismatch, duplicate point
        ids and oversized text. Uses read-only Cypher only, bounded by the
        source; never calls ``get_all_tenant_points``, never writes and never
        creates the Epoch. The expected post-split document count is not
        derivable from the graph alone, and the core phase skips its own point
        checks when a provider is present, so
        ``embedding.text_points_count_mismatch`` is not emitted on this
        provider path.
        """
        await self._ensure_connected()
        stored_gen = await self._peek_generation()
        names = self._versioned_names(stored_gen, self.agent_id)
        embedding_prop = names["embedding_prop"]

        clauses, params = self._diagnose_source_filter(source, chat_id, text_points=True)
        where = " AND ".join(clauses)

        try:
            from cat.rabbit_hole.diagnosis import DOCTOR_MAX_POINTS
        except Exception:  # noqa: BLE001 - old core without the diagnosis module
            DOCTOR_MAX_POINTS = 5000

        query = f"""
        MATCH (d:Document {{tenant_id: $tenant_id}})
        WHERE {where}
        RETURN d.id AS id, d.content AS content, d.metadata AS metadata,
               d.{embedding_prop} AS embedding
        LIMIT $limit
        """
        params["limit"] = DOCTOR_MAX_POINTS

        async with self._get_session() as session:
            stored_config = await self._get_collection_embedder_config(session, collection_name)
            expected_size = stored_config[1] if stored_config else None
            if expected_size is None:
                expected_size = await self._get_index_dimensions(session, names["index"])
            result = await session.run(cast(LiteralString, query), **params)
            rows = await result.data()

        findings: list[dict] = []
        if not rows:
            findings.append({
                "code": "embedding.points_missing",
                "severity": "error",
                "detail": f"No chunk points stored for the source {source}",
            })
            return findings

        missing = 0
        dim_mismatch = 0
        invalid = 0
        for row in rows:
            vector = row.get("embedding")
            if not vector:
                missing += 1
                continue
            if isinstance(vector, (list, tuple)):
                if expected_size is not None and len(vector) != expected_size:
                    dim_mismatch += 1
                if all(v == 0 for v in vector) or any(
                    isinstance(v, float) and (math.isnan(v) or math.isinf(v)) for v in vector
                ):
                    invalid += 1
            else:
                invalid += 1

        if missing:
            findings.append({
                "code": "embedding.vector_missing",
                "severity": "error",
                "detail": f"{missing} points have no vector for the source {source}",
                "count": missing,
                "expected": len(rows),
            })
        if dim_mismatch and expected_size is not None:
            findings.append({
                "code": "embedding.vector_dim_mismatch",
                "severity": "error",
                "detail": (
                    f"{dim_mismatch} points have a vector dimension different from "
                    f"{expected_size} for the source {source}"
                ),
                "count": dim_mismatch,
                "expected": expected_size,
            })
        if invalid:
            findings.append({
                "code": "embedding.vector_invalid",
                "severity": "error",
                "detail": f"{invalid} points have an invalid vector for the source {source}",
                "count": invalid,
                "expected": len(rows),
            })

        ids = [row.get("id") for row in rows]
        duplicates = len(ids) - len(set(ids))
        if duplicates:
            findings.append({
                "code": "embedding.duplicate_point_ids",
                "severity": "error",
                "detail": f"{duplicates} duplicate point ids for the source {source}",
                "count": duplicates,
                "expected": len(ids),
            })

        embedder = self._embedder
        if embedder is None:
            embedder = await self._system_embedder()
        budget = (
            getattr(embedder, "max_input_tokens", None)
            if embedder is not None
            else None
        )
        if budget is None:
            try:
                from cat.env import get_env_bool
                from cat.rabbit_hole.split import embedder_token_budget

                if get_env_bool("CAT_INGESTION_SPLIT_OVERSIZED"):
                    budget = embedder_token_budget()
            except Exception:  # noqa: BLE001 - old core without the split helpers
                budget = None
        if budget is not None:
            tokenizer = (
                getattr(embedder, "_estimate_tokens", None)
                if embedder is not None
                else None
            )
            if tokenizer is None:
                try:
                    from cat.rabbit_hole.split import default_tokenizer

                    tokenizer = default_tokenizer
                except Exception:  # noqa: BLE001 - old core without the split helpers
                    tokenizer = _diagnose_default_tokenizer
            over = sum(
                1 for row in rows
                if tokenizer(str(row.get("content") or "")) > budget
            )
            if over:
                findings.append({
                    "code": "embedding.chunk_over_budget",
                    "severity": "warning",
                    "detail": f"{over} points exceed the token budget {budget} for the source {source}",
                    "count": over,
                    "expected": budget,
                })

        return findings

    # ========== SEARCH METHODS ==========

    @ensure_version
    async def search_in_tenant(
        self,
        collection_name: str,
        query_vector: List[float],
        query_filter: Any = None,
        with_payload: bool = True,
        with_vectors: bool = True,
        limit: int = 10,
        score_threshold: float | None = None,
    ) -> List[ScoredPoint]:
        """Direct vector search (without expansion)."""
        await self._ensure_connected()

        records = await self._run_cached(
            "search_in_tenant",
            self._generation,
            {
                "collection_name": collection_name,
                "tenant_id": self.agent_id,
                "vector": query_vector,
                "limit": limit,
                "threshold": score_threshold or 0.0,
            },
        )

        scored_points = []
        for r in records:
            metadata_dict = _stored_metadata(r["metadata"])
            scored_points.append(ScoredPoint(
                id=r["id"],
                score=r["score"],
                payload={
                    "id": r["id"],
                    "page_content": r["content"],
                    "metadata": metadata_dict,
                },
                vector=r["embedding"] if with_vectors else None,
                version=r.get("version", 0),
            ))
        return scored_points
        
    async def search_prefetched_in_tenant(
        self,
        collection_name: str,
        query: str,
        query_vector: List[float],
        query_filter: Any,
        k: int,
        k_prefetched: int,
        threshold: float,
    ) -> List[ScoredPoint]:
        await self._ensure_connected()

        return await self.search_in_tenant(
            collection_name, query_vector, query_filter, True, True, k, threshold
        )
        
    # ========== UTILITY METHODS ==========
    
    def build_condition(self, key: str, value: Any) -> List:
        return [{"key": key, "match": {"value": value}}]
        
    def filter_from_dict(self, filter_dict: Dict) -> Any:
        if not filter_dict:
            return None
        return {"must": [{"key": k, "match": {"value": v}} for k, v in filter_dict.items()]}

    async def finalize_source_graph(
        self, collection_name: str, source: str, chat_id: Optional[str] = None
    ) -> None:
        """Build the derived structure graph of a source once, after the core's embedding phase stored every batch
        and deleted the stale points (the ingestion route skips the per-batch build)."""
        await self.create_derived_graph_for_source(
            source, [], chat_id, collection_name=collection_name
        )

    async def create_derived_graph_for_source(
        self,
        source: str,
        stored_points: Optional[List[PointStruct]] = None,
        chat_id: Optional[str] = None,
        collection_name: Optional[str] = None,
    ) -> None:
        """
        Create the document-structure graph of a source from its stored points.
        The entity and concept graph is built by the graph phases (phases.py).

        Handles chunkers with different metadata profiles gracefully — only
        creates structure that the available metadata supports.

        The structure is rebuilt from the source's WHOLE ordered document index
        (all batches written so far), so splitting an embedding upsert into
        batches yields the same SourceFile / PART_OF / NEXT / Section /
        Paragraph / FormulaChunk / CHILD_OF / HAS_SUMMARY graph as one call.
        Every write is an idempotent MERGE.

        ``stored_points`` is optional: the ingestion route calls
        ``finalize_source_graph`` with no points after the last embedding batch
        and the structure is built from the store index; the passed points are
        only the fallback when the store returns no rows (e.g. a fake session in
        the unit harnesses).

        Always created (require only source; ordering uses start_index when the
        chunker provides it, falling back to chunk_index, and finally to the
        arrival order of the points):
          - :SourceFile node + [:PART_OF] from each document
          - [:NEXT] edges between consecutive chunks (ordered by start_index,
            then chunk_index)

        Created when chunker provides rich metadata:
          - :Section / :Paragraph labels on documents with chunk_level
          - [:CHILD_OF] from parent_id field (HierarchicalChunker)
          - :FormulaChunk label on documents with has_formula=true
          - [:HAS_SUMMARY] from SourceFile to the CATALOG card
        """
        await self._ensure_connected()
        tenant_id = self.agent_id
        key = provenance_key(source, chat_id)
        formula_ids: List[str] = []
        child_pairs: List[Dict[str, Any]] = []

        # LOCK SCOPE: only the Neo4j derived-graph writes (steps 1-7)
        # run under the tenant write lock. Step 8 (LLM concept
        # extraction) runs OUTSIDE it — it is long non-Neo4j work.
        async with acquire_tenant_write_lock(
            self, None, "create derived graph for source"
        ):
            async with self._get_session() as session:
                # 0 — the source's whole ordered document index (all batches written so far), so the structure is
                # independent of which embedding batch triggered this call. Falls back to the points of this call
                # when the store returns no rows (e.g. a fake session in the unit harnesses).
                index_rows = await self._source_document_index(
                    session, source, chat_id, collection_name
                )
                regular_points, catalogue_id = self._derived_index(index_rows, stored_points or [])
                if not regular_points:
                    return
                regular_points.sort(
                    key=lambda x: x["start_index"]
                    if x.get("start_index") is not None
                    else x["chunk_index"]
                )
                point_ids = [rp["id"] for rp in regular_points]

                # 1 — SourceFile node (idempotent), one per source: its key is the source's provenance key, so a
                # knowledge base file and a chat file with the same name have one each (a node written before the
                # key is swept once its pieces are replaced)
                await session.run(
                    "MERGE (sf:SourceFile {key: $key, tenant_id: $tenant_id}) ON CREATE SET sf.name = $source",
                    key=key,
                    source=source,
                    tenant_id=tenant_id,
                )

                # 2 — PART_OF links
                await session.run(
                    """
                    UNWIND $point_ids AS pid
                    MATCH (d:Document {id: pid, tenant_id: $tenant_id})
                    MATCH (sf:SourceFile {key: $key, tenant_id: $tenant_id})
                    MERGE (d)-[:PART_OF]->(sf)
                    """,
                    point_ids=point_ids,
                    key=key,
                    tenant_id=tenant_id,
                )

                # 3 — NEXT edges between consecutive chunks
                if len(regular_points) > 1:
                    pairs = [
                        {"curr": regular_points[i]["id"], "next": regular_points[i + 1]["id"]}
                        for i in range(len(regular_points) - 1)
                    ]
                    await session.run(
                        """
                        UNWIND $pairs AS pair
                        MATCH (a:Document {id: pair.curr, tenant_id: $tenant_id})
                        MATCH (b:Document {id: pair.next, tenant_id: $tenant_id})
                        MERGE (a)-[:NEXT]->(b)
                        """,
                        pairs=pairs,
                        tenant_id=tenant_id,
                    )

                # 4 — Structure labels (Section / Paragraph) from chunk_level
                if any(rp.get("chunk_level") for rp in regular_points):
                    section_ids = [rp["id"] for rp in regular_points if rp["chunk_level"] == "section"]
                    paragraph_ids = [rp["id"] for rp in regular_points if rp["chunk_level"] == "paragraph"]
                    if section_ids:
                        await session.run(
                            """
                            UNWIND $ids AS pid
                            MATCH (d:Document {id: pid, tenant_id: $tenant_id})
                            SET d:Section
                            """,
                            ids=section_ids,
                            tenant_id=tenant_id,
                        )
                    if paragraph_ids:
                        await session.run(
                            """
                            UNWIND $ids AS pid
                            MATCH (d:Document {id: pid, tenant_id: $tenant_id})
                            SET d:Paragraph
                            """,
                            ids=paragraph_ids,
                            tenant_id=tenant_id,
                        )

                # 5 — FormulaChunk label
                formula_ids = [rp["id"] for rp in regular_points if rp.get("has_formula")]
                if formula_ids:
                    await session.run(
                        """
                        UNWIND $ids AS pid
                        MATCH (d:Document {id: pid, tenant_id: $tenant_id})
                        SET d:FormulaChunk
                        """,
                        ids=formula_ids,
                        tenant_id=tenant_id,
                    )

                # 6 — CHILD_OF from parent_id
                child_pairs = [
                    {"child": rp["id"], "parent": rp["parent_id"]}
                    for rp in regular_points if rp.get("parent_id")
                ]
                if child_pairs:
                    await session.run(
                        """
                        UNWIND $pairs AS pair
                        MATCH (child:Document {id: pair.child, tenant_id: $tenant_id})
                        MATCH (parent:Document {id: pair.parent, tenant_id: $tenant_id})
                        MERGE (child)-[:CHILD_OF]->(parent)
                        """,
                        pairs=child_pairs,
                        tenant_id=tenant_id,
                    )

                # 7 — HAS_SUMMARY from SourceFile to CATALOG card
                if catalogue_id:
                    await session.run(
                        """
                        MATCH (card:Document {id: $card_id, tenant_id: $tenant_id})
                        MATCH (sf:SourceFile {key: $key, tenant_id: $tenant_id})
                        MERGE (sf)-[:HAS_SUMMARY]->(card)
                        """,
                        card_id=catalogue_id,
                        key=key,
                        tenant_id=tenant_id,
                    )

        log.info(
            f"[GraphRAG] Derived graph for '{source}': {len(regular_points)} docs, "
            f"{sum(1 for r in regular_points if r.get('chunk_level') == 'section')} sections, "
            f"{sum(1 for r in regular_points if r.get('chunk_level') == 'paragraph')} paragraphs, "
            f"{len(formula_ids)} formula, {len(child_pairs)} child_of, "
            f"card={'yes' if catalogue_id else 'no'}"
        )

    async def _source_document_index(
        self,
        session,
        source: str,
        chat_id: Optional[str],
        collection_name: Optional[str],
    ) -> List[Dict[str, Any]]:
        """The lightweight index of a source's Documents (id + metadata), across every batch written so far."""
        params: Dict[str, Any] = {
            "tenant_id": self.agent_id,
            "source_fragment": f'"source": {json.dumps(source)}',
        }
        where = ["d.tenant_id = $tenant_id", "d.metadata CONTAINS $source_fragment"]
        if chat_id:
            params["chat_fragment"] = f'"chat_id": {json.dumps(chat_id)}'
            where.append("d.metadata CONTAINS $chat_fragment")
        if collection_name:
            params["collection_name"] = collection_name
            match = (
                "MATCH (c:Collection {name: $collection_name, tenant_id: $tenant_id})"
                "<-[:BELONGS_TO]-(d:Document)"
            )
        else:
            match = "MATCH (d:Document)"
        query = f"""
        {match}
        WHERE {' AND '.join(where)}
        RETURN d.id AS id, d.metadata AS metadata
        ORDER BY d.id
        """
        result = await session.run(cast(LiteralString, query), **params)
        rows = await _result_rows(result)
        return [
            {"id": row["id"], "metadata": _stored_metadata(row.get("metadata"))}
            for row in rows
            if row.get("id") is not None
        ]

    @staticmethod
    def _derived_index(
        index_rows: List[Dict[str, Any]], stored_points: Optional[List[PointStruct]] = None
    ) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        """The ordered document index of the derived graph: the store's rows when present, else the passed points."""
        catalogue_id: Optional[str] = None
        regular_points: List[Dict[str, Any]] = []
        stored_points = stored_points or []
        if index_rows:
            for row in index_rows:
                meta = row["metadata"]
                if meta.get("is_catalogue_card"):
                    catalogue_id = row["id"]
                    continue
                ci = meta.get("chunk_index")
                if ci is not None:
                    regular_points.append({
                        "id": row["id"],
                        "chunk_index": ci,
                        "start_index": meta.get("start_index"),
                        "chunk_level": meta.get("chunk_level"),
                        "parent_id": meta.get("parent_id"),
                        "has_formula": meta.get("has_formula", False),
                    })
            if not regular_points:
                # points written without chunk_index: the store's id order is the stable whole-source order
                for row in index_rows:
                    meta = row["metadata"]
                    if meta.get("is_catalogue_card"):
                        continue
                    regular_points.append({
                        "id": row["id"],
                        "chunk_index": len(regular_points),
                        "start_index": meta.get("start_index"),
                        "chunk_level": meta.get("chunk_level"),
                        "parent_id": meta.get("parent_id"),
                        "has_formula": meta.get("has_formula", False),
                    })
            return regular_points, catalogue_id

        # Fallback: the points of this call (e.g. a fake session in the unit harnesses, or no Document yet).
        for p in stored_points:
            meta = (p.payload or {}).get("metadata", {}) or {}
            if meta.get("is_catalogue_card"):
                catalogue_id = p.id
                continue
            ci = meta.get("chunk_index")
            if ci is not None:
                regular_points.append({
                    "id": p.id,
                    "chunk_index": ci,
                    "start_index": meta.get("start_index"),
                    "chunk_level": meta.get("chunk_level"),
                    "parent_id": meta.get("parent_id"),
                    "has_formula": meta.get("has_formula", False),
                })
        if not regular_points:
            for p in stored_points:
                meta = (p.payload or {}).get("metadata", {}) or {}
                if meta.get("is_catalogue_card"):
                    continue
                regular_points.append({
                    "id": p.id,
                    "chunk_index": len(regular_points),
                    "start_index": meta.get("start_index"),
                    "chunk_level": meta.get("chunk_level"),
                    "parent_id": meta.get("parent_id"),
                    "has_formula": meta.get("has_formula", False),
                })
        return regular_points, catalogue_id

    async def _resolve_agent_llm(self) -> Optional[Any]:
        """Resolve the agent's configured LLM without a ``StrayCat`` reference.

        Used when the LLM concept step runs without a ``stray_cat`` (e.g. the
        concept recompute). The LLM
        is resolved through the official ``ServiceProvider`` against the agent's
        saved ``llm`` config — the same mechanism ``CheshireCat.create`` uses — so
        any configured LLM class works (not just the probe's OpenRouterLLM).

        The plugin manager must be AGENT-scoped (FX-8): the system
        ``BillTheLizard`` singleton's MadHatter has ``context_execute_hook ==
        "lizard"``, so ``execute_hook("factory_allowed_llms", ...)`` calls every
        handler with a ``lizard=`` kwarg and the ``factory_allowed_llms(allowed,
        cat)`` hooks of ``base_plugin``/``grinning_cat_plus`` raise ``TypeError``
        (swallowed by ``execute_hook``) — the configured LLM class never enters
        the allowed list and the factory falls back to ``LLMDefault``. Instead of
        the heavy ``BillTheLizard.get_cheshire_cat(agent_id)`` (which creates a
        FULL ``CheshireCat``: plugin discovery + Redis writes + a second vector
        handler), a lightweight ``MadHatter(agent_id)`` is built that shares the
        system manager's already-loaded hook registry (the same ``CatHook``
        objects the agent's real MadHatter would use) and therefore has
        ``context_execute_hook == "cat"``. Imports are lazy (plugin import-safe
        rule).

        Returns None when the agent has no LLM or resolution fails; callers
        treat that as a configuration error, never as a silent no-op. The
        resolved LLM is cached on the handler so a multi-file ingestion
        resolves it once.
        """
        cached = getattr(self, "_llm", None)
        if cached is not None:
            return cached
        agent_id = getattr(self, "agent_id", None)
        if not agent_id:
            return None
        try:
            # lazy imports (plugin import-safe rule)
            from cat.looking_glass.bill_the_lizard import BillTheLizard
            from cat.looking_glass.mad_hatter.mad_hatter import MadHatter
            from cat.services.service_provider import ServiceProvider

            system_pm = getattr(BillTheLizard(), "plugin_manager", None)
            if system_pm is None or not getattr(system_pm, "hooks", None):
                return None
            # Agent-scoped MadHatter: context_execute_hook == "cat" (the system
            # manager's is "lizard" and breaks factory_allowed_llms — FX-8).
            agent_pm = MadHatter(agent_id)
            agent_pm.hooks = system_pm.hooks
            llm = await ServiceProvider().get_large_language_model(agent_id, agent_pm)
            if llm is None or type(llm).__name__ == "LLMDefault":
                # The dumb fallback LLM is never a usable extractor.
                return None
            self._llm = llm
            return llm
        except Exception as e:  # noqa: BLE001
            log.warning(f"[GraphRAG] Could not resolve agent LLM for '{agent_id}': {e}")
            return None

    _BINARY_REPLACEMENT_RATIO = 0.10
    #: Header every catalogue card starts with. Card text is never source prose.
    _CATALOGUE_CARD_HEADER = "# CATALOGUE CARD"

    @classmethod
    def _looks_binary_content(cls, content: str) -> bool:
        """True when ``content`` is raw bytes decoded as text, not prose.

        PDF/CATALOG card segments decode (with ``errors="replace"``) to NUL
        bytes, a leading ``%PDF`` marker or a flood of U+FFFD. Feeding them to
        the extractor makes the LLM return a valid empty product.
        """
        if not content:
            return False
        if "\x00" in content:
            return True
        if content.lstrip().startswith("%PDF"):
            return True
        sample = content[:4096]
        if not sample:
            return False
        replacements = sample.count("\ufffd")
        return (replacements / len(sample)) >= cls._BINARY_REPLACEMENT_RATIO

    @classmethod
    def _looks_like_catalogue_card_content(cls, content: str) -> bool:
        """True when ``content`` starts with the catalogue-card header."""
        return content.lstrip().startswith(cls._CATALOGUE_CARD_HEADER)

    @staticmethod
    def _point_content_and_metadata(point: Any) -> Tuple[str, Dict[str, Any]]:
        payload = getattr(point, "payload", None) or {}
        content = payload.get("page_content", "") or ""
        metadata = payload.get("metadata", {}) or {}
        return content, metadata

    @classmethod
    def _is_extraction_text_point(cls, content: str, metadata: Dict[str, Any]) -> bool:
        """Whether a point's content+metadata is usable concept-extraction input.

        The exact content-first filter of ``_select_extraction_text_points``: blank,
        image, binary-looking, catalogue-card-header and punctuation-only content
        are dropped; the card FLAGS never veto readable prose.
        """
        if not content.strip():
            return False
        if (
            metadata.get("image") is True
            or metadata.get("image_file")
            or metadata.get("image_mime_type")
        ):
            return False
        if cls._looks_binary_content(content):
            return False
        if cls._looks_like_catalogue_card_content(content):
            return False
        if not any(ch.isalnum() for ch in content):
            return False
        return True

    @classmethod
    def _select_extraction_text_points(
        cls, points: List[Any]
    ) -> List[Any]:
        """Return the stored points usable as concept-extraction input.

        Only TEXT from NON-IMAGE chunks is sent to the LLM, and the decision is
        PURELY content-first: the CATALOG card flags are metadata, never a veto.
        A point is dropped only when its content is provably NOT usable text:

          1. blank content -> dropped (nothing to extract);
          2. IMAGE point (``image: True`` / ``image_file`` / ``image_mime_type``)
             -> dropped: its ``page_content`` is only ``"[Image] …"``, an image
             chunk that must never reach an LLM prompt;
          3. binary-looking content -> dropped EVEN IF unflagged: unreadable
             bytes can never feed the LLM;
          4. content starting with the catalogue-card header -> dropped: it is
             card text, not source prose;
          5. punctuation/whitespace-only content (no alphanumeric) -> dropped
             (nothing meaningful to extract).

        ``full_card`` / ``is_catalogue_card`` / ``is_catalogue_card_segment``
        NEVER drop a point whose content is readable prose: production observed
        real prose chunks carrying leaked card metadata, and content wins.

        Survivors are ordered by ``metadata.start_index`` when present, else
        ``metadata.chunk_index``, ascending; points with neither keep their
        arrival order after the positioned ones.
        """
        selected: List[Tuple[bool, Any, int, Any]] = []
        for arrival, point in enumerate(points):
            content, metadata = cls._point_content_and_metadata(point)
            if not cls._is_extraction_text_point(content, metadata):
                continue
            position = metadata.get("start_index")
            if position is None:
                position = metadata.get("chunk_index")
            selected.append(
                (position is None, position if position is not None else 0, arrival, point)
            )
        selected.sort(key=lambda item: (item[0], item[1], item[2]))
        return [item[3] for item in selected]

    def _plan_extraction_batches(
        self, points: List[Any], source: Optional[str] = None
    ) -> Dict[str, Any]:
        """Plan deterministic extraction batches over ordered extraction points.

        ``points`` are the ordered usable extraction points (the output of
        ``_select_extraction_text_points``); blank-content points are ignored. The
        planner is pure/deterministic and independent of LLM calls so later stages
        can reuse the same plan.

        Window rule (greedy, matching the selector's crossing-chunk cutoff):
        accumulate points in order until adding the next point would make the
        batch's summed content length exceed ``concept_extraction_batch_chars``;
        include that crossing point in the current batch, then close the batch.
        A single point larger than the batch budget is therefore its own batch.
        Batch text is the point contents joined with ``"\\n\\n"`` (never truncated
        here).

        Overlap rule: when starting a new batch, seed it with trailing points from
        the previous batch (in their original order) whose combined content length
        is <= ``concept_extraction_batch_overlap_chars``; stop before the first
        trailing point that would exceed the overlap budget. A point never appears
        twice within one batch, and every new batch adds at least one new point
        (forward progress), even when the overlap seed covers the whole previous
        batch or already exceeds the batch budget.

        Max-batches rule: stop after ``concept_extraction_max_batches`` batches.
        If usable points remain, ``truncated`` is True, only the budgeted batches
        are returned, and a warning with source/point/char counts is logged.

        Returns ``{"batches": [{"batch_index", "text", "point_refs"}], "truncated",
        "total_points", "planned_points", "total_chars", "planned_chars",
        "batch_chars", "max_batches", "overlap_chars"}``. Each ``point_refs`` entry
        preserves ``id``, ``metadata``, ``content_len``, ``start_index``,
        ``chunk_index``, ``page`` and ``arrival_index`` (index in ``points``).
        """
        batch_chars = max(1, int(self._concept_extraction_batch_chars))
        max_batches = max(1, int(self._concept_extraction_max_batches))
        overlap_chars = max(0, int(self._concept_extraction_batch_overlap_chars))

        usable: List[Tuple[int, Any, str, Dict[str, Any]]] = []
        for arrival_index, point in enumerate(points):
            content, metadata = self._point_content_and_metadata(point)
            if not content.strip():
                continue
            usable.append((arrival_index, point, content, metadata))

        total_points = len(usable)
        total_chars = sum(len(item[2]) for item in usable)
        batches: List[Dict[str, Any]] = []
        planned_indices: set[int] = set()
        truncated = False
        next_index = 0
        previous_indices: List[int] = []

        while next_index < total_points:
            if len(batches) >= max_batches:
                truncated = True
                break

            seed_indices: List[int] = []
            if previous_indices and overlap_chars > 0:
                overlap_total = 0
                for index in reversed(previous_indices):
                    length = len(usable[index][2])
                    if overlap_total + length > overlap_chars:
                        break
                    seed_indices.append(index)
                    overlap_total += length
                seed_indices.reverse()

            batch_indices = list(seed_indices)
            batch_total = sum(len(usable[index][2]) for index in batch_indices)
            start_new = next_index
            while next_index < total_points:
                length = len(usable[next_index][2])
                if batch_indices and batch_total + length > batch_chars:
                    # Crossing point: include it, then close the batch.
                    batch_indices.append(next_index)
                    batch_total += length
                    next_index += 1
                    break
                batch_indices.append(next_index)
                batch_total += length
                next_index += 1
                if batch_total > batch_chars:
                    break
            if next_index == start_new:
                # Defensive: always make forward progress with at least one new point.
                batch_indices.append(next_index)
                next_index += 1

            point_refs: List[Dict[str, Any]] = []
            for index in batch_indices:
                arrival_index, point, content, metadata = usable[index]
                point_id = getattr(point, "id", None)
                if point_id is None:
                    point_id = (getattr(point, "payload", None) or {}).get("id")
                point_refs.append(
                    {
                        "id": point_id,
                        "metadata": dict(metadata),
                        "content_len": len(content),
                        "start_index": metadata.get("start_index"),
                        "chunk_index": metadata.get("chunk_index"),
                        "page": metadata.get("page"),
                        "arrival_index": arrival_index,
                    }
                )
                planned_indices.add(index)
            batches.append(
                {
                    "batch_index": len(batches),
                    "text": "\n\n".join(usable[index][2] for index in batch_indices),
                    "point_refs": point_refs,
                }
            )
            previous_indices = batch_indices

        planned_points = len(planned_indices)
        planned_chars = sum(len(usable[index][2]) for index in planned_indices)
        if truncated:
            log.warning(
                f"[GraphRAG] Extraction batch plan for '{source or 'unknown'}' truncated: "
                f"{planned_points}/{total_points} point(s), "
                f"{planned_chars}/{total_chars} char(s) within "
                f"{max_batches} batch(es) of {batch_chars} char(s)"
            )
        return {
            "batches": batches,
            "truncated": truncated,
            "total_points": total_points,
            "planned_points": planned_points,
            "total_chars": total_chars,
            "planned_chars": planned_chars,
            "batch_chars": batch_chars,
            "max_batches": max_batches,
            "overlap_chars": overlap_chars,
        }

    @staticmethod
    def _concept_batch_key(
        source: str | None, stage: str, index: int
    ) -> str:
        """Key of one batch/group timeout/attempt state: ``source|stage|index``."""
        return f"{source if source is not None else ''}|{stage}|{index}"

    @staticmethod
    def _concept_progress_key_component(value: Any) -> str:
        """Bounded, key-safe rendering of one progress-key component."""
        text = "" if value is None else str(value)
        if not text:
            return ""
        if len(text) <= 64 and re.fullmatch(r"[A-Za-z0-9._-]+", text):
            return text
        return "h" + hashlib.sha256(text.encode()).hexdigest()[:32]

    @classmethod
    def _concept_progress_key(
        cls,
        *,
        agent: Any = None,
        collection: Any = None,
        chat_id: Any = None,
        source: Any = None,
        content_hash: Any = "",
        fingerprint: Any = "",
        plan_hash: Any = "",
    ) -> str:
        """Deterministic, bounded progress key for one source extraction.

        Includes every material component of the extraction identity: agent,
        collection, chat, source, content hash, concept fingerprint and batch
        plan hash. Long or unsafe components are replaced by a bounded hash so
        the key length stays bounded regardless of source names.
        """
        parts = [
            "graphrag",
            "concept_progress",
            f"v{CONCEPT_PROGRESS_VERSION}",
            cls._concept_progress_key_component(agent),
            cls._concept_progress_key_component(collection),
            cls._concept_progress_key_component(chat_id),
            cls._concept_progress_key_component(source),
            cls._concept_progress_key_component(content_hash),
            cls._concept_progress_key_component(fingerprint),
            cls._concept_progress_key_component(plan_hash),
        ]
        return ":".join(parts)

    @staticmethod
    def _concept_content_hash(batches: List[Dict[str, Any]]) -> str:
        """Hash of the planned batch contents (never stores the raw text)."""
        hasher = hashlib.sha256()
        for position, batch in enumerate(batches or []):
            if not isinstance(batch, dict):
                continue
            text = batch.get("text")
            if not isinstance(text, str):
                text = ""
            hasher.update(str(batch.get("batch_index", position)).encode())
            hasher.update(b":")
            hasher.update(text.encode())
            hasher.update(b"\x00")
        return hasher.hexdigest()

    def _concept_plan_hash(self, batches: List[Dict[str, Any]]) -> str:
        """Hash of the batch plan structure and settings (no raw source text)."""
        summary = {
            "batch_chars": int(self._concept_extraction_batch_chars),
            "max_batches": int(self._concept_extraction_max_batches),
            "overlap_chars": int(self._concept_extraction_batch_overlap_chars),
            "batches": [
                {
                    "batch_index": batch.get("batch_index", position),
                    "text_hash": hashlib.sha256(
                        str(batch.get("text") or "").encode()
                    ).hexdigest(),
                    "point_refs": [
                        {
                            "id": None
                            if ref.get("id") is None
                            else str(ref.get("id")),
                            "arrival_index": ref.get("arrival_index"),
                            "content_len": ref.get("content_len"),
                            "start_index": ref.get("start_index"),
                            "chunk_index": ref.get("chunk_index"),
                            "page": ref.get("page"),
                        }
                        for ref in (batch.get("point_refs") or [])
                        if isinstance(ref, dict)
                    ],
                }
                for position, batch in enumerate(batches or [])
                if isinstance(batch, dict)
            ],
        }
        payload = json.dumps(
            summary,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    @staticmethod
    def _concept_relation_group_plan_hash(
        groups: List[Dict[str, Any]]
    ) -> str:
        """Hash of the relation-group plan (concept order/identity, no raw text)."""
        summary = [
            {
                "group_index": group.get("group_index"),
                "start_index": group.get("start_index"),
                "end_index": group.get("end_index"),
                "concepts": [
                    [str(c.get("text") or ""), str(c.get("type") or "")]
                    for c in (group.get("concepts") or [])
                    if isinstance(c, dict)
                ],
            }
            for group in (groups or [])
            if isinstance(group, dict)
        ]
        payload = json.dumps(
            summary,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    async def _concept_progress_context(
        self,
        *,
        source: str | None,
        collection_name: str | None = None,
        chat_id: str | None = None,
        batches: List[Dict[str, Any]],
        fingerprint: str | None = None,
        gen: str | None = None,
        batch_source: str | None = None,
    ) -> Dict[str, Any]:
        """Build the progress identity/context for one source extraction."""
        fp = fingerprint
        if fp is None:
            fp = await self._concept_fingerprint()
        batches = batches or []
        content_hash = self._concept_content_hash(batches)
        plan_hash = self._concept_plan_hash(batches)
        context: Dict[str, Any] = {
            "agent": self.agent_id,
            "collection": collection_name or "",
            "chat_id": chat_id or "",
            "source": source or "",
            "batch_source": batch_source if batch_source is not None else (source or ""),
            "content_hash": content_hash,
            "fingerprint": fp,
            "plan_hash": plan_hash,
            "generation": gen,
            "batch_count": len(batches),
            "group_count": None,
        }
        context["key"] = self._concept_progress_key(
            agent=context["agent"],
            collection=context["collection"],
            chat_id=context["chat_id"],
            source=context["source"],
            content_hash=content_hash,
            fingerprint=fp,
            plan_hash=plan_hash,
        )
        return context

    @staticmethod
    def _new_concept_progress(context: Dict[str, Any]) -> Dict[str, Any]:
        """Fresh versioned progress payload for ``context``."""
        return {
            "version": CONCEPT_PROGRESS_VERSION,
            "agent": context.get("agent"),
            "collection": context.get("collection"),
            "chat_id": context.get("chat_id"),
            "source": context.get("source"),
            "content_hash": context.get("content_hash"),
            "fingerprint": context.get("fingerprint"),
            "plan_hash": context.get("plan_hash"),
            "generation": context.get("generation"),
            "updated_at": time.time(),
            "completed_batches": [],
            "completed_groups": [],
            "concepts": [],
            "relations": [],
            "dropped_unknown_endpoints": 0,
            "stage1_done": False,
            "stage2_done": False,
            "split_state": {},
            "timeout_factors": {},
            "attempts": {},
        }

    @staticmethod
    def _concept_progress_matches(
        payload: Any, context: Dict[str, Any]
    ) -> bool:
        """Whether a persisted payload belongs to the current extraction identity."""
        if not isinstance(payload, dict):
            return False
        if payload.get("version") != CONCEPT_PROGRESS_VERSION:
            return False
        for field in (
            "agent",
            "collection",
            "chat_id",
            "source",
            "content_hash",
            "fingerprint",
            "plan_hash",
        ):
            if payload.get(field) != context.get(field):
                return False
        if payload.get("generation") != context.get("generation"):
            return False
        return True

    @staticmethod
    def _purge_expired_concept_progress_fallback() -> None:
        """Drop expired in-memory fallback entries."""
        now = time.time()
        expired = [
            key
            for key, entry in _CONCEPT_PROGRESS_FALLBACK.items()
            if not isinstance(entry, dict)
            or (
                isinstance(entry.get("expires_at"), (int, float))
                and entry["expires_at"] <= now
            )
        ]
        for key in expired:
            _CONCEPT_PROGRESS_FALLBACK.pop(key, None)

    @classmethod
    def _read_concept_progress_fallback(
        cls, key: str
    ) -> Dict[str, Any] | None:
        """Read one non-expired in-memory fallback progress payload."""
        entry = _CONCEPT_PROGRESS_FALLBACK.get(key)
        if not isinstance(entry, dict):
            return None
        expires_at = entry.get("expires_at")
        if isinstance(expires_at, (int, float)) and expires_at <= time.time():
            _CONCEPT_PROGRESS_FALLBACK.pop(key, None)
            return None
        payload = entry.get("payload")
        if not isinstance(payload, dict):
            return None
        return json.loads(json.dumps(payload))

    @staticmethod
    def _write_concept_progress_fallback(
        key: str, payload: Dict[str, Any], ttl: int
    ) -> None:
        """Store one progress payload in the bounded in-memory fallback."""
        _CONCEPT_PROGRESS_FALLBACK[key] = {
            "payload": json.loads(json.dumps(payload)),
            "expires_at": time.time() + max(0, int(ttl)),
        }

    async def _load_concept_progress(
        self, context: Dict[str, Any]
    ) -> Dict[str, Any] | None:
        """Load and validate the persisted progress for ``context``.

        Uses the core ``cat.db.crud`` JSON helper. On Redis/import failure it
        logs a warning and reads the in-memory fallback keyed by the progress
        key; stale payloads (version/fingerprint/plan/generation mismatch) are
        cleared and ignored.
        """
        key = context["key"]
        self._purge_expired_concept_progress_fallback()
        payload: Any = None
        try:
            from cat.db import crud

            value, legacy = await crud.read_json_or_legacy_string(key)
            if legacy:
                try:
                    await crud.delete(key)
                except Exception:  # noqa: BLE001 - best-effort stale cleanup
                    pass
                value = None
            payload = value
            if payload is None:
                payload = self._read_concept_progress_fallback(key)
            else:
                _CONCEPT_PROGRESS_FALLBACK.pop(key, None)
        except Exception as e:  # noqa: BLE001 - Redis/import failure -> fallback
            log.warning(
                "[GraphRAG] Concept extraction progress store unavailable; "
                f"using in-memory fallback for '{key}': "
                f"{type(e).__name__}: {e}"
            )
            payload = self._read_concept_progress_fallback(key)
        if payload is None:
            return None
        if not self._concept_progress_matches(payload, context):
            log.warning(
                f"[GraphRAG] Ignoring stale concept extraction progress for "
                f"'{key}' (version/fingerprint/plan/generation mismatch)"
            )
            await self._clear_concept_progress(key)
            return None
        return payload

    def _bound_concept_progress_payload(
        self, payload: Dict[str, Any], context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Bound a progress payload to the settings-driven caps and plan sizes."""
        payload = payload if isinstance(payload, dict) else {}
        source = str(context.get("batch_source") or context.get("source") or "")
        prefix = f"{source}|"
        batch_count = context.get("batch_count")
        group_count = context.get("group_count")
        max_batches = max(1, int(self._concept_extraction_max_batches))
        max_calls = max(1, int(self._concept_relation_max_calls))
        max_concepts = max(
            1, int(self._concept_extraction_max_concepts_per_batch)
        )
        max_relations = max(1, int(self._concept_relation_max_per_call))
        batch_limit = (
            int(batch_count)
            if isinstance(batch_count, int) and batch_count > 0
            else 0
        )
        group_limit = (
            int(group_count)
            if isinstance(group_count, int) and group_count > 0
            else max_calls
        )

        def _indices(values: Any, limit: int) -> List[int]:
            result: List[int] = []
            if not isinstance(values, list):
                return result
            for value in values:
                if (
                    isinstance(value, int)
                    and not isinstance(value, bool)
                    and 0 <= value < limit
                    and value not in result
                ):
                    result.append(value)
            return sorted(result)[:limit]

        payload["completed_batches"] = _indices(
            payload.get("completed_batches"), batch_limit
        )
        payload["completed_groups"] = _indices(
            payload.get("completed_groups"), group_limit
        )
        concept_limit = (
            min(batch_limit or max_batches, max_batches) * max_concepts
        )
        relations_limit = (
            min(group_limit or max_calls, max_calls) * max_relations
        )
        concepts = payload.get("concepts")
        if not isinstance(concepts, list):
            concepts = []
        payload["concepts"] = concepts[:concept_limit] if concept_limit else []
        relations = payload.get("relations")
        if not isinstance(relations, list):
            relations = []
        payload["relations"] = (
            relations[:relations_limit] if relations_limit else []
        )

        map_limit = max_batches + max_calls

        def _filter_map(mapping: Any) -> Dict[str, int]:
            result: Dict[str, int] = {}
            if not isinstance(mapping, dict):
                return result
            for key, value in mapping.items():
                if len(result) >= map_limit:
                    break
                if not isinstance(key, str) or not key.startswith(prefix):
                    continue
                parts = key.rsplit("|", 2)
                if len(parts) != 3 or parts[1] not in ("stage1", "stage2", "custom"):
                    continue
                try:
                    index = int(parts[2])
                except ValueError:
                    continue
                if parts[1] in ("stage1", "custom"):
                    if index < 0 or index >= max(batch_limit, 1):
                        continue
                else:
                    if index < 0 or index >= max(group_limit, 1):
                        continue
                try:
                    number = int(value)
                except (TypeError, ValueError):
                    continue
                if number < 1:
                    continue
                result[key] = number
            return result

        payload["timeout_factors"] = _filter_map(
            payload.get("timeout_factors")
        )
        payload["attempts"] = _filter_map(payload.get("attempts"))

        split_state = payload.get("split_state")
        if not isinstance(split_state, dict):
            split_state = {}
        max_depth = max(0, int(self._concept_extraction_max_split_depth))
        max_children = max(1, 2 ** (max_depth + 1) - 1)
        bounded_split: Dict[str, Any] = {}
        for key, state in split_state.items():
            if len(bounded_split) >= map_limit:
                break
            if not isinstance(key, str) or not key.startswith(prefix):
                continue
            parts = key.rsplit("|", 2)
            if len(parts) != 3 or parts[1] not in ("stage1", "stage2", "custom"):
                continue
            if not isinstance(state, dict):
                continue
            completed = state.get("completed_children")
            if not isinstance(completed, list):
                completed = []
            completed = [
                value
                for value in completed
                if isinstance(value, int) and not isinstance(value, bool)
            ][:max_children]
            depth = state.get("depth", 0)
            if not isinstance(depth, (int, float)) or isinstance(depth, bool):
                depth = 0
            try:
                index = int(state.get("index", parts[2]))
            except (TypeError, ValueError):
                index = 0
            bounded_state = {
                "stage": state.get("stage", parts[1]),
                "index": index,
                "depth": int(depth),
                "split": bool(state.get("split", False)),
                "completed_children": completed,
                "last_status": state.get("last_status"),
            }
            # Preserve the nested dict identity too: the split runner holds a
            # reference to this state while its split tree is running.
            state.clear()
            state.update(bounded_state)
            bounded_split[key] = state
        # Mutate the existing dict in place: callers hold a reference to it
        # while a batch/group split tree is still running.
        split_state.clear()
        split_state.update(bounded_split)
        payload["split_state"] = split_state
        try:
            payload["dropped_unknown_endpoints"] = int(
                payload.get("dropped_unknown_endpoints") or 0
            )
        except (TypeError, ValueError):
            payload["dropped_unknown_endpoints"] = 0
        payload["version"] = CONCEPT_PROGRESS_VERSION
        for field in (
            "agent",
            "collection",
            "chat_id",
            "source",
            "content_hash",
            "fingerprint",
            "plan_hash",
            "generation",
        ):
            payload[field] = context.get(field)
        return payload

    async def _save_concept_progress(
        self, context: Dict[str, Any], payload: Dict[str, Any]
    ) -> None:
        """Persist the bounded, versioned progress payload with the settings TTL."""
        key = context["key"]
        payload = self._bound_concept_progress_payload(payload, context)
        payload["updated_at"] = time.time()
        ttl = int(self._concept_extraction_progress_ttl_seconds)
        try:
            from cat.db import crud

            await crud.store_json(key, payload, expire=ttl)
            _CONCEPT_PROGRESS_FALLBACK.pop(key, None)
        except Exception as e:  # noqa: BLE001 - Redis/import failure -> fallback
            log.warning(
                "[GraphRAG] Concept extraction progress store unavailable; "
                f"using in-memory fallback for '{key}': "
                f"{type(e).__name__}: {e}"
            )
            self._write_concept_progress_fallback(key, payload, ttl)

    async def _clear_concept_progress(self, context_or_key: Any) -> None:
        """Delete the persisted progress (and any in-memory fallback) for a key."""
        key = (
            context_or_key.get("key")
            if isinstance(context_or_key, dict)
            else context_or_key
        )
        if not key:
            return
        _CONCEPT_PROGRESS_FALLBACK.pop(key, None)
        try:
            from cat.db import crud

            await crud.delete(key)
        except Exception as e:  # noqa: BLE001 - best-effort cleanup
            log.warning(
                f"[GraphRAG] Could not delete concept extraction progress "
                f"'{key}' ({type(e).__name__}: {e}); removed from in-memory "
                "fallback"
            )

    async def _extract_concept_relations(
        self,
        source: str,
        stored_points: List["PointStruct"],
        stray_cat=None,
        gen: str | None = None,
        llm=None,
        stored_count: Optional[int] = None,
        document_ids: Optional[List[str]] = None,
        collection_name: Optional[str] = None,
        chat_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run LLM concept/relation extraction for one source.

        ``stored_points`` is the selector output (the ordered prefix of the source's usable
        text points); the usable points are planned into deterministic settings-driven batches
        (``_plan_extraction_batches``). The default prompt mode runs the two-stage pipeline:
        Stage 1 extracts concepts per batch with known-concept feedback
        (``_extract_concepts_in_batches``) and Stage 2 extracts relations over sliding groups
        of all global deduplicated concepts (``_extract_relations_in_groups``), reusing the
        split-aware batch runner (``_run_extraction_batch_with_split``) so provider length
        limits split recursively. A custom ``concept_relations_prompt`` runs one-stage per
        planned batch with the custom combined prompt and merges the results with the same
        normalization (no injected item caps); it also persists per-batch progress and uses
        independent per-batch timeout/attempt state. Both paths merge concepts/relations, drop
        unknown relation endpoints before the store, and call ``_store_concept_relations``
        once. ``stored_count`` is the source's real stored point count when the selector
        returned nothing (all-binary/card source), so the empty-extraction warning keeps the
        real count. Defaults to ``len(stored_points)``. ``document_ids`` is the full list of
        the source's stored document ids for provenance (PROVENANCE edges and
        ``source_documents`` metadata); when omitted it falls back to the ids of
        ``stored_points``. ``collection_name``/``chat_id`` are the progress key
        context components (direct callers may omit them; empty components are
        used). Progress is persisted outside Neo4j per source/batch plan and
        cleared on done or terminal error; budget exhaustion (core phase
        retry) leaves it for the next rerun to resume.

        Returns a ``PhaseResult``-compatible dict: ``{"status": "done"}`` with
        the extracted product on success, ``{"status": "not_ready"}`` for a
        transient LLM failure (retried inside the phase's budget) and
        ``{"status": "error", "reason": ...}`` for a permanent one (including a
        store failure, which returns a truthful error so a retry calls the
        store again). A VALID LLM call that returns an empty product on
        non-empty text is ``done`` with an ``empty-extraction`` warning (the
        phase ran, the content has no concepts/relations) and ``processed=0``;
        a phase that produced nothing because the LLM could NOT run stays
        ``not_ready`` / ``error``.
        """
        count = stored_count if stored_count is not None else len(stored_points)
        # the points are ONE source's (scoped by its chat): its provenance key, also for the retry counter
        chat_ids = {((getattr(p, "payload", None) or {}).get("metadata") or {}).get("chat_id") for p in stored_points}
        provenance = provenance_key(source, next(iter(chat_ids)) if len(chat_ids) == 1 else None)
        tenant_id = self.agent_id

        # Plan deterministic batches over the ordered usable points (settings-driven
        # batch chars/max batches/overlap). Only TEXT from NON-IMAGE chunks is input:
        # image points ("[Image] …"), catalogue-card text (a card header), raw PDF
        # bytes and any other binary-looking content are dropped, and the survivors
        # are ordered by start_index/chunk_index. Card FLAGS never drop readable
        # prose: a chunk that merely inherited card metadata is still real text
        # (content wins).
        ordered_points = self._select_extraction_text_points(stored_points)
        plan = self._plan_extraction_batches(ordered_points, source=source)
        # The planner logs the truncation warning (source/point/char counts) when capped.
        texts: List[str] = []
        seen_points: set[Tuple[Any, Any]] = set()
        for batch in plan["batches"]:
            for ref in batch["point_refs"]:
                point_id = ref.get("id")
                arrival_index = ref.get("arrival_index")
                key = ("id", str(point_id)) if point_id is not None else ("arrival", arrival_index)
                if key in seen_points:
                    continue
                seen_points.add(key)
                content = (ordered_points[arrival_index].payload or {}).get("page_content", "")
                if not content or not content.strip():
                    continue
                texts.append(content)

        combined = "\n\n".join(texts)

        # Progress identity/context for this extraction (no raw source text):
        # the concept fingerprint is resolved once here and reused for the
        # final store tag when the caller did not pass an explicit generation.
        fingerprint = await self._concept_fingerprint()
        progress_context = await self._concept_progress_context(
            source=source,
            collection_name=collection_name,
            chat_id=chat_id,
            batches=plan["batches"],
            fingerprint=fingerprint,
            gen=gen,
            batch_source=provenance,
        )

        # Resolve the LLM to use: an explicit ``llm`` wins, then the stray's
        # LLM (hook path), then a self-contained resolve from the agent config
        # (no stray_cat). A missing/default LLM is a
        # CONFIGURATION error, never a silent no-op.
        if llm is None:
            if stray_cat is not None:
                llm = getattr(stray_cat, "large_language_model", None)
            if not self._is_usable_llm(llm):
                llm = await self._resolve_agent_llm()
        if not self._is_usable_llm(llm):
            log.error(
                "[GraphRAG] No usable LLM configured for graph concept "
                f"extraction of '{source}'"
            )
            await self._clear_concept_progress(progress_context)
            self._clear_concept_timeout(provenance)
            return {
                "status": "error",
                "reason": "no LLM configured for graph concept extraction",
            }

        if not combined.strip():
            # No LLM is invoked on content that has no readable text. When the
            # store did return points but ALL of them were card/binary, that is
            # a completed extraction with the ``empty-extraction`` warning
            # (genuinely unreadable input), not a retryable failure.
            if count:
                log.warning(
                    f"[GraphRAG] No usable text in {count} point(s) "
                    f"for '{source}' (all image/card/binary)"
                )
                await self._clear_concept_progress(progress_context)
                self._clear_concept_timeout(provenance)
                return {
                    "status": "done",
                    "warnings": [
                        {
                            "code": "empty-extraction",
                            "message": (
                                f"no usable text in {count} "
                                f"point(s) for '{source}'"
                            ),
                        }
                    ],
                    "processed": 0,
                }
            # No input text is not an LLM failure: there is simply nothing to
            # extract. A phase over empty input truthfully produced no product.
            await self._clear_concept_progress(progress_context)
            self._clear_concept_timeout(provenance)
            return {"status": "done", "processed": 0}

        attempt = self._next_concept_attempt(provenance)
        prompt_mode = _concept_relations_prompt_mode(self._concept_relations_prompt)
        if prompt_mode == "default":
            stage1 = await self._extract_concepts_in_batches(
                plan["batches"],
                ordered_points,
                llm=llm,
                attempt=attempt,
                source=provenance,
                progress_context=progress_context,
                retain_progress=True,
            )
            if stage1.get("status") != "done":
                if stage1.get("status") == "error":
                    await self._clear_concept_progress(progress_context)
                    self._clear_concept_batch_source_state(provenance)
                return self._handle_extraction_failure(
                    stage1, source, provenance
                )
            stage2 = await self._extract_relations_in_groups(
                stage1.get("concepts", []),
                plan["batches"],
                llm=llm,
                attempt=attempt,
                source=provenance,
                progress_context=progress_context,
                retain_progress=True,
            )
            if stage2.get("status") != "done":
                if stage2.get("status") == "error":
                    await self._clear_concept_progress(progress_context)
                    self._clear_concept_batch_source_state(provenance)
                return self._handle_extraction_failure(
                    stage2, source, provenance
                )
            concepts = stage1.get("concepts", [])
            relation_list = stage2.get("relations", [])
        else:
            # Custom one-stage per-batch path: same persisted progress and
            # per-batch timeout/attempt state as the default pipeline, while
            # keeping the custom prompt free of injected item caps/guidance.
            progress = await self._load_concept_progress(progress_context)
            if progress is None:
                self._clear_concept_batch_source_state(provenance)
                progress = self._new_concept_progress(progress_context)
            else:
                self._restore_concept_batch_state(progress)
            concepts = [
                concept
                for concept in (progress.get("concepts") or [])
                if isinstance(concept, dict)
            ]
            raw_relations = [
                relation
                for relation in (progress.get("relations") or [])
                if isinstance(relation, dict)
            ]
            completed = {
                index
                for index in (progress.get("completed_batches") or [])
                if isinstance(index, int) and not isinstance(index, bool)
            }
            split_states = progress.setdefault("split_state", {})
            if not isinstance(split_states, dict):
                split_states = {}
                progress["split_state"] = split_states

            async def save_progress() -> None:
                progress["concepts"] = concepts
                progress["relations"] = raw_relations
                self._sync_concept_batch_state(progress, provenance)
                await self._save_concept_progress(progress_context, progress)

            for position, batch in enumerate(plan["batches"]):
                batch_index = batch.get("batch_index", position)
                if not isinstance(batch_index, int):
                    batch_index = position
                if batch_index in completed:
                    continue
                point_texts = self._batch_point_texts(batch, ordered_points)
                if not point_texts:
                    completed.add(batch_index)
                    progress["completed_batches"] = sorted(completed)
                    await save_progress()
                    continue
                batch_key = self._concept_batch_key(
                    provenance, "custom", batch_index
                )
                batch_attempt = self._next_concept_batch_attempt(
                    batch_key, attempt
                )
                batch_split_state = split_states.get(batch_key)
                if not isinstance(batch_split_state, dict):
                    batch_split_state = {}
                batch_split_state.clear()
                batch_split_state.update(
                    {
                        "stage": "custom",
                        "index": batch_index,
                        "depth": 0,
                        "split": False,
                        "completed_children": [],
                        "last_status": None,
                    }
                )
                split_states[batch_key] = batch_split_state

                async def extract_fn(
                    text: str,
                    *,
                    llm: Any,
                    attempt: int = 1,
                    source: str | None = None,
                    _timeout_key: str = batch_key,
                ) -> Dict[str, Any]:
                    return await self._llm_extract_relations(
                        text,
                        llm=llm,
                        attempt=attempt,
                        source=source,
                        timeout_key=_timeout_key,
                    )

                outcome = await self._run_extraction_batch_with_split(
                    point_texts,
                    llm=llm,
                    attempt=batch_attempt,
                    source=provenance,
                    extract_fn=extract_fn,
                    split_state=batch_split_state,
                    on_split_progress=save_progress,
                )
                if outcome.get("status") == "done":
                    self._merge_concepts(
                        concepts,
                        outcome.get("concepts", []),
                        batch_index=batch_index,
                    )
                    raw_relations.extend(outcome.get("relations", []))
                    completed.add(batch_index)
                    progress["completed_batches"] = sorted(completed)
                    self._clear_concept_batch_state(batch_key)
                    split_states.pop(batch_key, None)
                    await save_progress()
                    continue
                progress["concepts"] = concepts
                progress["relations"] = raw_relations
                if outcome.get("status") == "error":
                    await self._clear_concept_progress(progress_context)
                    self._clear_concept_batch_source_state(provenance)
                else:
                    self._sync_concept_batch_state(progress, provenance)
                    await self._save_concept_progress(
                        progress_context, progress
                    )
                return self._handle_extraction_failure(
                    outcome, source, provenance
                )
            progress["concepts"] = concepts
            progress["relations"] = raw_relations
            progress["stage1_done"] = True
            self._sync_concept_batch_state(progress, provenance)
            await self._save_concept_progress(progress_context, progress)
            relation_list = []
            self._merge_relations(
                relation_list, raw_relations, concepts, source=provenance
            )

        relations = {
            "concepts": concepts,
            "relations": relation_list,
        }

        # A VALID LLM call that returned empty concepts AND relations on
        # non-empty text is a ``done`` phase with an ``empty-extraction``
        # warning: the call ran, the content simply has no concepts. This is
        # distinct from every "could not run" path (timeout, schema error,
        # no LLM), which stays ``not_ready`` / ``error`` in
        # ``_llm_extract_relations``.
        if not relations["concepts"] and not relations["relations"]:
            self._clear_concept_attempt(provenance)
            self._clear_concept_timeout(provenance)
            await self._clear_concept_progress(progress_context)
            log.warning(
                f"[GraphRAG] LLM extraction found no concepts or relations in "
                f"{len(combined)} chars for '{source}'"
            )
            return {
                "status": "done",
                "warnings": [
                    {
                        "code": "empty-extraction",
                        "message": (
                            f"no concepts or relations found in "
                            f"{len(combined)} chars for '{source}'"
                        ),
                    }
                ],
                "processed": 0,
            }

        # Every concept created from this source is provenance-linked to the
        # documents (the file's chunks) that produced it, so the deletion
        # cascade can prune it when ALL of them are gone. The caller passes
        # every source document id (the LLM text is only the selected prefix);
        # direct callers without it fall back to the stored points' ids.
        if document_ids is None:
            document_ids = [p.id for p in stored_points if getattr(p, "id", None)]
        else:
            document_ids = list(document_ids)

        # The store tags every node/edge with the config generation: the
        # recompute path (todo 12) passes its target gen explicitly, while the
        # ingestion path (todo 9) falls back to the current config fingerprint.
        concept_gen = gen or fingerprint
        try:
            await self._store_concept_relations(
                tenant_id,
                relations,
                source=provenance,
                document_ids=document_ids,
                concept_gen=concept_gen,
            )
        except Exception as e:  # noqa: BLE001 - truthful error outcome
            log.error(
                f"[GraphRAG] Failed to store concept relations for '{source}': "
                f"{type(e).__name__}: {e}"
            )
            self._clear_concept_attempt(provenance)
            self._clear_concept_timeout(provenance)
            self._clear_concept_batch_source_state(provenance)
            await self._clear_concept_progress(progress_context)
            return {
                "status": "error",
                "reason": (
                    f"failed to store concept relations: "
                    f"{type(e).__name__}: {e}"
                ),
            }
        self._clear_concept_attempt(provenance)
        self._clear_concept_timeout(provenance)
        self._clear_concept_batch_source_state(provenance)
        await self._clear_concept_progress(progress_context)
        log.info(
            f"[GraphRAG] Stored {len(relations.get('relations', []))} concept relations for '{source}'"
        )
        return {"status": "done", "processed": len(relations.get("relations", []))}

    @classmethod
    def _batch_point_texts(
        cls, batch: Dict[str, Any], ordered_points: List[Any]
    ) -> List[str]:
        """Ordered point contents of a planned batch (for point-boundary splits).

        ``point_refs`` carry the ``arrival_index`` into ``ordered_points`` (the
        same list passed to ``_plan_extraction_batches``). When refs are absent
        or unusable, fall back to the batch's joined ``text`` as one point.
        """
        texts: List[str] = []
        for ref in batch.get("point_refs") or []:
            arrival_index = ref.get("arrival_index")
            if not isinstance(arrival_index, int) or not (
                0 <= arrival_index < len(ordered_points)
            ):
                continue
            content, _ = cls._point_content_and_metadata(
                ordered_points[arrival_index]
            )
            if isinstance(content, str) and content.strip():
                texts.append(content)
        if not texts:
            text = batch.get("text", "")
            if isinstance(text, str) and text.strip():
                texts = [text]
        return texts

    def _format_known_concepts(self, concepts: List[Dict[str, Any]]) -> str:
        """Compact ``name (TYPE)`` known-concept list in importance order.

        Capped at ``concept_extraction_known_concepts_max``; returns ``(none)``
        when there is nothing to pass (empty list or a zero cap).
        """
        limit = max(0, int(self._concept_extraction_known_concepts_max))
        if limit <= 0:
            return "(none)"
        lines: List[str] = []
        for concept in concepts:
            if len(lines) >= limit:
                break
            text = str(concept.get("text") or "").strip()
            if not text:
                continue
            ctype, _ = self._resolve_concept_entity_type(concept.get("type"))
            lines.append(f"{text} ({ctype})")
        return "\n".join(lines) if lines else "(none)"

    def _merge_concepts(
        self,
        merged: List[Dict[str, Any]],
        incoming: List[Dict[str, Any]],
        *,
        batch_index: int | None = None,
    ) -> List[Dict[str, Any]]:
        """Merge batch concepts into the global list by store identity.

        Dedupe identity is ``_normalize_entity_name(text)`` (the same string
        the store hashes), not casefold alone. First appearance fixes the
        position (importance order); duplicates update in place: a specific
        whitelisted type replaces the ``CONCEPT`` fallback, the longest
        definition/description is kept, and batch provenance accumulates.
        ``_norm`` stays the casefolded text the parser emits so
        ``_store_concept_relations`` can still resolve relation endpoints.
        """
        index: Dict[str, Dict[str, Any]] = {}
        for concept in merged:
            text = str(concept.get("text") or "").strip()
            key = _normalize_entity_name(text)
            if key:
                index[key] = concept
        for concept in incoming:
            if not isinstance(concept, dict):
                continue
            text = str(concept.get("text") or "").strip()
            if not text:
                continue
            key = _normalize_entity_name(text)
            if not key:
                continue
            ctype, _ = self._resolve_concept_entity_type(concept.get("type"))
            existing = index.get(key)
            if existing is None:
                entry: Dict[str, Any] = {
                    "type": ctype,
                    "text": text,
                    "_norm": text.casefold(),
                }
                for field in ("definition", "description"):
                    value = concept.get(field)
                    if isinstance(value, str) and value.strip():
                        entry[field] = value
                if batch_index is not None:
                    entry["batch_indices"] = [batch_index]
                merged.append(entry)
                index[key] = entry
                continue
            if existing.get("type") == "CONCEPT" and ctype != "CONCEPT":
                existing["type"] = ctype
            for field in ("definition", "description"):
                value = concept.get(field)
                if not isinstance(value, str) or not value.strip():
                    continue
                current = existing.get(field)
                if not isinstance(current, str) or len(value) > len(current):
                    existing[field] = value
            if batch_index is not None:
                batches = existing.setdefault("batch_indices", [])
                if batch_index not in batches:
                    batches.append(batch_index)
        return merged

    async def _extract_concepts_in_batches(
        self,
        batches: List[Dict[str, Any]],
        ordered_points: List[Any],
        *,
        llm: Any,
        attempt: int = 1,
        source: str | None = None,
        progress_context: Dict[str, Any] | None = None,
        retain_progress: bool = False,
    ) -> Dict[str, Any]:
        """Stage 1: extract concepts per planned batch with known-concept feedback.

        Batches are processed sequentially in plan order. Each batch prompt gets
        the compact known-concept list built from the concepts merged so far
        (importance order, capped at ``concept_extraction_known_concepts_max``)
        and asks only for new concepts. Returned concepts are merged globally by
        ``_normalize_entity_name`` (store identity), preserving first-appearance
        importance order. No Neo4j write happens here: a batch failure returns
        its ``not_ready``/``error`` outcome and the caller stores once after both
        stages.

        Progress is loaded from the source progress record and saved after
        every completed batch: completed batch indices are skipped, the merged
        partial concepts are restored, and per-batch attempt/timeout state is
        persisted. ``not_ready`` saves the partial state; ``error`` clears it.
        ``done`` clears it unless ``retain_progress`` is true (the two-stage
        caller keeps it for Stage 2 resume and clears on the final outcome).
        """
        if progress_context is None:
            progress_context = await self._concept_progress_context(
                source=source or "",
                collection_name=None,
                chat_id=None,
                batches=batches,
            )
        progress = await self._load_concept_progress(progress_context)
        if progress is None:
            self._clear_concept_batch_source_state(source)
            progress = self._new_concept_progress(progress_context)
        else:
            self._restore_concept_batch_state(progress)
        merged: List[Dict[str, Any]] = [
            concept
            for concept in (progress.get("concepts") or [])
            if isinstance(concept, dict)
        ]
        completed = {
            index
            for index in (progress.get("completed_batches") or [])
            if isinstance(index, int) and not isinstance(index, bool)
        }
        total = len(batches)

        def _batch_indices() -> List[int]:
            return [
                batch.get("batch_index", position)
                if isinstance(batch.get("batch_index", position), int)
                else position
                for position, batch in enumerate(batches)
            ]

        if progress.get("stage1_done") and all(
            index in completed for index in _batch_indices()
        ):
            result = {
                "status": "done",
                "concepts": merged,
                "relations": [],
                "processed": len(merged),
            }
            if retain_progress:
                progress["concepts"] = merged
                progress["stage1_done"] = True
                self._sync_concept_batch_state(progress, source)
                await self._save_concept_progress(progress_context, progress)
            else:
                await self._clear_concept_progress(progress_context)
            return result

        split_states = progress.setdefault("split_state", {})
        if not isinstance(split_states, dict):
            split_states = {}
            progress["split_state"] = split_states

        async def save_progress() -> None:
            progress["concepts"] = merged
            self._sync_concept_batch_state(progress, source)
            await self._save_concept_progress(progress_context, progress)

        for position, batch in enumerate(batches):
            batch_index = batch.get("batch_index", position)
            if not isinstance(batch_index, int):
                batch_index = position
            if batch_index in completed:
                continue
            batch_scope = f"batch {batch_index + 1} of {total}"
            known_concepts = self._format_known_concepts(merged)
            point_texts = self._batch_point_texts(batch, ordered_points)
            if not point_texts:
                completed.add(batch_index)
                progress["completed_batches"] = sorted(completed)
                await save_progress()
                continue
            batch_key = self._concept_batch_key(source, "stage1", batch_index)
            batch_attempt = self._next_concept_batch_attempt(batch_key, attempt)
            batch_split_state = split_states.get(batch_key)
            if not isinstance(batch_split_state, dict):
                batch_split_state = {}
            batch_split_state.clear()
            batch_split_state.update(
                {
                    "stage": "stage1",
                    "index": batch_index,
                    "depth": 0,
                    "split": False,
                    "completed_children": [],
                    "last_status": None,
                }
            )
            split_states[batch_key] = batch_split_state

            async def extract_fn(
                text: str,
                *,
                llm: Any,
                attempt: int = 1,
                source: str | None = None,
                _known: str = known_concepts,
                _scope: str = batch_scope,
                _timeout_key: str = batch_key,
            ) -> Dict[str, Any]:
                return await self._llm_extract_concepts_batch(
                    text,
                    known_concepts=_known,
                    batch_scope=_scope,
                    llm=llm,
                    attempt=attempt,
                    source=source,
                    timeout_key=_timeout_key,
                )

            outcome = await self._run_extraction_batch_with_split(
                point_texts,
                llm=llm,
                attempt=batch_attempt,
                source=source,
                extract_fn=extract_fn,
                split_state=batch_split_state,
                on_split_progress=save_progress,
            )
            if outcome.get("status") == "done":
                self._merge_concepts(
                    merged, outcome.get("concepts", []), batch_index=batch_index
                )
                completed.add(batch_index)
                progress["completed_batches"] = sorted(completed)
                self._clear_concept_batch_state(batch_key)
                split_states.pop(batch_key, None)
                await save_progress()
                continue
            progress["concepts"] = merged
            if outcome.get("status") == "error":
                await self._clear_concept_progress(progress_context)
                self._clear_concept_batch_source_state(source)
            else:
                self._sync_concept_batch_state(progress, source)
                await self._save_concept_progress(progress_context, progress)
            return outcome
        progress["concepts"] = merged
        progress["stage1_done"] = True
        self._sync_concept_batch_state(progress, source)
        if retain_progress:
            await self._save_concept_progress(progress_context, progress)
        else:
            await self._clear_concept_progress(progress_context)
        return {
            "status": "done",
            "concepts": merged,
            "relations": [],
            "processed": len(merged),
        }

    def _plan_relation_groups(
        self,
        concepts: List[Dict[str, Any]],
        *,
        source: str | None = None,
    ) -> Dict[str, Any]:
        """Plan deterministic sliding relation-extraction groups over global concepts.

        ``concepts`` are the global deduplicated concepts in importance order
        (Stage 1 output). Groups are sliding windows of
        ``concept_relation_group_concepts`` with
        ``concept_relation_group_overlap`` (step = group size - overlap), so
        every concept is covered when the required groups fit within
        ``concept_relation_max_calls``. A trailing group that would be fully
        contained in the previous one is not emitted.

        When the required groups exceed ``concept_relation_max_calls``, only the
        first (top-importance) groups are selected, a warning reports the
        selected/total group counts and the number of uncovered concepts, and
        the returned metadata records the truncation. The planner is pure and
        deterministic: the same concepts and settings always produce the same
        groups.
        """
        group_size = max(1, int(self._concept_relation_group_concepts))
        overlap = max(0, int(self._concept_relation_group_overlap))
        step = max(1, group_size - overlap)
        max_calls = max(1, int(self._concept_relation_max_calls))
        total_concepts = len(concepts)

        groups: List[Dict[str, Any]] = []
        start = 0
        while start < total_concepts:
            end = min(start + group_size, total_concepts)
            groups.append(
                {
                    "group_index": len(groups),
                    "start_index": start,
                    "end_index": end,
                    "concepts": concepts[start:end],
                }
            )
            if end >= total_concepts:
                break
            start += step

        total_groups = len(groups)
        selected = groups[:max_calls]
        truncated = total_groups > max_calls
        covered_indices: set[int] = set()
        for group in selected:
            covered_indices.update(range(group["start_index"], group["end_index"]))
        uncovered = total_concepts - len(covered_indices)
        if truncated:
            log.warning(
                f"[GraphRAG] Relation group plan for '{source or 'unknown'}' "
                f"truncated: {len(selected)}/{total_groups} group(s) selected, "
                f"{uncovered} concept(s) uncovered "
                f"(max_calls={max_calls}, group_concepts={group_size}, "
                f"overlap={overlap})"
            )
        return {
            "groups": selected,
            "total_groups": total_groups,
            "selected_groups": len(selected),
            "uncovered_concepts": uncovered,
            "truncated": truncated,
            "total_concepts": total_concepts,
            "group_concepts": group_size,
            "overlap": overlap,
            "max_calls": max_calls,
        }

    def _format_group_concepts(self, concepts: List[Dict[str, Any]]) -> str:
        """Compact ``name (TYPE)`` group-concept list in importance order.

        Every concept in the group is rendered (the group size is already
        bounded by ``concept_relation_group_concepts``); returns ``(none)``
        when the group has no usable concept text.
        """
        lines: List[str] = []
        for concept in concepts:
            text = str(concept.get("text") or "").strip()
            if not text:
                continue
            ctype, _ = self._resolve_concept_entity_type(concept.get("type"))
            lines.append(f"{text} ({ctype})")
        return "\n".join(lines) if lines else "(none)"

    def _select_relation_text_snippets(
        self,
        batches: List[Dict[str, Any]],
        group_concepts: List[Dict[str, Any]],
    ) -> List[str]:
        """Select bounded, relevant batch text snippets for one relation group.

        Batches whose text mentions any group concept (case-insensitive, also
        matching the normalized concept name without a leading article) come
        first in batch order; the remaining batches fill in batch order. The
        selected snippets are capped so their joined length (``"\\n\\n"``
        separators included) never exceeds ``concept_relation_text_chars``; a
        snippet that crosses the cap is truncated to the remaining budget and
        selection stops. The returned list is suitable for
        ``_run_extraction_batch_with_split`` (which joins it with ``"\\n\\n"``
        and can split it on provider length limits).
        """
        cap = max(0, int(self._concept_relation_text_chars))
        if cap <= 0:
            return []
        needles: List[str] = []
        for concept in group_concepts:
            text = str(concept.get("text") or "").strip()
            if not text:
                continue
            for needle in (text.casefold(), _normalize_entity_name(text)):
                if needle and needle not in needles:
                    needles.append(needle)
        relevant: List[str] = []
        other: List[str] = []
        for batch in batches:
            text = batch.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            lowered = text.casefold()
            if any(needle in lowered for needle in needles):
                relevant.append(text)
            else:
                other.append(text)
        selected: List[str] = []
        used = 0
        for snippet in relevant + other:
            if used >= cap:
                break
            separator = 2 if selected else 0
            remaining = cap - used - separator
            if remaining <= 0:
                break
            if len(snippet) <= remaining:
                selected.append(snippet)
                used += separator + len(snippet)
            else:
                piece = snippet[:remaining]
                if piece.strip():
                    selected.append(piece)
                    used += separator + len(piece)
                break
        return selected

    def _merge_relations(
        self,
        merged: List[Dict[str, Any]],
        incoming: List[Dict[str, Any]],
        concepts: List[Dict[str, Any]],
        *,
        source: str | None = None,
    ) -> int:
        """Merge relations into ``merged``, resolving endpoints to global concepts.

        Endpoints are normalized with ``_normalize_entity_name`` (the store's
        identity normalization) and mapped to the canonical global concept text
        and type. A relation whose origin or destination does not resolve to a
        global concept is dropped and counted (never stored with the store's
        fallback ``CONCEPT`` node). Relations are deduplicated by normalized
        ``(origin, destination, type)`` preserving first/importance order; the
        first occurrence wins. ``_norm_origin``/``_norm_destination`` are set to
        the canonical concept text casefolded so ``_store_concept_relations``
        resolves the endpoint types from the concept index.

        Returns the number of relations dropped because of an unknown endpoint.
        """
        concept_index: Dict[str, Dict[str, Any]] = {}
        for concept in concepts:
            if not isinstance(concept, dict):
                continue
            text = str(concept.get("text") or "").strip()
            key = _normalize_entity_name(text)
            if key and key not in concept_index:
                concept_index[key] = concept

        seen: set[Tuple[str, str, str]] = set()
        for relation in merged:
            if not isinstance(relation, dict):
                continue
            origin_key = _normalize_entity_name(
                str(relation.get("origin") or "")
            )
            destination_key = _normalize_entity_name(
                str(relation.get("destination") or "")
            )
            relation_type = str(relation.get("type") or "").strip().upper()
            if origin_key and destination_key and relation_type:
                seen.add((origin_key, destination_key, relation_type))

        dropped = 0
        for relation in incoming:
            if not isinstance(relation, dict):
                dropped += 1
                continue
            origin = str(relation.get("origin") or "").strip()
            destination = str(relation.get("destination") or "").strip()
            relation_type = str(relation.get("type") or "").strip().upper()
            if not origin or not destination or not relation_type:
                dropped += 1
                continue
            origin_concept = concept_index.get(_normalize_entity_name(origin))
            destination_concept = concept_index.get(
                _normalize_entity_name(destination)
            )
            if origin_concept is None or destination_concept is None:
                dropped += 1
                continue
            origin_text = str(origin_concept.get("text") or "").strip()
            destination_text = str(destination_concept.get("text") or "").strip()
            if not origin_text or not destination_text:
                dropped += 1
                continue
            dedupe_key = (
                _normalize_entity_name(origin_text),
                _normalize_entity_name(destination_text),
                relation_type,
            )
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            merged.append(
                {
                    "type": relation_type,
                    "origin": origin_text,
                    "destination": destination_text,
                    "text": str(relation.get("text") or "").strip(),
                    "_norm_origin": origin_text.casefold(),
                    "_norm_destination": destination_text.casefold(),
                }
            )
        if dropped:
            log.warning(
                f"[GraphRAG] Dropped {dropped} relation(s) with unknown "
                f"endpoints for '{source or 'unknown'}'"
            )
        return dropped

    async def _extract_relations_in_groups(
        self,
        concepts: List[Dict[str, Any]],
        batches: List[Dict[str, Any]],
        *,
        llm: Any,
        attempt: int = 1,
        source: str | None = None,
        progress_context: Dict[str, Any] | None = None,
        retain_progress: bool = False,
    ) -> Dict[str, Any]:
        """Stage 2: extract relations over sliding groups of all global concepts.

        Groups are planned deterministically over the global deduplicated
        concepts in importance order (``_plan_relation_groups``) and processed
        sequentially. Each group gets its canonical concept list and bounded
        relevant batch text snippets (``_select_relation_text_snippets``) and
        reuses ``_run_extraction_batch_with_split`` with a relations-only
        ``extract_fn`` so provider length limits split recursively. Relations
        from all groups are merged/deduplicated against the global concepts
        (``_merge_relations``), dropping unknown endpoints before the caller's
        single store. A group failure propagates its ``not_ready``/``error``
        outcome unchanged and nothing is stored here.

        Progress is loaded from the source progress record and saved after
        every completed group: completed group indices are skipped and the
        merged partial relations are restored. ``not_ready`` saves the partial
        state (with per-group attempt/timeout state); ``error`` clears it.
        ``done`` clears it unless ``retain_progress`` is true (the two-stage
        caller clears on the final outcome).
        """
        plan = self._plan_relation_groups(concepts, source=source)
        groups = plan["groups"]
        if not groups:
            if progress_context is None:
                progress_context = await self._concept_progress_context(
                    source=source or "",
                    collection_name=None,
                    chat_id=None,
                    batches=batches,
                )
            await self._clear_concept_progress(progress_context)
            return {
                "status": "done",
                "concepts": [],
                "relations": [],
                "processed": 0,
                "dropped_unknown_endpoints": 0,
            }
        if progress_context is None:
            progress_context = await self._concept_progress_context(
                source=source or "",
                collection_name=None,
                chat_id=None,
                batches=batches,
            )
        progress_context["group_count"] = len(groups)
        group_plan_hash = self._concept_relation_group_plan_hash(groups)
        progress = await self._load_concept_progress(progress_context)
        if progress is None:
            self._clear_concept_batch_source_state(source)
            progress = self._new_concept_progress(progress_context)
        else:
            existing_group_hash = progress.get("group_plan_hash")
            if existing_group_hash not in (None, group_plan_hash):
                log.warning(
                    f"[GraphRAG] Ignoring stale relation-group progress for "
                    f"'{source or 'unknown'}' (group plan mismatch)"
                )
                await self._clear_concept_progress(progress_context)
                self._clear_concept_batch_source_state(source)
                progress = self._new_concept_progress(progress_context)
            else:
                self._restore_concept_batch_state(progress)
        progress["group_plan_hash"] = group_plan_hash
        merged: List[Dict[str, Any]] = [
            relation
            for relation in (progress.get("relations") or [])
            if isinstance(relation, dict)
        ]
        try:
            dropped_total = int(progress.get("dropped_unknown_endpoints") or 0)
        except (TypeError, ValueError):
            dropped_total = 0
        completed = {
            index
            for index in (progress.get("completed_groups") or [])
            if isinstance(index, int) and not isinstance(index, bool)
        }
        total_groups = plan["total_groups"]
        if progress.get("stage2_done") and all(
            group.get("group_index") in completed for group in groups
        ):
            result = {
                "status": "done",
                "concepts": [],
                "relations": merged,
                "processed": len(merged),
                "dropped_unknown_endpoints": dropped_total,
            }
            if retain_progress:
                progress["relations"] = merged
                progress["stage2_done"] = True
                self._sync_concept_batch_state(progress, source)
                await self._save_concept_progress(progress_context, progress)
            else:
                await self._clear_concept_progress(progress_context)
            return result
        split_states = progress.setdefault("split_state", {})
        if not isinstance(split_states, dict):
            split_states = {}
            progress["split_state"] = split_states

        async def save_progress() -> None:
            progress["relations"] = merged
            progress["dropped_unknown_endpoints"] = dropped_total
            self._sync_concept_batch_state(progress, source)
            await self._save_concept_progress(progress_context, progress)

        for group in groups:
            group_index = group["group_index"]
            if group_index in completed:
                continue
            group_concepts = group["concepts"]
            group_scope = f"group {group_index + 1} of {total_groups}"
            group_text = self._format_group_concepts(group_concepts)
            snippets = self._select_relation_text_snippets(
                batches, group_concepts
            )
            if not snippets:
                completed.add(group_index)
                progress["completed_groups"] = sorted(completed)
                await save_progress()
                continue
            group_key = self._concept_batch_key(source, "stage2", group_index)
            batch_attempt = self._next_concept_batch_attempt(group_key, attempt)
            group_split_state = split_states.get(group_key)
            if not isinstance(group_split_state, dict):
                group_split_state = {}
            group_split_state.clear()
            group_split_state.update(
                {
                    "stage": "stage2",
                    "index": group_index,
                    "depth": 0,
                    "split": False,
                    "completed_children": [],
                    "last_status": None,
                }
            )
            split_states[group_key] = group_split_state

            async def extract_fn(
                text: str,
                *,
                llm: Any,
                attempt: int = 1,
                source: str | None = None,
                _group_text: str = group_text,
                _group_scope: str = group_scope,
                _timeout_key: str = group_key,
            ) -> Dict[str, Any]:
                return await self._llm_extract_relations_group(
                    text,
                    group_concepts=_group_text,
                    group_scope=_group_scope,
                    llm=llm,
                    attempt=attempt,
                    source=source,
                    timeout_key=_timeout_key,
                )

            outcome = await self._run_extraction_batch_with_split(
                snippets,
                llm=llm,
                attempt=batch_attempt,
                source=source,
                extract_fn=extract_fn,
                split_state=group_split_state,
                on_split_progress=save_progress,
            )
            if outcome.get("status") == "done":
                dropped_total += self._merge_relations(
                    merged, outcome.get("relations", []), concepts, source=source
                )
                completed.add(group_index)
                progress["completed_groups"] = sorted(completed)
                self._clear_concept_batch_state(group_key)
                split_states.pop(group_key, None)
                await save_progress()
                continue
            progress["relations"] = merged
            progress["dropped_unknown_endpoints"] = dropped_total
            if outcome.get("status") == "error":
                await self._clear_concept_progress(progress_context)
                self._clear_concept_batch_source_state(source)
            else:
                self._sync_concept_batch_state(progress, source)
                await self._save_concept_progress(progress_context, progress)
            return outcome
        progress["relations"] = merged
        progress["dropped_unknown_endpoints"] = dropped_total
        progress["stage2_done"] = True
        self._sync_concept_batch_state(progress, source)
        if retain_progress:
            await self._save_concept_progress(progress_context, progress)
        else:
            await self._clear_concept_progress(progress_context)
        return {
            "status": "done",
            "concepts": [],
            "relations": merged,
            "processed": len(merged),
            "dropped_unknown_endpoints": dropped_total,
        }

    def _handle_extraction_failure(
        self,
        outcome: Dict[str, Any],
        source: str,
        provenance: str,
    ) -> Dict[str, Any]:
        """Log a non-done extraction outcome and clear terminal state.

        ``not_ready`` keeps the per-source attempt counter and timeout
        multiplier (the timeout escalation already happened in the LLM helper);
        ``error`` clears both so a later retry starts fresh.
        """
        status = outcome.get("status")
        log.warning(
            f"[GraphRAG] Concept relation extraction for '{source}' did not "
            f"complete: status={status} reason={outcome.get('reason')}"
        )
        if status == "error":
            self._clear_concept_attempt(provenance)
            self._clear_concept_timeout(provenance)
        return outcome

    @staticmethod
    def _is_usable_llm(llm: Any) -> bool:
        """A configured LLM that can actually extract (never the dumb default)."""
        return llm is not None and type(llm).__name__ != "LLMDefault"

    def _next_concept_attempt(self, source: str) -> int:
        """Increment and return the per-source LLM-extraction attempt count."""
        attempt = self._concept_attempts.get(source, 0) + 1
        self._concept_attempts[source] = attempt
        return attempt

    def _clear_concept_attempt(self, source: str) -> None:
        """Forget the per-source attempt counter after a terminal outcome."""
        self._concept_attempts.pop(source, None)

    @staticmethod
    def _concept_timeout_key(source: str | None) -> str:
        return source if source is not None else ""

    def _concept_timeout_seconds(self, source: str | None) -> float:
        """The current call deadline for ``source``: base * its multiplier."""
        factor = self._concept_timeout_factors.get(
            self._concept_timeout_key(source), 1
        )
        return llm_call_timeout_seconds() * factor

    def _escalate_concept_timeout(self, source: str | None) -> bool:
        """Double the source's next-call timeout up to 4x.

        Returns ``False`` when the source is already at the 4x cap (so the
        timeout that just happened is terminal), ``True`` when the multiplier
        was raised for the next retry.
        """
        key = self._concept_timeout_key(source)
        factor = self._concept_timeout_factors.get(key, 1)
        if factor >= LLM_CALL_TIMEOUT_MAX_MULTIPLIER:
            return False
        self._concept_timeout_factors[key] = min(
            factor * 2, LLM_CALL_TIMEOUT_MAX_MULTIPLIER
        )
        return True

    def _next_concept_batch_attempt(
        self, timeout_key: str, attempt: int
    ) -> int:
        """Increment and return the per-batch/group attempt count.

        The persisted per-batch count survives a restart/resume; the caller's
        source-level attempt is used as a floor so direct stage callers/tests
        passing an explicit ``attempt`` keep their existing semantics.
        """
        stored = self._concept_batch_attempts.get(timeout_key, 0)
        floor = attempt if isinstance(attempt, int) and attempt > 0 else 1
        batch_attempt = max(floor, stored + 1)
        self._concept_batch_attempts[timeout_key] = batch_attempt
        return batch_attempt

    def _clear_concept_batch_state(self, timeout_key: str) -> None:
        """Forget one batch/group attempt and timeout state (batch terminal)."""
        self._concept_batch_timeout_factors.pop(timeout_key, None)
        self._concept_batch_attempts.pop(timeout_key, None)

    def _clear_concept_batch_source_state(self, source: str | None) -> None:
        """Forget every batch/group attempt and timeout state of a source."""
        prefix = f"{source if source is not None else ''}|"
        for key in [
            key
            for key in self._concept_batch_timeout_factors
            if key.startswith(prefix)
        ]:
            self._concept_batch_timeout_factors.pop(key, None)
        for key in [
            key
            for key in self._concept_batch_attempts
            if key.startswith(prefix)
        ]:
            self._concept_batch_attempts.pop(key, None)

    def _restore_concept_batch_state(
        self, progress: Dict[str, Any]
    ) -> None:
        """Restore persisted per-batch/group timeout/attempt maps."""
        timeout_factors = progress.get("timeout_factors")
        if isinstance(timeout_factors, dict):
            for key, value in timeout_factors.items():
                if (
                    isinstance(key, str)
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                ):
                    self._concept_batch_timeout_factors[key] = int(value)
        attempts = progress.get("attempts")
        if isinstance(attempts, dict):
            for key, value in attempts.items():
                if (
                    isinstance(key, str)
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                ):
                    self._concept_batch_attempts[key] = int(value)

    def _sync_concept_batch_state(
        self, progress: Dict[str, Any], source: str | None
    ) -> None:
        """Copy the source's in-memory batch maps into the progress payload."""
        prefix = f"{source if source is not None else ''}|"
        progress["timeout_factors"] = {
            key: int(value)
            for key, value in self._concept_batch_timeout_factors.items()
            if key.startswith(prefix)
        }
        progress["attempts"] = {
            key: int(value)
            for key, value in self._concept_batch_attempts.items()
            if key.startswith(prefix)
        }

    def _concept_batch_call_timeout_seconds(self, timeout_key: str) -> float:
        """The current call deadline for one batch/group: base * its multiplier."""
        factor = self._concept_batch_timeout_factors.get(timeout_key, 1)
        return llm_call_timeout_seconds() * factor

    def _escalate_concept_batch_timeout(self, timeout_key: str) -> bool:
        """Double one batch/group's next-call timeout up to 4x.

        Returns ``False`` when that batch/group is already at the 4x cap.
        """
        factor = self._concept_batch_timeout_factors.get(timeout_key, 1)
        if factor >= LLM_CALL_TIMEOUT_MAX_MULTIPLIER:
            return False
        self._concept_batch_timeout_factors[timeout_key] = min(
            factor * 2, LLM_CALL_TIMEOUT_MAX_MULTIPLIER
        )
        return True

    def _concept_call_timeout_seconds(
        self, source: str | None, timeout_key: str | None = None
    ) -> float:
        """Call deadline for a batched helper, or the source-level combined path."""
        if timeout_key is not None:
            return self._concept_batch_call_timeout_seconds(timeout_key)
        factor = self._concept_timeout_factors.get(
            self._concept_timeout_key(source), 1
        )
        return llm_call_timeout_seconds() * factor

    def _escalate_concept_call_timeout(
        self, source: str | None, timeout_key: str | None = None
    ) -> bool:
        """Escalate the batch/group timeout when keyed, else the source timeout."""
        if timeout_key is not None:
            return self._escalate_concept_batch_timeout(timeout_key)
        return self._escalate_concept_timeout(source)

    def _clear_concept_timeout(self, source: str | None) -> None:
        """Forget the per-source timeout multiplier after a terminal outcome.

        Also clears the source's per-batch/group timeout/attempt maps: the
        source outcome is terminal for every batch/group of that source.
        """
        self._concept_timeout_factors.pop(self._concept_timeout_key(source), None)
        self._clear_concept_batch_source_state(source)

    async def _llm_extract_relations(
        self,
        text: str,
        stray_cat=None,
        llm=None,
        attempt: int = 1,
        source: str | None = None,
        timeout_key: str | None = None,
    ) -> Dict[str, Any]:
        """Extract concepts/relations and clear timeout state on terminal outcomes.

        ``source`` keys the per-source timeout escalation; ``timeout_key``
        selects the per-batch/group timeout/attempt state instead (the custom
        one-stage per-batch path). A ``not_ready`` (timeout or transient) keeps
        the multiplier, ``length_limit`` keeps it too (the batch runner splits
        without touching timeout state), while ``done`` or ``error`` clears the
        keyed state (or the source-level state when ``timeout_key`` is None).
        """
        outcome = await self._llm_extract_relations_impl(
            text,
            stray_cat=stray_cat,
            llm=llm,
            attempt=attempt,
            source=source,
            timeout_key=timeout_key,
        )
        if outcome.get("status") in ("done", "error"):
            if timeout_key is not None:
                self._clear_concept_batch_state(timeout_key)
            else:
                self._clear_concept_timeout(source)
        return outcome

    async def _llm_extract_concepts_batch(
        self,
        text: str,
        *,
        known_concepts: str = "(none)",
        batch_scope: str = "batch 1 of 1",
        llm: Any = None,
        attempt: int = 1,
        source: str | None = None,
        timeout_key: str | None = None,
    ) -> Dict[str, Any]:
        """Extract concepts for one batch with the concepts-only prompt/model.

        Renders ``CONCEPT_BATCH_EXTRACTION_TEMPLATE`` with the raw concept
        definitions, importance guidance, per-batch cap, compact known-concept
        list, batch scope and batch text (``.replace`` because the template
        contains JSON braces). Uses the capped ``ConceptBatchOutput`` model and
        the shared structured-call fallbacks (reasoning/max_tokens), then
        applies the same native/lenient parsing, dropped-item gate and
        importance-order cap enforcement as the combined path. Returns
        ``length_limit`` for provider length limits so the batch runner can
        split; ``not_ready``/``error`` are truthful and never a silent ``done``.
        ``timeout_key`` selects the per-batch timeout multiplier (``None``
        keeps the source-level combined/custom-prompt behavior).
        """
        if not self._is_usable_llm(llm):
            log.error("[GraphRAG] No usable LLM configured for graph concept extraction")
            return {
                "status": "error",
                "reason": "no LLM configured for graph concept extraction",
            }
        max_concepts = self._concept_extraction_max_concepts_per_batch
        prompt = (
            CONCEPT_BATCH_EXTRACTION_TEMPLATE
            .replace("{concept_definitions}", self._raw_concept_definitions)
            .replace("{importance_guidance}", self._concept_importance_guidance or "")
            .replace("{max_concepts}", str(max_concepts))
            .replace("{known_concepts}", known_concepts or "(none)")
            .replace("{batch_scope}", batch_scope or "batch 1 of 1")
            .replace("{text}", text)
        )
        output_model = self._build_llm_output_model("concepts")
        call_timeout = self._concept_call_timeout_seconds(source, timeout_key)
        try:
            result = await self._run_structured_extraction_with_fallbacks(
                prompt, llm, output_model, call_timeout
            )
            model = result.model
            if hasattr(model, "model_dump"):
                data = model.model_dump()
            else:
                data = model or {}
            concepts = data.get("concepts") or []
            raw = getattr(result, "text", "") or ""
            concepts, _ = self._drop_unstorable_items(concepts, [])
            if not concepts:
                log.warning(
                    f"[GraphRAG] LLM concept extraction produced empty concepts "
                    f"(valid empty result); raw={raw[:300]!r}"
                )
                return {
                    "status": "done",
                    "concepts": [],
                    "relations": [],
                    "processed": 0,
                }
            raw_concepts, _ = self._raw_item_counts(raw)
            dropped = max(0, raw_concepts - len(concepts))
            if dropped > 0:
                return {
                    "status": "error",
                    "reason": (
                        f"partial LLM extraction: dropped={dropped} item(s); "
                        f"raw={raw[:300]!r}"
                    ),
                }
            concepts, _ = self._enforce_extraction_caps(
                concepts, [], prompt_mode="default", source=source
            )
            return {"status": "done", "concepts": concepts, "relations": []}
        except StructuredLLMError as e:
            if _is_reasoning_mandatory_error(e):
                log.error(
                    "[GraphRAG] Reasoning cannot be disabled for this model "
                    f"and the effort=low fallback also failed: {e}"
                )
                return {
                    "status": "error",
                    "reason": f"reasoning cannot be disabled for this model: {e}",
                }
            if _is_length_limit_error(e):
                log.warning(
                    f"[GraphRAG] LLM concept extraction hit a provider length "
                    f"limit (attempt {attempt}): {e}"
                )
                return {
                    "status": "length_limit",
                    "reason": f"provider length limit: {e}",
                }
            raw = e.raw_text or ""
            if not raw.strip():
                log.warning(
                    f"[GraphRAG] Transient structured LLM failure (attempt "
                    f"{attempt}): {e}"
                )
                return {
                    "status": "not_ready",
                    "reason": f"transient structured LLM failure: {e}",
                    "retry_after": 5,
                }
            log.warning(
                f"[GraphRAG] Structured LLM concept extraction failed (attempt "
                f"{attempt}), falling back to lenient parsing: {e}"
            )
            data = self._parse_concept_relations(raw)
            concepts = data.get("concepts", [])
            relations = data.get("relations", [])
            dropped = self._count_dropped_items(raw, concepts, relations)
            if dropped > 0:
                return {
                    "status": "error",
                    "reason": (
                        f"partial LLM extraction: dropped={dropped} item(s); "
                        f"raw={raw[:300]!r}"
                    ),
                }
            if not concepts:
                log.warning(
                    f"[GraphRAG] LLM concept extraction produced empty concepts "
                    f"(attempt {attempt}); raw={raw[:300]!r}"
                )
                if attempt <= 1:
                    return {
                        "status": "not_ready",
                        "reason": (
                            "unparsable LLM extraction "
                            f"(attempt {attempt}); raw={raw[:300]!r}"
                        ),
                        "retry_after": 5,
                    }
                return {
                    "status": "error",
                    "reason": (
                        "unparsable LLM extraction "
                        f"after {attempt} attempt(s); raw={raw[:300]!r}"
                    ),
                }
            concepts, _ = self._enforce_extraction_caps(
                concepts, [], prompt_mode="default", source=source
            )
            return {"status": "done", "concepts": concepts, "relations": []}
        except Exception as e:  # noqa: BLE001 - client failure or timeout
            if _is_length_limit_error(e):
                log.warning(
                    f"[GraphRAG] LLM concept extraction hit a provider length "
                    f"limit (attempt {attempt}): {type(e).__name__}: {e}"
                )
                return {
                    "status": "length_limit",
                    "reason": (
                        f"provider length limit: {type(e).__name__}: {e}"
                    ),
                }
            if _is_timeout_error(e):
                log.warning(
                    f"[GraphRAG] LLM concept extraction timed out after "
                    f"{call_timeout:g}s (attempt {attempt}): "
                    f"{type(e).__name__}: {e}"
                )
                if self._escalate_concept_call_timeout(source, timeout_key):
                    next_timeout = self._concept_call_timeout_seconds(
                        source, timeout_key
                    )
                    return {
                        "status": "not_ready",
                        "reason": (
                            f"LLM extraction timed out after {call_timeout:g}s "
                            f"(attempt {attempt}); retrying with "
                            f"{next_timeout:g}s"
                        ),
                        "retry_after": 5,
                    }
                return {
                    "status": "error",
                    "reason": (
                        f"LLM extraction timed out after {call_timeout:g}s "
                        f"after {attempt} attempt(s)"
                    ),
                }
            log.warning(
                f"[GraphRAG] Transient LLM concept extraction failure (attempt "
                f"{attempt}): {type(e).__name__}: {e}"
            )
            return {
                "status": "not_ready",
                "reason": (
                    "transient LLM extraction failure: "
                    f"{type(e).__name__}: {e}"
                ),
                "retry_after": 5,
            }

    async def _llm_extract_relations_group(
        self,
        text: str,
        *,
        group_concepts: str = "(none)",
        group_scope: str = "group 1 of 1",
        llm: Any = None,
        attempt: int = 1,
        source: str | None = None,
        timeout_key: str | None = None,
    ) -> Dict[str, Any]:
        """Extract relations for one concept group with the relations-only prompt/model.

        Renders ``RELATION_GROUP_EXTRACTION_TEMPLATE`` with the raw concept and
        relation definitions, the relation importance guidance, the per-call
        relation cap, the group's canonical concepts, the bounded text snippets
        and the group scope (``.replace`` because the template contains JSON
        braces). Uses the capped ``RelationGroupOutput`` model and the shared
        structured-call fallbacks (reasoning/max_tokens), then applies the same
        native/lenient parsing, dropped-item gate and importance-order cap
        enforcement as the combined path. Returns ``length_limit`` for provider
        length limits so the batch runner can split; ``not_ready``/``error``
        are truthful and never a silent ``done``. ``timeout_key`` selects the
        per-group timeout multiplier (``None`` keeps the source-level behavior).
        """
        if not self._is_usable_llm(llm):
            log.error("[GraphRAG] No usable LLM configured for graph relation extraction")
            return {
                "status": "error",
                "reason": "no LLM configured for graph relation extraction",
            }
        max_relations = self._concept_relation_max_per_call
        prompt = (
            RELATION_GROUP_EXTRACTION_TEMPLATE
            .replace("{concept_definitions}", self._raw_concept_definitions)
            .replace("{relation_definitions}", self._raw_relation_definitions)
            .replace(
                "{importance_guidance}",
                self._relation_importance_guidance or "",
            )
            .replace("{max_relations}", str(max_relations))
            .replace("{group_concepts}", group_concepts or "(none)")
            .replace("{text_snippets}", text)
            .replace("{group_scope}", group_scope or "group 1 of 1")
        )
        output_model = self._build_llm_output_model("relations")
        call_timeout = self._concept_call_timeout_seconds(source, timeout_key)
        try:
            result = await self._run_structured_extraction_with_fallbacks(
                prompt, llm, output_model, call_timeout
            )
            model = result.model
            if hasattr(model, "model_dump"):
                data = model.model_dump()
            else:
                data = model or {}
            relations = data.get("relations") or []
            raw = getattr(result, "text", "") or ""
            _, relations = self._drop_unstorable_items([], relations)
            if not relations:
                log.warning(
                    f"[GraphRAG] LLM relation extraction produced empty relations "
                    f"(valid empty result); raw={raw[:300]!r}"
                )
                return {
                    "status": "done",
                    "concepts": [],
                    "relations": [],
                    "processed": 0,
                }
            _, raw_relations = self._raw_item_counts(raw)
            dropped = max(0, raw_relations - len(relations))
            if dropped > 0:
                return {
                    "status": "error",
                    "reason": (
                        f"partial LLM extraction: dropped={dropped} item(s); "
                        f"raw={raw[:300]!r}"
                    ),
                }
            _, relations = self._enforce_extraction_caps(
                [], relations, prompt_mode="default", source=source
            )
            return {"status": "done", "concepts": [], "relations": relations}
        except StructuredLLMError as e:
            if _is_reasoning_mandatory_error(e):
                log.error(
                    "[GraphRAG] Reasoning cannot be disabled for this model "
                    f"and the effort=low fallback also failed: {e}"
                )
                return {
                    "status": "error",
                    "reason": f"reasoning cannot be disabled for this model: {e}",
                }
            if _is_length_limit_error(e):
                log.warning(
                    f"[GraphRAG] LLM relation extraction hit a provider length "
                    f"limit (attempt {attempt}): {e}"
                )
                return {
                    "status": "length_limit",
                    "reason": f"provider length limit: {e}",
                }
            raw = e.raw_text or ""
            if not raw.strip():
                log.warning(
                    f"[GraphRAG] Transient structured LLM failure (attempt "
                    f"{attempt}): {e}"
                )
                return {
                    "status": "not_ready",
                    "reason": f"transient structured LLM failure: {e}",
                    "retry_after": 5,
                }
            log.warning(
                f"[GraphRAG] Structured LLM relation extraction failed (attempt "
                f"{attempt}), falling back to lenient parsing: {e}"
            )
            data = self._parse_concept_relations(raw)
            concepts = data.get("concepts", [])
            relations = data.get("relations", [])
            dropped = self._count_dropped_items(raw, concepts, relations)
            if dropped > 0:
                return {
                    "status": "error",
                    "reason": (
                        f"partial LLM extraction: dropped={dropped} item(s); "
                        f"raw={raw[:300]!r}"
                    ),
                }
            if not relations:
                log.warning(
                    f"[GraphRAG] LLM relation extraction produced empty relations "
                    f"(attempt {attempt}); raw={raw[:300]!r}"
                )
                if attempt <= 1:
                    return {
                        "status": "not_ready",
                        "reason": (
                            "unparsable LLM extraction "
                            f"(attempt {attempt}); raw={raw[:300]!r}"
                        ),
                        "retry_after": 5,
                    }
                return {
                    "status": "error",
                    "reason": (
                        "unparsable LLM extraction "
                        f"after {attempt} attempt(s); raw={raw[:300]!r}"
                    ),
                }
            _, relations = self._enforce_extraction_caps(
                [], relations, prompt_mode="default", source=source
            )
            return {"status": "done", "concepts": [], "relations": relations}
        except Exception as e:  # noqa: BLE001 - client failure or timeout
            if _is_length_limit_error(e):
                log.warning(
                    f"[GraphRAG] LLM relation extraction hit a provider length "
                    f"limit (attempt {attempt}): {type(e).__name__}: {e}"
                )
                return {
                    "status": "length_limit",
                    "reason": (
                        f"provider length limit: {type(e).__name__}: {e}"
                    ),
                }
            if _is_timeout_error(e):
                log.warning(
                    f"[GraphRAG] LLM relation extraction timed out after "
                    f"{call_timeout:g}s (attempt {attempt}): "
                    f"{type(e).__name__}: {e}"
                )
                if self._escalate_concept_call_timeout(source, timeout_key):
                    next_timeout = self._concept_call_timeout_seconds(
                        source, timeout_key
                    )
                    return {
                        "status": "not_ready",
                        "reason": (
                            f"LLM extraction timed out after {call_timeout:g}s "
                            f"(attempt {attempt}); retrying with "
                            f"{next_timeout:g}s"
                        ),
                        "retry_after": 5,
                    }
                return {
                    "status": "error",
                    "reason": (
                        f"LLM extraction timed out after {call_timeout:g}s "
                        f"after {attempt} attempt(s)"
                    ),
                }
            log.warning(
                f"[GraphRAG] Transient LLM relation extraction failure (attempt "
                f"{attempt}): {type(e).__name__}: {e}"
            )
            return {
                "status": "not_ready",
                "reason": (
                    "transient LLM extraction failure: "
                    f"{type(e).__name__}: {e}"
                ),
                "retry_after": 5,
            }

    async def _run_structured_extraction_with_fallbacks(
        self,
        full_prompt: str,
        llm: Any,
        output_model: Any,
        call_timeout: float,
    ) -> Any:
        """Run one structured extraction call with provider-compatible fallbacks.

        The per-call ``max_tokens`` guard comes from
        ``concept_extraction_max_output_tokens``. Two provider rejections are
        handled once each, without mutating the agent's global LLM:

        - an endpoint that mandates reasoning rejects the disabled-reasoning
          override -> retry with effort ``low``;
        - a provider that rejects the ``max_tokens`` guard (``TypeError`` /
          ``ValueError`` or a ``StructuredLLMError`` clearly indicating
          unsupported ``max_tokens``) -> retry once without the guard.

        Any other failure, or a failure after the fallback was already used,
        propagates to the caller's existing error mapping.
        """
        max_tokens: int | None = self._concept_extraction_max_output_tokens
        reasoning: Dict[str, Any] | None = None
        reasoning_fallback_used = False
        max_tokens_fallback_used = False
        while True:
            try:
                return await asyncio.wait_for(
                    StructuredLLM().run(
                        full_prompt,
                        _without_streaming(llm, reasoning, max_tokens=max_tokens),
                        output_model,
                    ),
                    timeout=call_timeout,
                )
            except StructuredLLMError as error:
                if (
                    _is_reasoning_mandatory_error(error)
                    and not reasoning_fallback_used
                ):
                    reasoning_fallback_used = True
                    reasoning = EXTRACTION_REASONING_FALLBACK
                    log.warning(
                        "[GraphRAG] Reasoning cannot be disabled for this model; "
                        f"retrying with effort=low: {error}"
                    )
                    continue
                if (
                    max_tokens is not None
                    and not max_tokens_fallback_used
                    and _is_max_tokens_unsupported_error(error)
                ):
                    max_tokens_fallback_used = True
                    max_tokens = None
                    log.warning(
                        "[GraphRAG] Provider rejected the max_tokens guard; "
                        f"retrying once without it: {error}"
                    )
                    continue
                raise
            except (TypeError, ValueError) as error:
                if max_tokens is not None and not max_tokens_fallback_used:
                    max_tokens_fallback_used = True
                    max_tokens = None
                    log.warning(
                        "[GraphRAG] Provider rejected the max_tokens guard; "
                        f"retrying once without it: {error}"
                    )
                    continue
                raise

    async def _llm_extract_relations_impl(
        self,
        text: str,
        stray_cat=None,
        llm=None,
        attempt: int = 1,
        source: str | None = None,
        timeout_key: str | None = None,
    ) -> Dict[str, Any]:
        """Extract ``{"concepts","relations"}`` or report a truthful phase state.

        Every LLM outcome maps onto a ``PhaseResult``-compatible dict:

        - clean extraction -> ``{"status": "done", concepts, relations}``.
          ``done`` always carries at least one storable item on BOTH the
          lenient and the native structured-output branch;
        - no usable LLM -> ``error`` (a configuration problem, never
          ``skipped``);
        - transient failure — ``StructuredLLMError`` with NO raw text (the
          client failed before producing output: timeout / 429 / 5xx / dropped
          connection) or any other exception escaping the client ->
          ``not_ready``;
        - provider length limit (message/attribute/truncated-JSON signal) ->
          internal ``length_limit`` (checked before the empty-raw/lenient and
          timeout/transient branches); the batch runner splits and retries, so
          this status never reaches the phase boundary;
        - wall-clock/client timeout -> after each timeout the call deadline
          doubles (1x -> 2x -> 4x, capped at 4x) and the outcome is ``not_ready``
          so the phase retries within its budget; a timeout at the 4x cap is
          ``error`` naming the timeout used and the attempt count. ``timeout_key``
          selects the per-batch/group multiplier (custom one-stage batches);
          ``None`` keeps the per-source multiplier. The await is bounded by
          ``CAT_INGESTION_LLM_CALL_TIMEOUT_SECONDS`` times the multiplier (base
          default 180 s), so a stalled streaming socket can never keep the phase
          ``processing``;
        - a VALID structured result that is empty on non-empty text -> the
          caller turns it into ``done`` + an ``empty-extraction`` warning (the
          content has no concepts/relations; the call succeeded);
        - unparsable output on non-empty text (a ``StructuredLLMError`` whose
          raw text yields no items) -> ``not_ready`` on the FIRST attempt
          (transient, retried inside the phase's budget), then ``error``
          carrying a raw prefix;
        - partial extraction (items dropped: a non-whitelisted type, blank
          endpoints, a blank concept text, a blank relation text, or a
          malformed non-list ``concepts``/``relations`` container) ->
          ``error`` carrying ``dropped=<n>`` and a raw prefix;
        - over-cap output in default prompt mode (more concepts than
          ``concept_extraction_max_concepts_per_batch`` or more relations than
          ``concept_relation_max_per_call``) -> truncated in order with a
          truncation warning, never a partial-extraction error; a custom
          prompt is not item-capped;
        - a provider rejecting the per-call ``max_tokens`` guard -> retried
          once without the guard; a failure after that follows the mapping
          above.

        The empty/partial gate runs on both branches. A non-list container
        (``null``, a number, a dict, a string) is coerced to zero parsed items
        but counted as at least one dropped candidate, so it can neither raise
        nor pass silently.

        ``attempt`` is the per-source counter maintained by
        ``_extract_concept_relations`` (the diary ``attempt`` is not exposed to
        the phase body).
        """
        # Public-entry guard: the only caller (the phase body) always passes a
        # resolved, usable llm; this keeps a direct call with a stray_cat sane.
        if llm is None:
            if stray_cat is not None:
                llm = getattr(stray_cat, "large_language_model", None)
        if not self._is_usable_llm(llm):
            log.error("[GraphRAG] No usable LLM configured for graph concept extraction")
            return {
                "status": "error",
                "reason": "no LLM configured for graph concept extraction",
            }
        # Use the per-agent prompt from settings; fall back to the built-in
        # default when it is not configured (None / empty) or is a known
        # default template. The document text is concatenated after the prompt
        # (no {text} placeholder anymore). Prompts saved while the placeholder
        # still existed are handled too.
        prompt_mode = _concept_relations_prompt_mode(self._concept_relations_prompt)
        if prompt_mode == "default":
            template = CONCEPT_RELATIONS_EXTRACTION_TEMPLATE
        else:
            template = (
                self._concept_relations_prompt
                or CONCEPT_RELATIONS_EXTRACTION_TEMPLATE
            )
        # RAW definition strings (comments + formatting preserved verbatim,
        # todo 3) are interpolated into the prompt placeholders.
        full_prompt = template.replace("{concept_definitions}", self._raw_concept_definitions).replace("{relation_definitions}", self._raw_relation_definitions)
        if "{text}" in full_prompt:
            full_prompt = full_prompt.replace("{text}", text)
        else:
            full_prompt = f"{full_prompt}\n{text}"

        # Structured extraction via the plugin's own StructuredLLM utility
        # (todo 1): native with_structured_output when the LLM supports it,
        # JSON-schema prompt fallback otherwise. The dynamic Pydantic output
        # model (todo 2) whitelist-enforces concept/relation types at
        # validation time.
        output_model = self._build_llm_output_model("combined")
        call_timeout = self._concept_call_timeout_seconds(source, timeout_key)
        try:
            # Wall-clock deadline: streaming responses have no overall
            # deadline, so the await itself must be bounded or a stalled
            # socket keeps the phase ``processing`` forever. The structured
            # call also runs with streaming disabled for this call only
            # (``_without_streaming``), with the per-call ``max_tokens`` guard
            # and, on OpenRouter, with reasoning turned off: the model defaults
            # to effort ``high``, and hidden reasoning tokens dominated the
            # latency while the extraction only needs the final JSON.
            result = await self._run_structured_extraction_with_fallbacks(
                full_prompt, llm, output_model, call_timeout
            )
            model = result.model
            if hasattr(model, "model_dump"):
                data = model.model_dump()
            else:
                data = model or {}
            concepts = data.get("concepts") or []
            relations = data.get("relations") or []
            raw = getattr(result, "text", "") or ""
            # The output model only enforces non-empty STRINGS, so a
            # whitespace-only concept text / relation endpoint is schema-valid
            # yet unstorable (``_store_concept_relations`` skips it). Drop what
            # the store would skip; what remains is the real product.
            concepts, relations = self._drop_unstorable_items(concepts, relations)
            if not concepts and not relations:
                # The LLM call itself SUCCEEDED and returned a valid empty
                # product: the content has no concepts/relations. That is
                # ``done`` (with the caller's ``empty-extraction`` warning),
                # never a retryable failure.
                log.warning(
                    f"[GraphRAG] LLM extraction produced empty concepts/relations "
                    f"(valid empty result); raw={raw[:300]!r}"
                )
                return {
                    "status": "done",
                    "concepts": [],
                    "relations": [],
                    "processed": 0,
                }
            # Same dropped-item gate as the lenient path: stale items the
            # schema let through but the store skipped are a partial
            # extraction, never a quiet ``done``.
            dropped = self._count_dropped_items(raw, concepts, relations)
            if dropped > 0:
                return {
                    "status": "error",
                    "reason": (
                        f"partial LLM extraction: dropped={dropped} item(s); "
                        f"raw={raw[:300]!r}"
                    ),
                }
            concepts, relations = self._enforce_extraction_caps(
                concepts, relations, prompt_mode=prompt_mode, source=source
            )
            return {"status": "done", "concepts": concepts, "relations": relations}
        except StructuredLLMError as e:
            if _is_reasoning_mandatory_error(e):
                # The effort=low fallback also failed (or the first error
                # reached here without a retry): this is terminal, never
                # ``not_ready`` — retrying the same body can never succeed and
                # would burn the phase's whole not-ready budget (~60 calls).
                log.error(
                    "[GraphRAG] Reasoning cannot be disabled for this model "
                    f"and the effort=low fallback also failed: {e}"
                )
                return {
                    "status": "error",
                    "reason": f"reasoning cannot be disabled for this model: {e}",
                }
            if _is_length_limit_error(e):
                log.warning(
                    f"[GraphRAG] LLM extraction hit a provider length limit "
                    f"(attempt {attempt}): {e}"
                )
                return {
                    "status": "length_limit",
                    "reason": f"provider length limit: {e}",
                }
            raw = e.raw_text or ""
            if not raw.strip():
                # No model text at all: the native client failed before
                # producing output (timeout / 429 / 5xx / dropped connection).
                # That is the transient class, never a terminal parse error.
                log.warning(
                    f"[GraphRAG] Transient structured LLM failure (attempt "
                    f"{attempt}): {e}"
                )
                return {
                    "status": "not_ready",
                    "reason": f"transient structured LLM failure: {e}",
                    "retry_after": 5,
                }
            log.warning(
                f"[GraphRAG] Structured LLM extraction failed (attempt {attempt}), "
                f"falling back to lenient parsing: {e}"
            )
            # Lenient fallback: the parser returns the {"concepts","relations"}
            # dict natively (todo 5), so a fully-parsed result feeds straight
            # into the store.
            data = self._parse_concept_relations(raw)
            concepts = data.get("concepts", [])
            relations = data.get("relations", [])
            if not concepts and not relations:
                log.warning(
                    f"[GraphRAG] LLM extraction produced empty concepts/relations "
                    f"(attempt {attempt}); raw={raw[:300]!r}"
                )
                if attempt <= 1:
                    return {
                        "status": "not_ready",
                        "reason": (
                            "unparsable LLM extraction "
                            f"(attempt {attempt}); raw={raw[:300]!r}"
                        ),
                        "retry_after": 5,
                    }
                return {
                    "status": "error",
                    "reason": (
                        "unparsable LLM extraction "
                        f"after {attempt} attempt(s); raw={raw[:300]!r}"
                    ),
                }
            dropped = self._count_dropped_items(raw, concepts, relations)
            if dropped > 0:
                return {
                    "status": "error",
                    "reason": (
                        f"partial LLM extraction: dropped={dropped} item(s); "
                        f"raw={raw[:300]!r}"
                    ),
                }
            concepts, relations = self._enforce_extraction_caps(
                concepts, relations, prompt_mode=prompt_mode, source=source
            )
            return {"status": "done", "concepts": concepts, "relations": relations}
        except Exception as e:  # noqa: BLE001 - client failure or timeout
            if _is_length_limit_error(e):
                log.warning(
                    f"[GraphRAG] LLM extraction hit a provider length limit "
                    f"(attempt {attempt}): {type(e).__name__}: {e}"
                )
                return {
                    "status": "length_limit",
                    "reason": (
                        f"provider length limit: {type(e).__name__}: {e}"
                    ),
                }
            if _is_timeout_error(e):
                # Adaptive timeout escalation: a timeout doubles the NEXT
                # attempt's call deadline (1x -> 2x -> 4x) and stays transient;
                # a timeout while already at the 4x cap is terminal and names
                # the timeout used so the phase cannot stay processing forever.
                log.warning(
                    f"[GraphRAG] LLM extraction timed out after "
                    f"{call_timeout:g}s (attempt {attempt}): "
                    f"{type(e).__name__}: {e}"
                )
                if self._escalate_concept_call_timeout(source, timeout_key):
                    next_timeout = self._concept_call_timeout_seconds(
                        source, timeout_key
                    )
                    return {
                        "status": "not_ready",
                        "reason": (
                            f"LLM extraction timed out after {call_timeout:g}s "
                            f"(attempt {attempt}); retrying with "
                            f"{next_timeout:g}s"
                        ),
                        "retry_after": 5,
                    }
                return {
                    "status": "error",
                    "reason": (
                        f"LLM extraction timed out after {call_timeout:g}s "
                        f"after {attempt} attempt(s)"
                    ),
                }
            log.warning(
                f"[GraphRAG] Transient LLM extraction failure (attempt {attempt}): "
                f"{type(e).__name__}: {e}"
            )
            return {
                "status": "not_ready",
                "reason": (
                    "transient LLM extraction failure: "
                    f"{type(e).__name__}: {e}"
                ),
                "retry_after": 5,
            }

    @staticmethod
    def _split_text_at_separators(
        text: str, separators: Tuple[str, ...]
    ) -> Optional[Tuple[str, str]]:
        """Split ``text`` at the separator occurrence closest to its midpoint.

        Returns ``(left, right)`` with both sides non-empty and strictly shorter
        than ``text``, or ``None`` when no usable separator exists. Sentence
        separators keep the punctuation on the left side; paragraph/newline
        separators are removed from both sides.
        """
        candidates: List[Tuple[int, int, int]] = []
        midpoint = len(text) // 2
        for separator in separators:
            start = 0
            while True:
                index = text.find(separator, start)
                if index < 0:
                    break
                if separator in (". ", "! ", "? "):
                    left_end = index + 1
                    right_start = index + len(separator)
                else:
                    left_end = index
                    right_start = index + len(separator)
                left = text[:left_end]
                right = text[right_start:]
                if (
                    left.strip()
                    and right.strip()
                    and left != text
                    and right != text
                ):
                    candidates.append(
                        (abs(left_end - midpoint), left_end, right_start)
                    )
                start = index + 1
        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1]))
        _, left_end, right_start = candidates[0]
        return text[:left_end], text[right_start:]

    def _split_extraction_batch(
        self, point_texts: List[str], text: str
    ) -> Optional[Tuple[List[str], List[str]]]:
        """Split a length-limited batch at the first usable boundary.

        Point boundary first (when multiple point texts exist), then paragraph
        (``"\\n\\n"``), sentence (``". "``, ``"! "``, ``"? "`` or newline) and
        character midpoint. Returns ``None`` when no split yields two non-empty,
        strictly smaller parts.
        """
        if len(point_texts) > 1:
            mid = len(point_texts) // 2
            left = point_texts[:mid]
            right = point_texts[mid:]
            if left and right:
                return left, right
        split = self._split_text_at_separators(text, ("\n\n",))
        if split is not None:
            return [split[0]], [split[1]]
        split = self._split_text_at_separators(text, (". ", "! ", "? ", "\n"))
        if split is not None:
            return [split[0]], [split[1]]
        if len(text) >= 2:
            mid = len(text) // 2
            left, right = text[:mid], text[mid:]
            if left.strip() and right.strip() and left != text and right != text:
                return [left], [right]
        return None

    async def _run_extraction_batch_with_split(
        self,
        point_texts: List[str],
        *,
        llm: Any,
        attempt: int = 1,
        source: str | None = None,
        depth: int = 0,
        extract_fn: Any = None,
        split_state: Dict[str, Any] | None = None,
        on_split_progress: Any = None,
        _child_counter: List[int] | None = None,
        _child_index: int | None = None,
    ) -> Dict[str, Any]:
        """Run one extraction batch, recursively splitting on length limits.

        ``point_texts`` are the ordered point contents of the batch; they are
        joined with ``"\\n\\n"`` for the extraction call. ``extract_fn``
        optionally replaces ``_llm_extract_relations`` (concepts-only Stage 1
        calls reuse the same splitter); it is called as
        ``extract_fn(text, llm=..., attempt=..., source=...)`` and must return
        the same outcome shape. A ``length_limit`` outcome is split
        recursively, in order:

        1. point boundary when more than one point text is available;
        2. paragraph boundary (``"\\n\\n"``);
        3. sentence boundary (``". "``, ``"! "``, ``"? "`` or newline);
        4. character midpoint.

        Splitting stops at ``concept_extraction_min_split_chars`` (the current
        text is too small to split) or ``concept_extraction_max_split_depth``.
        A terminal unsplittable length limit becomes ``error``; a child
        ``not_ready``/``error`` propagates; successful children are merged by
        concatenating concepts and relations in order (later todos dedupe).
        ``length_limit`` is never returned to the phase boundary.

        When ``split_state`` is provided (Stage 1/2 progress), the runner
        records ``stage``/``index``/``depth``/``split``/``completed_children``
        and ``last_status`` in it and calls ``on_split_progress`` after each
        child completion/failure so the payload is persisted. Resume
        granularity: completed batches/groups are skipped; an interrupted
        split batch restarts its split tree from the root (the persisted
        state is observational/diagnostic, never raw source text).
        """
        texts = [t for t in point_texts if isinstance(t, str) and t.strip()]
        if not texts:
            return {"status": "error", "reason": "no text to extract"}
        text = "\n\n".join(texts)
        if _child_counter is None:
            _child_counter = [0]
        if split_state is not None and depth > int(
            split_state.get("depth") or 0
        ):
            split_state["depth"] = depth
        extractor = extract_fn or self._llm_extract_relations
        outcome = await extractor(
            text, llm=llm, attempt=attempt, source=source
        )
        if outcome.get("status") != "length_limit":
            if split_state is not None:
                if _child_index is not None:
                    if outcome.get("status") == "done":
                        completed = split_state.setdefault(
                            "completed_children", []
                        )
                        if _child_index not in completed:
                            completed.append(_child_index)
                    split_state["last_status"] = outcome.get("status")
                    if on_split_progress is not None:
                        await on_split_progress()
                elif depth == 0:
                    split_state["last_status"] = outcome.get("status")
            return outcome

        min_chars = max(1, int(self._concept_extraction_min_split_chars))
        max_depth = max(0, int(self._concept_extraction_max_split_depth))
        if depth >= max_depth or len(text) <= min_chars:
            if split_state is not None:
                split_state["last_status"] = "error"
                if on_split_progress is not None:
                    await on_split_progress()
            return {
                "status": "error",
                "reason": (
                    f"provider length limit persisted at split depth {depth} "
                    f"({len(text)} chars, min_split_chars={min_chars}, "
                    f"max_split_depth={max_depth}): {outcome.get('reason')}"
                ),
            }

        split = self._split_extraction_batch(texts, text)
        if split is None:
            if split_state is not None:
                split_state["last_status"] = "error"
                if on_split_progress is not None:
                    await on_split_progress()
            return {
                "status": "error",
                "reason": (
                    f"provider length limit persisted with no splittable "
                    f"boundary at split depth {depth} ({len(text)} chars): "
                    f"{outcome.get('reason')}"
                ),
            }
        if split_state is not None:
            split_state["split"] = True
            split_state["last_status"] = "length_limit"
            if on_split_progress is not None:
                await on_split_progress()
        left_texts, right_texts = split
        left_index = _child_counter[0]
        _child_counter[0] += 1
        right_index = _child_counter[0]
        _child_counter[0] += 1
        left = await self._run_extraction_batch_with_split(
            left_texts,
            llm=llm,
            attempt=attempt,
            source=source,
            depth=depth + 1,
            extract_fn=extract_fn,
            split_state=split_state,
            on_split_progress=on_split_progress,
            _child_counter=_child_counter,
            _child_index=left_index,
        )
        if left.get("status") != "done":
            if split_state is not None and depth == 0:
                split_state["last_status"] = left.get("status")
            return left
        right = await self._run_extraction_batch_with_split(
            right_texts,
            llm=llm,
            attempt=attempt,
            source=source,
            depth=depth + 1,
            extract_fn=extract_fn,
            split_state=split_state,
            on_split_progress=on_split_progress,
            _child_counter=_child_counter,
            _child_index=right_index,
        )
        if right.get("status") != "done":
            if split_state is not None and depth == 0:
                split_state["last_status"] = right.get("status")
            return right
        if split_state is not None and depth == 0:
            split_state["last_status"] = "done"
            if on_split_progress is not None:
                await on_split_progress()
        return {
            "status": "done",
            "concepts": list(left.get("concepts", []))
            + list(right.get("concepts", [])),
            "relations": list(left.get("relations", []))
            + list(right.get("relations", [])),
        }

    def _enforce_extraction_caps(
        self,
        concepts: List[Dict[str, Any]],
        relations: List[Dict[str, Any]],
        *,
        prompt_mode: str = "default",
        source: str | None = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Truncate over-cap concepts/relations in order, logging a warning.

        Only the default prompt mode applies the configured item caps; a
        custom prompt keeps its full output (only the ``max_tokens`` guard and
        later split/dedup apply). Order is preserved so the importance ordering
        requested by the default prompts keeps the most important items.
        """
        if prompt_mode != "default":
            return concepts, relations
        max_concepts = self._concept_extraction_max_concepts_per_batch
        max_relations = self._concept_relation_max_per_call
        if len(concepts) > max_concepts:
            log.warning(
                f"[GraphRAG] Truncating {len(concepts)} concepts to "
                f"{max_concepts} for '{source or 'unknown'}' "
                "(importance order preserved)"
            )
            concepts = concepts[:max_concepts]
        if len(relations) > max_relations:
            log.warning(
                f"[GraphRAG] Truncating {len(relations)} relations to "
                f"{max_relations} for '{source or 'unknown'}' "
                "(importance order preserved)"
            )
            relations = relations[:max_relations]
        return concepts, relations

    @staticmethod
    def _drop_unstorable_items(
        concepts: List[Dict], relations: List[Dict]
    ) -> Tuple[List[Dict], List[Dict]]:
        """Items dropped from a validated native product, before the gate.

        ``_store_concept_relations`` skips a concept with a blank ``text`` and a
        relation with a blank ``origin``/``destination``; the output model only
        rejects a blank concept text/endpoint (a blank relation ``text`` is
        allowed). When SOME items survive, the removed ones are counted by
        ``_count_dropped_items`` and the extraction is a partial ``error``.
        When NONE survives, the product is a valid empty one (``done`` with the
        ``empty-extraction`` warning): blank-only items are how the model says
        it found nothing.

        A blank relation ``text`` is dropped HERE even though the store would
        still write the edge: the model must not reject the whole payload for
        it, but it must not silently pass as a clean extraction either, so it
        becomes a counted drop.
        """

        def _text(value: Any) -> str:
            return str(value or "").strip()

        kept_concepts = [
            c for c in concepts if isinstance(c, dict) and _text(c.get("text"))
        ]
        kept_relations = [
            r
            for r in relations
            if isinstance(r, dict)
            and _text(r.get("origin"))
            and _text(r.get("destination"))
            and _text(r.get("text"))
        ]
        return kept_concepts, kept_relations

    def _count_dropped_items(
        self, raw: str, concepts: List[Dict], relations: List[Dict]
    ) -> int:
        """Items the lenient parse rejected from a raw LLM payload.

        Counts candidate records in the raw JSON (new ``{concepts,relations}``
        contract or the legacy bare list) and subtracts the records the parse
        kept. Concepts synthesized from a legacy list are not counted as raw
        candidates, so only genuinely dropped relation records are reported.
        """
        raw_concepts, raw_relations = self._raw_item_counts(raw)
        dropped = max(0, raw_concepts - len(concepts))
        dropped += max(0, raw_relations - len(relations))
        return dropped

    def _raw_item_counts(self, raw: str) -> Tuple[int, int]:
        """``(concept_items, relation_items)`` present in a raw LLM payload."""
        text = (raw or "").strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        text = text.strip()
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\[[\s\S]*\]", text)
            if not match:
                return 0, 0
            try:
                data = json.loads(match.group())
            except json.JSONDecodeError:
                return 0, 0
        if isinstance(data, list):
            return 0, len(data)
        if not isinstance(data, dict):
            return 0, 0
        # A MISSING key means "no candidates", but a PRESENT key with a
        # malformed non-list value (``null``, a number, a dict, a string) means
        # its records were all dropped and must count as at least one.
        raw_concepts = data["concepts"] if "concepts" in data else []
        raw_relations = data["relations"] if "relations" in data else []
        return (
            self._raw_container_count(raw_concepts),
            self._raw_container_count(raw_relations),
        )

    @staticmethod
    def _raw_container_count(value: Any) -> int:
        """Candidate record count of one raw payload container.

        A list counts its records. Any other PRESENT value (``null``, a dict, a
        string, a number) is a MALFORMED container: its records were all
        dropped, so it counts as at least one candidate — never as zero, which
        would hide the loss. A missing key is handled by the caller, which
        passes an empty list.
        """
        if isinstance(value, list):
            return len(value)
        if isinstance(value, dict):
            return max(1, len(value))
        return 1

    def _parse_concept_relations(self, raw: str) -> Dict[str, list]:
        """Parse an LLM JSON payload into the ``{"concepts","relations"}`` shape.

        New contract: ``{"concepts": [{"type","text"}], "relations":
        [{"type","origin","destination","text"}]}``. ``type`` values are
        uppercased and whitelist-enforced against ``self._concept_definitions``
        / ``self._relation_definitions``; a concept whose type is absent or not
        whitelisted falls back to ``CONCEPT`` (A1), while a non-whitelisted
        relation is dropped entirely.

        Legacy (M18): a bare LIST of ``{subject, relation_type, object,
        [subject_type], [object_type]}`` is normalized into the new shape, with
        ``concepts`` derived from the unique subjects/objects.

        Never raises: malformed JSON / non-dict payloads yield
        ``{"concepts": [], "relations": []}``. A non-list ``concepts`` /
        ``relations`` container (``null``, a number, a dict, a string) is a
        malformed payload, not an iterable: it is coerced to zero parsed
        candidates here, while ``_raw_container_count`` still counts it as a
        dropped item in the partial-extraction gate.
        """
        import re
        import json

        text = raw.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
            text = text.strip()

        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            # Lenient: pull a bare JSON array (legacy shape) out of prose.
            match = re.search(r"\[[\s\S]*\]", text)
            if match:
                try:
                    data = json.loads(match.group())
                except json.JSONDecodeError:
                    return {"concepts": [], "relations": []}
            else:
                return {"concepts": [], "relations": []}

        # Legacy (M18): bare list of {subject, relation_type, object, ...}.
        if isinstance(data, list):
            valid = set(self._relation_definitions.keys())
            relations = []
            concepts: Dict[str, Dict[str, str]] = {}
            for item in data:
                if not isinstance(item, dict):
                    continue
                s = str(item.get("subject", "")).strip()
                o = str(item.get("object", "")).strip()
                r = str(item.get("relation_type", "")).strip().upper()
                if not (s and o) or r not in valid:
                    continue
                relations.append(
                    {"type": r, "origin": s, "destination": o, "text": ""}
                )
                st = str(item.get("subject_type", "") or "").strip().upper()
                ot = str(item.get("object_type", "") or "").strip().upper()
                if st not in self._concept_definitions:
                    st = "CONCEPT"
                if ot not in self._concept_definitions:
                    ot = "CONCEPT"
                concepts.setdefault(
                    s.casefold(), {"type": st, "text": s, "_norm": s.casefold()}
                )
                concepts.setdefault(
                    o.casefold(), {"type": ot, "text": o, "_norm": o.casefold()}
                )
            return {"concepts": list(concepts.values()), "relations": relations}

        # New contract: {"concepts": [...], "relations": [...]}.
        if not isinstance(data, dict):
            return {"concepts": [], "relations": []}

        # A non-list container must never be iterated: ``null`` / ``0`` raise
        # ``TypeError`` and would skip the dropped-item count below. Coerce it
        # to an empty candidate list; the raw count still sees the key present
        # and counts it as a dropped item.
        raw_concepts = data.get("concepts", [])
        if not isinstance(raw_concepts, list):
            raw_concepts = []
        raw_relations = data.get("relations", [])
        if not isinstance(raw_relations, list):
            raw_relations = []

        concepts = []
        for item in raw_concepts:
            if not isinstance(item, dict):
                continue
            ctype = str(item.get("type", "")).strip().upper()
            if ctype not in self._concept_definitions:
                ctype = "CONCEPT"  # A1 fallback
            ctext = str(item.get("text", "")).strip()
            if not ctext:
                continue
            concepts.append(
                {"type": ctype, "text": ctext, "_norm": ctext.casefold()}
            )

        relations = []
        for item in raw_relations:
            if not isinstance(item, dict):
                continue
            rtype = str(item.get("type", "")).strip().upper()
            if rtype not in self._relation_definitions:
                continue  # drop non-whitelisted
            origin = str(item.get("origin", "")).strip()
            destination = str(item.get("destination", "")).strip()
            if not (origin and destination):
                continue  # drop relations with empty endpoints
            relations.append(
                {
                    "type": rtype,
                    "origin": origin,
                    "destination": destination,
                    "text": str(item.get("text", "")).strip(),
                    "_norm_origin": origin.casefold(),
                    "_norm_destination": destination.casefold(),
                }
            )

        return {"concepts": concepts, "relations": relations}

    # ── Concept-generation lifecycle (todos 8-13, concurrency/atomicity) ─────

    async def _resolve_agent_llm_identity(self) -> str:
        """Stable, secret-free identifier of the agent's configured LLM.

        Resolved the same way the extraction phase resolves its LLM: the
        agent-scoped ``llm`` service setting (``ServiceProvider`` /
        ``_resolve_agent_llm`` read the same category). The identifier is
        ``<config class name>:<model>`` — never a client object and never
        credentials; a missing/default/dumb LLM collapses to a stable sentinel
        so the fingerprint stays deterministic.

        Not cached per handler instance: a change of the agent's LLM fires no
        hook, and a long-lived handler (for example a websocket session) must
        still observe the new setting on its next fingerprint/tag computation.
        """
        identity = "none"
        agent_id = getattr(self, "agent_id", None)
        if agent_id:
            try:
                # lazy import (plugin import-safe rule)
                from cat.db.cruds import settings as crud_settings

                saved = await crud_settings.get_settings_by_category(agent_id, "llm")
                if saved:
                    name = str(saved.get("name") or "")
                    value = saved.get("value") or {}
                    model = value.get("model") if isinstance(value, dict) else None
                    if name and name != "LLMDefaultConfig":
                        identity = f"{name}:{model or ''}"
                    else:
                        identity = "default"
            except Exception:  # noqa: BLE001
                identity = "unknown"

        return identity

    async def _concept_fingerprint(self) -> str:
        """Stable SHA-256 fingerprint of the effective concept-relations config.

        Hashes the same canonical material returned by ``concept_phase_settings``
        (parsed definitions, whitespace-stripped prompt, agent-level LLM identity,
        ``enable_concept_relations``, the batched-extraction settings and the
        batch pipeline version) with sorted JSON keys, so cosmetic edits do NOT
        produce a spurious generation change while every material field does. The resulting token tags every concept node/edge written by
        ``_store_concept_relations`` (the ``concept_gen`` property) and is what
        the save-trigger recompute (todo 12) flips to. Migration impact: the
        material set now includes definitions, prompt and LLM identity alongside
        the toggle, so pre-existing ``concept_gen`` values no longer match and
        concepts are recomputed once under the new fingerprint.
        """
        material = await self.concept_phase_settings()
        payload = json.dumps(
            material, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    async def has_stale_visible_concepts(self, fingerprint: str) -> bool:
        """Whether this tenant still shows concepts of a generation other than ``fingerprint``: concept nodes, or
        concept edges between entities spaCy also found, written with other concept settings or another LLM and not
        deactivated by a flip. Then the concepts must be recomputed to ``fingerprint`` (a change of the agent's LLM
        fires no hook: this is how the plugin notices it). Read only, one row at most."""
        await self._ensure_connected()
        async with self._get_session() as session:
            result = await session.run(
                cast(LiteralString, STALE_VISIBLE_CONCEPTS_QUERY), tenant_id=self.agent_id, gen=fingerprint,
            )
            return await result.single() is not None

    async def _read_concept_gen(self, tenant_id: str | None = None) -> str | None:
        """Read the tenant's active concept-generation marker.

        ``concept_gen_active`` on the tenant's Collection node is the PERSISTED
        source of truth for which ``concept_gen`` is currently visible to the
        retrieval gate (``_recall_entity_related``). Plain ``session.run``, no
        transaction — EpochMixin style. Returns None when no marker exists yet
        (no flip has ever run for this tenant).
        """
        tenant_id = tenant_id or self.agent_id
        await self._ensure_connected()
        async with self._get_session() as session:
            result = await session.run(
                cast(
                    LiteralString,
                    "MATCH (c:Collection {tenant_id: $tenant_id}) "
                    "RETURN c.concept_gen_active AS gen LIMIT 1",
                ),
                tenant_id=tenant_id,
            )
            record = await result.single()
            if record is not None and record["gen"] is not None:
                return str(record["gen"])
            return None

    async def _active_concept_gen(self, fingerprint: str | None = None) -> str:
        """The concept generation the retrieval gate treats as active for this tenant.

        The persisted Collection marker wins when present; without a marker (no flip has ever run) the current
        config fingerprint is active, matching what ingestion tags with. ``fingerprint`` avoids recomputing it when
        the caller already has it.
        """
        active_gen = await self._read_concept_gen(self.agent_id)
        if active_gen is None:
            active_gen = fingerprint if fingerprint is not None else await self._concept_fingerprint()
        return active_gen

    @tenant_write_locked("_write_concept_gen")
    async def _write_concept_gen(self, tenant_id: str, gen: str) -> None:
        """Persist the tenant's active concept-generation marker.

        ``MERGE`` guarantees the Collection node exists even when the tenant has
        no stored documents yet (mirrors the Epoch node pattern). Plain
        ``session.run``, no transaction.
        """
        await self._ensure_connected()
        async with self._get_session() as session:
            await session.run(
                cast(
                    LiteralString,
                    "MERGE (c:Collection {tenant_id: $tenant_id}) "
                    "SET c.concept_gen_active = $gen",
                ),
                tenant_id=tenant_id,
                gen=gen,
            )

    @tenant_write_locked("_flip_concept_gen")
    async def _flip_concept_gen(
        self, tenant_id: str, expected_prev_gen: str | None, new_gen: str
    ) -> bool:
        """Atomically deactivate every non-``new_gen`` concept tag and switch
        the tenant's ``concept_gen_active`` marker to ``new_gen``.

        All four statements run in ONE managed write transaction (capped by the
        shared write semaphore), so the flip is all-or-nothing:

        1. Gen-guard read: the current marker must still be in the expected
           state (``expected_prev_gen``). If ``expected_prev_gen`` is a string,
           the marker must equal it; if None, the marker must be absent/empty
           (a ``MATCH`` for CONFLICTING markers — any row means an occupied
           marker from a newer flip). When a newer save flipped the marker in
           the meantime, the guard finds the conflict and raises
           ``_ConceptGenGuardAbort``: the whole transaction rolls back and the
           method returns False, so concurrent recompute jobs stay
           single-flight — the persisted marker IS the lock.
        2. Nodes: every Entity tagged with a ``concept_gen`` other than
           ``new_gen`` gets ``concept_gen_active = false`` bookkeeping ONLY.
           The retrieval gate never reads this boolean (Metis M1).
        3. Edges: the same for RELATED_TO relationships.
        4. Marker: MERGE the Collection node and SET ``concept_gen_active``.

        Nodes/edges freshly written with ``concept_gen = new_gen`` keep
        ``concept_gen_active`` UNSET, so they pass the tag-based gate. Every
        MATCH is tenant-scoped; no other tenant's graph is touched.

        Note: the ``expected_prev_gen is None`` guard uses the complement idiom
        (match CONFLICTING markers) instead of ``IS NULL OR NOT coalesce(...)``
        so that a tenant with NO Collection node yet still reads as "marker
        absent" and the flip can proceed — the task's literal predicate would
        abort on that legitimate case (a fresh tenant configuring the plugin
        before any ingestion) and would loop forever in the recompute job.
        """

        class _ConceptGenGuardAbort(Exception):
            pass

        async def _flip(tx):
            if expected_prev_gen is None:
                # Guard succeeds when there is NO conflicting marker (absent
                # marker / no Collection node yet) -> abort only on a hit.
                result = await tx.run(
                    cast(LiteralString, CONCEPT_FLIP_GUARD_ABSENT_QUERY),
                    tenant_id=tenant_id,
                )
                guard_ok = await result.single() is None
            else:
                # Guard succeeds when the marker STILL equals the expected
                # previous generation -> abort when it no longer does.
                result = await tx.run(
                    cast(LiteralString, CONCEPT_FLIP_GUARD_QUERY),
                    tenant_id=tenant_id,
                    expected_prev=expected_prev_gen,
                )
                guard_ok = await result.single() is not None

            if not guard_ok:
                # A newer flip won the race (or the marker is occupied) ->
                # abort the whole transaction and report the loss.
                raise _ConceptGenGuardAbort()

            await tx.run(
                cast(LiteralString, CONCEPT_FLIP_NODES_QUERY),
                tenant_id=tenant_id,
                new_gen=new_gen,
            )
            await tx.run(
                cast(LiteralString, CONCEPT_FLIP_EDGES_QUERY),
                tenant_id=tenant_id,
                new_gen=new_gen,
            )
            await tx.run(
                cast(LiteralString, CONCEPT_FLIP_MARKER_QUERY),
                tenant_id=tenant_id,
                new_gen=new_gen,
            )

        async with self._neo4j_write_semaphore:
            async with self._get_session() as session:
                try:
                    await session.execute_write(_flip)
                except _ConceptGenGuardAbort:
                    return False
        return True

    @tenant_write_locked("_gc_stale_concept_nodes")
    async def _gc_stale_concept_nodes(self, tenant_id: str) -> None:
        """Deferred GC of concept nodes superseded by a generation flip.

        Removes Entity nodes that ``_flip_concept_gen`` marked
        ``concept_gen_active = false`` AND that no Document MENTIONS anymore.
        The ``NOT (e)<-[:MENTIONS]-()`` guard protects shared spaCy nodes: an
        entity that ``_store_concept_relations`` tagged and that NER later
        picked up keeps its MENTIONS edge and is never deleted (Metis B2).
        Runs in one plain ``session.run`` under the write semaphore — safe to
        schedule right after the flip, never blocks the read path.
        """
        await self._ensure_connected()
        async with self._neo4j_write_semaphore:
            async with self._get_session() as session:
                await session.run(
                    cast(LiteralString, CONCEPT_GC_STALE_QUERY),
                    tenant_id=tenant_id,
                )

    async def recompute_concept_relations(
        self,
        stray_cat,
        source_group: str | None = None,
        gen: str | None = None,
    ) -> bool:
        """Re-walk the tenant's stored Documents and re-extract concept
        relations from every source, tagging the writes with ``gen``.

        Enumerates the tenant's sources per collection (DECLARATIVE and
        EPISODIC) with the lightweight paged ``get_all_tenant_sources`` listing
        (documents without a source are grouped under ``unknown`` as before,
        documents without a chat under ``None``), processes one source at a
        time through the two-pass paged ``select_source_text_prefix`` (settings-
        driven budget ``concept_extraction_batch_chars * concept_extraction_max_batches``
        chars, no all-tenant content in RAM) and feeds the selected prefix to
        the batched ``_extract_concept_relations`` pipeline — the LLM re-runs
        on the planned batches and ``_store_concept_relations`` tags the
        resulting nodes/edges with ``gen``. After this completes,
        ``_flip_concept_gen`` deactivates every OTHER generation. No re-ingest,
        no re-embed, no full wipe; every query is tenant-scoped and the walk is
        serialized by the write semaphore.

        Returns ``True`` when concept-relations extraction is disabled or every
        source completed with status ``done``; returns ``False`` when any
        source returned a non-done outcome (the error is logged and the
        remaining sources are still processed). The caller must not flip the
        concept generation on ``False``: the existing job retry/forget path
        retries the recompute later.
        """
        if not self._enable_concept_relations:
            return True
        if gen is None:
            gen = await self._concept_fingerprint()

        await self._ensure_connected()
        collections = [str(VectorMemoryType.DECLARATIVE), str(VectorMemoryType.EPISODIC)]
        batch = _point_batch_size()
        groups: Dict[Tuple[str, Optional[str], str], None] = {}
        for collection in collections:
            offset: Optional[str] = None
            while True:
                page, next_offset = await self.get_all_tenant_sources(
                    collection, limit=batch, offset=offset
                )
                for source, chat_id in page:
                    if source_group is not None and source != source_group:
                        continue
                    groups.setdefault((source, chat_id, collection), None)
                if next_offset is None:
                    break
                offset = next_offset
            if source_group is None or source_group == "unknown":
                for chat_id in await self._sourceless_chat_ids(collection):
                    groups.setdefault(("unknown", chat_id, collection), None)

        all_done = True
        for source, chat_id, collection in sorted(
            groups, key=lambda k: (k[0], k[1] or "", k[2])
        ):
            if source == "unknown":
                payloads = await self._select_text_prefix_from_pages(
                    lambda c=collection, ch=chat_id: self._iter_sourceless_points(c, ch),
                    source=source,
                )
            else:
                payloads = await self.select_source_text_prefix(collection, source, chat_id)
            stored_count: Optional[int] = None
            document_ids: List[str] = []
            ids_collected = False
            if not payloads:
                # No usable text: a bounded metadata-only pass counts the source's stored points so
                # the all-binary/card case keeps the same ``empty-extraction`` warning with the real
                # count (the same rule as ``run_llm_extraction_phase``). The same pass collects the
                # source's document ids for provenance.
                count = 0
                if source == "unknown":
                    async for page in self._iter_sourceless_points(collection, chat_id, page_size=batch):
                        count += len(page)
                        document_ids.extend(str(p.id) for p in page if getattr(p, "id", None))
                        del page
                else:
                    async for page in self.iter_source_points(
                        collection, source, chat_id, with_vectors=False, page_size=batch
                    ):
                        count += len(page)
                        document_ids.extend(str(p.id) for p in page if getattr(p, "id", None))
                        del page
                stored_count = count
                ids_collected = True
            if not ids_collected:
                # Provenance covers ALL source documents, not only the selected LLM prefix.
                if source == "unknown":
                    document_ids = await self._collect_document_ids(
                        self._iter_sourceless_points(collection, chat_id, page_size=batch)
                    )
                else:
                    document_ids = await self._collect_document_ids(
                        self.iter_source_points(
                            collection, source, chat_id, with_vectors=False, page_size=batch
                        )
                    )
            outcome = await self._extract_concept_relations(
                source, payloads, stray_cat, gen=gen, stored_count=stored_count,
                document_ids=document_ids, collection_name=collection, chat_id=chat_id,
            )
            if isinstance(outcome, dict) and outcome.get("status") != "done":
                all_done = False
                log.error(
                    f"[GraphRAG] Concept recompute for '{source}' did not "
                    f"complete: status={outcome.get('status')} "
                    f"reason={outcome.get('reason')}"
                )
        return all_done

    def _build_llm_output_model(self, kind: str = "combined") -> type[BaseModel]:
        """Dynamically build the Pydantic output model for structured LLM
        concept/relation extraction (todo 2, mygraph-structured-llm-extraction).

        ``kind`` selects the output shape:

        - ``"combined"`` (default): the legacy ``ExtractionResult`` with
          unbounded ``concepts`` and ``relations`` lists (custom prompts and
          the current combined default path);
        - ``"concepts"``: ``ConceptBatchOutput`` with ``concepts`` capped at
          ``concept_extraction_max_concepts_per_batch`` (``maxItems`` in the
          JSON schema);
        - ``"relations"``: ``RelationGroupOutput`` with ``relations`` capped at
          ``concept_relation_max_per_call`` (``maxItems`` in the JSON schema).

        The ``type`` fields are Literal unions over the configured
        concept/relation definition keys (uppercased by ``parse_definitions``),
        so the LLM output is whitelist-enforced at validation time. Values are
        case-normalized (strip + upper) BEFORE Literal validation, so the LLM
        may emit lowercase/mixed-case types. If a parsed definitions dict is
        empty (e.g. an all-comment settings field), the built-in defaults are
        used for the model build ONLY — the stored dicts are left untouched.

        Constraint choice: ``min_length=1`` guards the concept ``text`` and the
        relation endpoints, because an empty one produces no node/edge. The
        relation ``text`` deliberately has NO minimum length: the store
        tolerates a blank relation text, so rejecting the WHOLE payload for it
        would be stricter than the writer. Such an item is instead dropped and
        counted by ``_drop_unstorable_items``/``_count_dropped_items``, so one
        blank text becomes a ``dropped=<n>`` partial result, never a schema
        rejection and never a silent ``done``.
        """
        concept_keys = sorted(self._concept_definitions.keys()) or sorted(
            parse_definitions(DEFAULT_CONCEPT_DEFINITIONS).keys()
        )
        relation_keys = sorted(self._relation_definitions.keys()) or sorted(
            parse_definitions(DEFAULT_RELATION_DEFINITIONS).keys()
        )

        ConceptType = Annotated[Literal[*concept_keys], BeforeValidator(_upper_str)]
        RelationType = Annotated[Literal[*relation_keys], BeforeValidator(_upper_str)]

        Concept = create_model(
            "Concept",
            type=(ConceptType, ...),
            text=(str, Field(min_length=1)),
        )
        Relation = create_model(
            "Relation",
            type=(RelationType, ...),
            origin=(str, Field(min_length=1)),
            destination=(str, Field(min_length=1)),
            # No min_length: the store writes the edge even with a blank text.
            # A blank text is dropped and counted downstream instead of
            # rejecting the whole payload at validation time.
            text=(str, ...),
        )
        if kind == "concepts":
            return create_model(
                "ConceptBatchOutput",
                concepts=(
                    List[Concept],
                    Field(max_length=self._concept_extraction_max_concepts_per_batch),
                ),
            )
        if kind == "relations":
            return create_model(
                "RelationGroupOutput",
                relations=(
                    List[Relation],
                    Field(max_length=self._concept_relation_max_per_call),
                ),
            )
        if kind != "combined":
            raise ValueError(f"unknown extraction output model kind: {kind!r}")
        return create_model(
            "ExtractionResult",
            concepts=(List[Concept], ...),
            relations=(List[Relation], ...),
        )

    def _resolve_concept_entity_type(self, type_str: str | None) -> Tuple[str, EntityType]:
        """Resolve an LLM-provided concept type against the settings whitelist.

        Returns (node_type, enum_for_hashing). node_type is uppercased.
        A1: unknown/absent/unmapped types fall back to ('CONCEPT', EntityType.CONCEPT).
        A whitelisted type that is a real EntityType enum member uses that enum;
        a custom type not in the enum hashes with EntityType.CONCEPT (shared
        name-space dedup preserved) while storing the custom node_type string.
        """
        if type_str:
            t = type_str.strip().upper()
            if t in self._concept_definitions:
                try:
                    enum = EntityType[t]
                except KeyError:
                    enum = EntityType.CONCEPT
                return t, enum
        return "CONCEPT", EntityType.CONCEPT

    @tenant_write_locked("_store_concept_relations")
    async def _store_concept_relations(
        self,
        tenant_id: str,
        relations: Dict[str, list],
        source: str | None = None,
        document_ids: List[str] | None = None,
        concept_gen: str | None = None,
    ) -> None:
        concepts = relations.get("concepts", [])
        rels = relations.get("relations", [])
        if not concepts and not rels:
            return

        source_files = [source] if source else None

        # Index concepts by their normalized text (the ``_norm`` keys the
        # parser stored) so relations can resolve origin/destination node
        # text + type from the concept list. Fall back to casefolded text
        # when ``_norm`` is missing.
        concept_index: Dict[str, Dict[str, Any]] = {}
        for c in concepts:
            key = c.get("_norm")
            if not key and c.get("text"):
                key = c["text"].casefold()
            if key:
                concept_index[key] = c

        # Identity-first endpoint write: resolve the endpoint by its id first
        # (never create a second node, never SET a taken id). Only when NO node
        # holds the id do we fall back to a name-keyed MERGE + guarded SET id
        # within the same statement (atomic check-then-act). Ownership rule:
        # only nodes CREATED by this write get concept_gen-tagged; adopted
        # nodes stay NER-owned/untagged. A concept node found again (it holds
        # a concept_gen) takes the generation being written, like its edges:
        # otherwise the flip to that generation would deactivate it and the GC
        # delete it, losing every concept both generations found. `types` accumulates (primary type
        # first-wins + dedup union list); `metadata` carries the pre-merged
        # contribution. `name` is stored fully normalized.
        endpoint_query = """
        OPTIONAL MATCH (n:Entity {id: $eid, tenant_id: $tenant_id})
        FOREACH (_ IN CASE WHEN n IS NULL THEN [1] ELSE [] END |
            MERGE (z:Entity {tenant_id: $tenant_id, name: $name})
            ON CREATE SET
                z.id = $eid,
                z.concept_gen = CASE WHEN $gen IS NOT NULL THEN $gen END
            ON MATCH SET
                z.id = $eid
        )
        WITH 1 AS _keep
        MATCH (e:Entity {id: $eid, tenant_id: $tenant_id})
        SET e.concept_gen = CASE WHEN $gen IS NOT NULL AND e.concept_gen IS NOT NULL THEN $gen ELSE e.concept_gen END
        SET e.concept_gen_active = CASE WHEN $gen IS NOT NULL AND e.concept_gen = $gen THEN null ELSE e.concept_gen_active END
        SET e.name = $name
        SET e.type = coalesce(e.type, $type)
        SET e.types = CASE
            WHEN e.types IS NULL THEN [$type]
            WHEN $type IN e.types THEN e.types
            ELSE e.types + $type
        END
        SET e.tracked_by_provenance = true
        SET e.metadata = $metadata
        """

        async with self._get_session() as session:
            # Concepts first: identity-first endpoint resolution so a concept
            # whose normalized name matches an existing Entity node (e.g. a
            # spaCy NER node) resolves to THAT node — never duplicates it.
            concept_writers = []
            for c in concepts:
                ctext = c.get("text")
                if not ctext:
                    continue
                ctype, c_enum = self._resolve_concept_entity_type(c.get("type"))
                c_name = _normalize_entity_name(ctext)
                c_id = EntityExtractor.get_entity_hash(c_name, c_enum, tenant_id)

                async def _write_concept(tx, c_id=c_id, c_name=c_name, ctype=ctype):
                    md_result = await tx.run(
                        "OPTIONAL MATCH (n:Entity {id: $eid, tenant_id: $tenant_id}) "
                        "RETURN n.metadata AS md",
                        eid=c_id,
                        tenant_id=tenant_id,
                    )
                    md_record = await md_result.single()
                    metadata = json.dumps(_merge_entity_metadata(
                        md_record["md"] if md_record else None,
                        {"source_documents": document_ids or [], "confidence": 0.0},
                    ))
                    await tx.run(
                        endpoint_query,
                        eid=c_id,
                        tenant_id=tenant_id,
                        name=c_name,
                        type=ctype,
                        gen=concept_gen,
                        metadata=metadata,
                    )

                concept_writers.append((c_name, _write_concept))

            # One transaction per batch of at most CONCEPT_WRITE_BATCH_SIZE
            # concepts (the per-item statements and metadata merge are unchanged).
            for start in range(0, len(concept_writers), CONCEPT_WRITE_BATCH_SIZE):
                batch = concept_writers[start:start + CONCEPT_WRITE_BATCH_SIZE]

                async def _write_concepts(tx, batch=batch):
                    for _c_name, writer in batch:
                        await writer(tx)

                await with_transient_retry(
                    lambda fn=_write_concepts: session.execute_write(fn),
                    operation=f"store {len(batch)} concept(s) for tenant {tenant_id}",
                )

            relation_writers = []
            for rel in rels:
                try:
                    # Resolve the origin/destination node text + type from the
                    # concepts index (via the parser's _norm keys); a relation
                    # endpoint that is not in the concepts list falls back to
                    # its raw text and the CONCEPT type (A1).
                    # Strict-path relations (model_dump output) carry no
                    # _norm_* keys, so fall back to the casefolded raw text to
                    # resolve endpoint types from the concepts index.
                    s_concept = concept_index.get(
                        rel.get("_norm_origin") or rel.get("origin", "").casefold()
                    ) or {}
                    t_concept = concept_index.get(
                        rel.get("_norm_destination") or rel.get("destination", "").casefold()
                    ) or {}
                    subject = s_concept.get("text") or rel.get("origin")
                    object_ = t_concept.get("text") or rel.get("destination")
                    rel_type = rel.get("type")
                    rel_text = rel.get("text") or ""

                    s_type, s_enum = self._resolve_concept_entity_type(s_concept.get("type"))
                    o_type, o_enum = self._resolve_concept_entity_type(t_concept.get("type"))

                    # Identity is the name-only hash over the FULLY normalized
                    # subject/object text — same normalization as the stored
                    # `name` — so concept endpoints converge on existing nodes
                    # (spaCy NER, tech-regex, other concepts).
                    subject_name = _normalize_entity_name(subject or "")
                    object_name = _normalize_entity_name(object_ or "")
                    if not subject_name or not object_name:
                        continue
                    subject_id = EntityExtractor.get_entity_hash(
                        subject_name, s_enum, tenant_id
                    )
                    object_id = EntityExtractor.get_entity_hash(
                        object_name, o_enum, tenant_id
                    )

                    async def _write_relation(
                        tx,
                        subject_id=subject_id,
                        object_id=object_id,
                        subject_name=subject_name,
                        s_type=s_type,
                        object_name=object_name,
                        o_type=o_type,
                        rel_type=rel_type,
                        rel_text=rel_text,
                    ):
                        md_result = await tx.run(
                            "OPTIONAL MATCH (s:Entity {id: $sid, tenant_id: $tenant_id}) "
                            "OPTIONAL MATCH (t:Entity {id: $tid, tenant_id: $tenant_id}) "
                            "RETURN s.metadata AS smd, t.metadata AS tmd",
                            sid=subject_id,
                            tid=object_id,
                            tenant_id=tenant_id,
                        )
                        md_record = await md_result.single()
                        s_metadata = json.dumps(_merge_entity_metadata(
                            md_record["smd"] if md_record else None,
                            {"source_documents": document_ids or [], "confidence": 0.0},
                        ))
                        t_metadata = json.dumps(_merge_entity_metadata(
                            md_record["tmd"] if md_record else None,
                            {"source_documents": document_ids or [], "confidence": 0.0},
                        ))
                        # Identity-first resolution for BOTH endpoints +
                        # RELATED_TO edge, all in ONE transaction: adopt the
                        # existing holder by id, fall back to a name-keyed MERGE
                        # with a guarded SET id, accumulate types + metadata on
                        # each resolved endpoint, and carry the relation edge.
                        await tx.run(
                            """
                            OPTIONAL MATCH (n_s:Entity {id: $subject_id, tenant_id: $tenant_id})
                            OPTIONAL MATCH (n_t:Entity {id: $object_id, tenant_id: $tenant_id})
                            FOREACH (_ IN CASE WHEN n_s IS NULL THEN [1] ELSE [] END |
                                MERGE (z_s:Entity {tenant_id: $tenant_id, name: $subject})
                                ON CREATE SET
                                    z_s.id = $subject_id,
                                    z_s.concept_gen = CASE WHEN $s_gen IS NOT NULL THEN $s_gen END
                                ON MATCH SET
                                    z_s.id = $subject_id
                            )
                            FOREACH (_ IN CASE WHEN n_t IS NULL THEN [1] ELSE [] END |
                                MERGE (z_t:Entity {tenant_id: $tenant_id, name: $object})
                                ON CREATE SET
                                    z_t.id = $object_id,
                                    z_t.concept_gen = CASE WHEN $t_gen IS NOT NULL THEN $t_gen END
                                ON MATCH SET
                                    z_t.id = $object_id
                            )
                            WITH 1 AS _keep
                            MATCH (s:Entity {id: $subject_id, tenant_id: $tenant_id})
                            MATCH (t:Entity {id: $object_id, tenant_id: $tenant_id})
                            SET s.concept_gen = CASE WHEN $s_gen IS NOT NULL AND s.concept_gen IS NOT NULL THEN $s_gen ELSE s.concept_gen END
                            SET s.concept_gen_active = CASE WHEN $s_gen IS NOT NULL AND s.concept_gen = $s_gen THEN null ELSE s.concept_gen_active END
                            SET t.concept_gen = CASE WHEN $t_gen IS NOT NULL AND t.concept_gen IS NOT NULL THEN $t_gen ELSE t.concept_gen END
                            SET t.concept_gen_active = CASE WHEN $t_gen IS NOT NULL AND t.concept_gen = $t_gen THEN null ELSE t.concept_gen_active END
                            SET s.name = $subject
                            SET s.type = CASE
                                WHEN $s_type IS NOT NULL THEN coalesce(s.type, $s_type)
                                ELSE s.type END
                            SET s.types = CASE
                                WHEN s.types IS NULL THEN [$s_type]
                                WHEN $s_type IN s.types THEN s.types
                                ELSE s.types + $s_type
                            END
                            SET s.tracked_by_provenance = true
                            SET s.metadata = $s_metadata
                            SET t.name = $object
                            SET t.type = CASE
                                WHEN $o_type IS NOT NULL THEN coalesce(t.type, $o_type)
                                ELSE t.type END
                            SET t.types = CASE
                                WHEN t.types IS NULL THEN [$o_type]
                                WHEN $o_type IN t.types THEN t.types
                                ELSE t.types + $o_type
                            END
                            SET t.tracked_by_provenance = true
                            SET t.metadata = $t_metadata
                            MERGE (s)-[r:RELATED_TO {type: $rel_type}]->(t)
                            SET r.concept_gen = CASE WHEN $r_gen IS NOT NULL THEN $r_gen ELSE r.concept_gen END
                            // Idempotent weight: re-running the graph phase for the
                            // same source+gen must not mutate the edge. The old
                            // `+ 0.5` accumulated on every re-run; the weight is
                            // write-only (never read by recall), so first-write
                            // behavior (1.0) is preserved and re-runs are no-ops.
                            SET r.weight = coalesce(r.weight, 1.0)
                            SET r.text = $rel_text
                            SET r.source_files = CASE
                                WHEN $source_files IS NULL THEN r.source_files
                                WHEN r.source_files IS NULL THEN $source_files
                                ELSE [x IN r.source_files WHERE NOT x IN $source_files] + $source_files
                            END
                            """,
                            tenant_id=tenant_id,
                            subject=subject_name,
                            subject_id=subject_id,
                            s_type=s_type,
                            s_gen=concept_gen,
                            s_metadata=s_metadata,
                            object=object_name,
                            object_id=object_id,
                            o_type=o_type,
                            t_gen=concept_gen,
                            t_metadata=t_metadata,
                            rel_type=rel_type,
                            rel_text=rel_text,
                            r_gen=concept_gen,
                            source_files=source_files,
                        )

                    async def _write_relation_with_provenance(
                        tx,
                        _write_relation=_write_relation,
                        subject_id=subject_id,
                        object_id=object_id,
                    ):
                        await _write_relation(tx)
                        # PROVENANCE edges from every producing document to both
                        # concept entities (concepts carry no MENTIONS edges, so
                        # the provenance is what makes them deletable). Resolves by
                        # the RESOLVED endpoint id, not the raw name, so the
                        # deletion cascade always lands on the surviving node.
                        if document_ids:
                            await tx.run(
                                """
                            UNWIND $doc_ids AS did
                            MATCH (d:Document {id: did, tenant_id: $tenant_id})
                            MATCH (s:Entity {id: $subject_id, tenant_id: $tenant_id})
                            MATCH (t:Entity {id: $object_id, tenant_id: $tenant_id})
                            MERGE (d)-[:PROVENANCE]->(s)
                            MERGE (d)-[:PROVENANCE]->(t)
                            """,
                                doc_ids=document_ids,
                                tenant_id=tenant_id,
                                subject_id=subject_id,
                                object_id=object_id,
                            )

                    relation_writers.append((rel, _write_relation_with_provenance))
                except Exception as e:
                    log.warning(
                        f"[GraphRAG] Failed to store relation "
                        f"'{rel.get('origin')} -[{rel.get('type')}]-> {rel.get('destination')}': {e}"
                    )
                    raise

            # One transaction per batch of at most CONCEPT_WRITE_BATCH_SIZE
            # relations (the counter resets after the concepts); the per-item
            # relation + provenance statements and metadata merge are unchanged.
            for start in range(0, len(relation_writers), CONCEPT_WRITE_BATCH_SIZE):
                batch = relation_writers[start:start + CONCEPT_WRITE_BATCH_SIZE]

                async def _write_relations(tx, batch=batch):
                    for rel, writer in batch:
                        try:
                            await writer(tx)
                        except Exception as e:
                            log.warning(
                                f"[GraphRAG] Failed to store relation "
                                f"'{rel.get('origin')} -[{rel.get('type')}]-> {rel.get('destination')}': {e}"
                            )
                            raise

                await with_transient_retry(
                    lambda fn=_write_relations: session.execute_write(fn),
                    operation="store concept relations",
                )


DEFAULT_CONCEPT_DEFINITIONS = """## Concept types (assign each extracted concept exactly one type)
DEFINITION: a term or idea formally defined in the text (e.g. "Overfitting")
ENTITY: a concrete object, actor, tool, technology, or organization (e.g. "Transformer architecture")
PROCESS: an action, method, procedure, or mechanism unfolding over steps or time (e.g. "Backpropagation")
PROPERTY_OR_METRIC: a measurable or qualitative attribute of another concept (e.g. "Model accuracy")
EXAMPLE_OR_CASE: a specific instance, dataset, experiment, or case study (e.g. "ImageNet dataset")
PRINCIPLE_OR_THEORY: a general rule, law, or theoretical framework (e.g. "Bayes' theorem")
CONTEXT_OR_ACTOR: historical, biographical, or institutional context (e.g. "Geoffrey Hinton")"""

DEFAULT_RELATION_DEFINITIONS = """## Relation types — Tier 1: pedagogical/navigational (search for and prioritize these first)
PREREQUISITE_FOR: learning dependency (e.g. Algebra PREREQUISITE_FOR Calculus)
BUILDS_UPON: conceptual foundation (e.g. OOP BUILDS_UPON procedural programming)
APPLIES_TO: practical application (e.g. Bayes theorem APPLIES_TO spam filtering)

## Relation types — Tier 2: descriptive/semantic
IS_A: specialisation / hierarchy (e.g. Python IS_A programming language)
PART_OF: composition / containment (e.g. CPU PART_OF computer)
EXAMPLE_OF: concrete instance (e.g. Django EXAMPLE_OF web framework)
CONTRASTS_WITH: comparative distinction (e.g. REST CONTRASTS_WITH GraphQL)
CAUSES: direct causal mechanism (e.g. Overfitting CAUSES poor generalization)
LEADS_TO: longer causal/consequential chain (e.g. Global warming LEADS_TO sea level rise)
EVIDENCE_FOR: supporting evidence (e.g. Study results EVIDENCE_FOR hypothesis)"""

CONCEPT_RELATIONS_EXTRACTION_TEMPLATE = """# Prompt main schema
You are a concept extraction system for educational content. Analyse the text below and extract meaningful concepts and conceptual relationships that would help a student navigate the material and understand its structure. When multiple relation types could apply to the same pair, prefer PREREQUISITE_FOR or BUILDS_UPON if a learning-order or foundational dependency is present.

{concept_definitions}

{relation_definitions}

For each concept, return a JSON object with:
- "text": short noun phrase, max 3 words
- "type": one of the defined concept types above

For each pair of related concepts, return a JSON object with:
- "origin": the source concept (short noun phrase, max 3 words)
- "type": one of the defined relation types above (Tier 1 or Tier 2)
- "destination": the target concept (short noun phrase, max 3 words)
- "text": a short sentence describing the relationship between the two concepts

Only extract concepts and relations that are explicitly stated or clearly implied in the text. Do not invent concepts absent from the text.
Return ONLY a valid JSON object with two arrays, "concepts" and "relations", and no additional text. If nothing matches return {"concepts": [], "relations": []}.

Text:
{text}"""

CONCEPT_BATCH_EXTRACTION_TEMPLATE = """# Concept batch extraction
You are a concept extraction system for educational content. Analyse the text of this batch and extract the meaningful concepts that would help a student navigate the material and understand its structure.

{concept_definitions}

{importance_guidance}

Extract at most {max_concepts} concepts from this batch. Return concepts ordered by descending importance (most important first); if more than {max_concepts} concepts are present, keep only the {max_concepts} most important ones.

Batch scope: {batch_scope}

Concepts already extracted from earlier batches:
{known_concepts}

Return ONLY NEW concepts that are not already in the known concepts list. When a concept matches an existing known concept, reuse its existing canonical name or synonym instead of creating a duplicate.

For each concept, return a JSON object with:
- "text": short noun phrase, max 3 words
- "type": one of the defined concept types above

Only extract concepts that are explicitly stated or clearly implied in the text. Do not invent concepts absent from the text.
Return ONLY a valid JSON object with one array, "concepts", and no additional text. If nothing matches return {"concepts": []}.

Text:
{text}"""

RELATION_GROUP_EXTRACTION_TEMPLATE = """# Relation group extraction
You are a concept relation extraction system for educational content. Analyse the text snippets below and extract meaningful conceptual relationships between the concepts in this group that would help a student navigate the material and understand its structure. When multiple relation types could apply to the same pair, prefer PREREQUISITE_FOR or BUILDS_UPON if a learning-order or foundational dependency is present.

{concept_definitions}

{relation_definitions}

{importance_guidance}

Extract at most {max_relations} relations for this group. Return relations ordered by descending importance (most important first); if more than {max_relations} relations are present, keep only the {max_relations} most important ones.

Group scope: {group_scope}

Concepts in this group (use these canonical names as relation endpoints):
{group_concepts}

Text snippets:
{text_snippets}

For each pair of related concepts, return a JSON object with:
- "origin": the source concept (short noun phrase, max 3 words)
- "type": one of the defined relation types above (Tier 1 or Tier 2)
- "destination": the target concept (short noun phrase, max 3 words)
- "text": a short sentence describing the relationship between the two concepts

Only extract relations that are explicitly stated or clearly implied in the text snippets. Do not invent relations absent from the text.
Return ONLY a valid JSON object with one array, "relations", and no additional text. If nothing matches return {"relations": []}."""

#: Known default combined extraction templates. A saved
#: ``concept_relations_prompt`` matching one of these (whitespace-normalized)
#: is treated as the default two-stage pipeline; any other prompt is a custom
#: one-stage prompt.
CONCEPT_RELATIONS_DEFAULT_TEMPLATES = (CONCEPT_RELATIONS_EXTRACTION_TEMPLATE,)


def _normalize_prompt_whitespace(prompt: str) -> str:
    """Collapse runs of whitespace so cosmetic edits do not change prompt detection."""
    return " ".join((prompt or "").split())


def _is_default_concept_relations_prompt(prompt: str | None) -> bool:
    """Whether ``prompt`` is empty or a known default combined extraction template."""
    if not prompt or not prompt.strip():
        return True
    normalized = _normalize_prompt_whitespace(prompt)
    return any(
        normalized == _normalize_prompt_whitespace(template)
        for template in CONCEPT_RELATIONS_DEFAULT_TEMPLATES
    )


def _concept_relations_prompt_mode(prompt: str | None) -> str:
    """Return ``"default"`` for empty/known default prompts, ``"custom"`` otherwise."""
    return "default" if _is_default_concept_relations_prompt(prompt) else "custom"


async def wipe_tenant_graph_data(agent_key: str) -> None:
    """Wipe a tenant's Neo4j graph data after a graphrag -> other switch (T24).

    Reconnects with the last-known GraphRAG connection config for the agent
    (captured in ``_connect``) and deletes the tenant's Document/Entity/
    relations via the existing per-tenant wipe path
    (``_drop_tenant_data_in_session``). Strictly tenant-scoped: every
    statement is filtered by ``tenant_id``, and a missing/unknown config
    aborts instead of guessing. Never called when the transfer failed (the
    hook gates on ``success``).
    """
    config = _last_graphrag_config.get(agent_key)
    if not config:
        log.warning(
            f"[GraphRAG] No recorded Neo4j config for agent '{agent_key}'; "
            "skipping old-store wipe (nothing to reconnect with)"
        )
        return
    handler = GraphRAGHandler(**config)
    handler.agent_id = agent_key
    # Tenant-scoped write lock around the whole wipe: serialises against any
    # concurrent writer of the same tenant (Lock ordering: taken AFTER the
    # source lock held by the caller, never before).
    async with acquire_tenant_write_lock(handler, agent_key, "wipe tenant graph data"):
        try:
            await handler._ensure_connected()
            async with handler._get_session() as session:
                await handler._drop_tenant_data_in_session(session)
        finally:
            await handler.close()


def parse_definitions(text: str) -> Dict[str, str]:
    definitions: Dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" not in stripped:
            log.warning(f"[GraphRAG] parse_definitions: skipping line without ':' separator: {line!r}")
            continue
        key, _, value = stripped.partition(":")
        definitions[key.strip().upper()] = value.strip()
    return definitions


# ── Concept-generation lifecycle Cypher (todos 10/13, concurrency lifecycle) ──
# Module-level constants so the QA harness can assert on the exact query text
# (tenant-scoping, gate semantics, GC guard) without a live Neo4j instance. The
# flip statements are all executed inside ONE managed write transaction.
CONCEPT_FLIP_GUARD_QUERY = """
MATCH (c:Collection {tenant_id: $tenant_id})
WHERE coalesce(c.concept_gen_active, null) = $expected_prev
RETURN c.concept_gen_active AS gen
LIMIT 1
"""
# expected_prev is None: match CONFLICTING (non-empty) markers — any row means
# a newer flip already occupied the marker, so the flip must abort. Absent
# marker / no Collection node -> no rows -> proceed (Metis M2, complement form).
CONCEPT_FLIP_GUARD_ABSENT_QUERY = """
MATCH (c:Collection {tenant_id: $tenant_id})
WHERE coalesce(c.concept_gen_active, '') <> ''
RETURN c.concept_gen_active AS gen
LIMIT 1
"""
CONCEPT_FLIP_NODES_QUERY = """
MATCH (e:Entity {tenant_id: $tenant_id})
WHERE e.concept_gen IS NOT NULL AND e.concept_gen <> $new_gen
SET e.concept_gen_active = false
"""
CONCEPT_FLIP_EDGES_QUERY = """
MATCH (:Entity {tenant_id: $tenant_id})-[r:RELATED_TO]->(:Entity {tenant_id: $tenant_id})
WHERE r.concept_gen IS NOT NULL AND r.concept_gen <> $new_gen
SET r.concept_gen_active = false
"""
CONCEPT_FLIP_MARKER_QUERY = """
MERGE (c:Collection {tenant_id: $tenant_id})
SET c.concept_gen_active = $new_gen
"""
# Visible concepts of a generation other than $gen (not deactivated by a flip), on nodes or on RELATED_TO edges.
STALE_VISIBLE_CONCEPTS_QUERY = """
CALL () {
  MATCH (e:Entity {tenant_id: $tenant_id})
  WHERE e.concept_gen IS NOT NULL AND e.concept_gen <> $gen AND coalesce(e.concept_gen_active, true)
  RETURN 1 AS hit LIMIT 1
  UNION
  MATCH (:Entity {tenant_id: $tenant_id})-[r:RELATED_TO]->(:Entity {tenant_id: $tenant_id})
  WHERE r.concept_gen IS NOT NULL AND r.concept_gen <> $gen AND coalesce(r.concept_gen_active, true)
  RETURN 1 AS hit LIMIT 1
}
RETURN hit LIMIT 1
"""
# Visible concepts of a generation other than $donor_gen on the donor documents/source: the donor's concepts are
# stale and must not be copied.
STALE_DONOR_CONCEPTS_QUERY = """
CALL () {
  MATCH (d:Document {tenant_id: $tenant_id})-[:PROVENANCE]->(e:Entity {tenant_id: $tenant_id})
  WHERE d.id IN $doc_ids AND e.concept_gen IS NOT NULL AND e.concept_gen <> $donor_gen
    AND coalesce(e.concept_gen_active, true)
  RETURN 1 AS hit LIMIT 1
  UNION
  MATCH (:Entity {tenant_id: $tenant_id})-[r:RELATED_TO]->(:Entity {tenant_id: $tenant_id})
  WHERE r.concept_gen IS NOT NULL AND r.concept_gen <> $donor_gen
    AND coalesce(r.concept_gen_active, true)
    AND $donor_key IN coalesce(r.source_files, [])
  RETURN 1 AS hit LIMIT 1
}
RETURN hit LIMIT 1
"""
CONCEPT_GC_STALE_QUERY = """
MATCH (e:Entity {tenant_id: $tenant_id})
WHERE e.concept_gen_active = false AND NOT (e)<-[:MENTIONS]-()
DETACH DELETE e
"""


class Neo4jGraphRAGConfig(VectorDatabaseSettings):
    # Neo4j connection
    neo4j_uri: str = Field(default="neo4j://localhost:7687", description="Neo4j URI")
    neo4j_user: str = Field(default="neo4j", description="Neo4j username")
    neo4j_password: str | None = Field(default=None, description="Neo4j password")
    neo4j_database: str = Field(default="neo4j", description="Neo4j database name")
    neo4j_kwargs: Dict = Field(default={}, description="Neo4j extra arguments, as a dictionary")

    # Vector indexes
    document_vector_index: str = Field(default="document_embeddings", description="Prefix for the per-agent document vector index")
    entity_vector_index: str = Field(default="entity_embeddings", description="Prefix for the per-agent entity vector index")
    vector_similarity_threshold: float = Field(default=0.7, description="Minimum similarity score for vector search")

    # Entity extraction
    enable_entity_extraction: bool = Field(default=True, description="Enable entity extraction with spaCy")
    enable_entity_embeddings: bool = Field(
        default=False,
        description="Enable vector embeddings for entities (increases storage)",
    )
    enable_entity_expansion: bool = Field(default=True, description="Enable entity expansion during retrieval")
    spacy_models: Dict[str, str] = Field(
        default={"en": "en_core_web_lg", "it": "it_core_news_lg"},
        description="spaCy model names for different languages (e.g. {'en': 'en_core_web_lg', 'de': 'de_core_news_lg'})",
    )
    extra_technology_patterns: List[str] | None = Field(
        default=[],
        description=(
            "Additional regex patterns for technology entity extraction. "
            "Useful for domain-specific keywords or non-English tech terms not "
            "covered by the built-in list (e.g. [r'\\b(MioFramework|AltroTool)\\b'])."
        ),
    )

    # Graph retrieval
    graph_retrieval_depth: int = Field(default=2, description="Max depth for graph traversal", ge=1, le=5)
    graph_decay_factor: float = Field(default=0.8, description="Score decay factor per hop", ge=0.5, le=1.0)

    enable_concept_relations: bool = Field(
        default=False,
        description="Extract conceptual relations (IS_A, PART_OF, EXAMPLE_OF, PREREQUISITE_FOR, etc.) using the configured LLM after document ingestion",
    )
    concept_relations_prompt: str = Field(
        default=CONCEPT_RELATIONS_EXTRACTION_TEMPLATE,
        description=(
            "Prompt template sent to the LLM to extract concept relations. "
            "The ingested document text is appended after the prompt. "
            "May contain {concept_definitions} and {relation_definitions} placeholders. "
            "Leave empty to use the built-in default."
        ),
    )
    concept_definitions: str = Field(
        default=DEFAULT_CONCEPT_DEFINITIONS,
        description=(
            "One 'TYPE: definition' per line. Each key becomes an admissible "
            "concept node type (Entity.type), uppercased; shown to the LLM via "
            "the {concept_definitions} placeholder."
        ),
    )
    relation_definitions: str = Field(
        default=DEFAULT_RELATION_DEFINITIONS,
        description=(
            "One 'TYPE: definition' per line. Each key becomes an admissible "
            "relation type (RELATED_TO.type), uppercased; interpolated into the "
            "prompt via the {relation_definitions} placeholder. Relation "
            "definitions may mention concept names in their example text."
        ),
    )
    # Batched concept/relation extraction (all material for the concept fingerprint)
    concept_extraction_batch_chars: int = Field(
        default=3000,
        description="Maximum characters of source text per concept-extraction batch",
        ge=200,
        le=100000,
    )
    concept_extraction_max_batches: int = Field(
        default=4,
        description="Maximum number of concept-extraction batches processed per source",
        ge=1,
        le=100,
    )
    concept_extraction_batch_overlap_chars: int = Field(
        default=0,
        description="Characters of overlap between consecutive concept-extraction batches",
        ge=0,
        le=100000,
    )
    concept_extraction_max_concepts_per_batch: int = Field(
        default=25,
        description="Maximum concepts kept per batch after importance ordering",
        ge=1,
        le=500,
    )
    concept_relation_max_per_call: int = Field(
        default=50,
        description="Maximum relations kept per relation-extraction call after importance ordering",
        ge=1,
        le=500,
    )
    concept_relation_group_concepts: int = Field(
        default=25,
        description="Concepts per relation-extraction group",
        ge=2,
        le=500,
    )
    concept_relation_group_overlap: int = Field(
        default=12,
        description="Overlap between consecutive relation-extraction groups (must be less than concept_relation_group_concepts)",
        ge=0,
        le=499,
    )
    concept_relation_max_calls: int = Field(
        default=20,
        description="Maximum relation-extraction calls per source",
        ge=1,
        le=500,
    )
    concept_extraction_max_output_tokens: int = Field(
        default=8192,
        description="Per-call max_tokens guard for concept/relation extraction",
        ge=256,
        le=131072,
    )
    concept_extraction_min_split_chars: int = Field(
        default=500,
        description="Minimum characters of a batch before recursive length-limit splitting stops",
        ge=50,
        le=100000,
    )
    concept_extraction_max_split_depth: int = Field(
        default=4,
        description="Maximum recursive split depth on provider length-limit errors",
        ge=0,
        le=10,
    )
    concept_relation_text_chars: int = Field(
        default=6000,
        description="Maximum characters of source text attached to a relation-extraction call",
        ge=200,
        le=100000,
    )
    concept_extraction_known_concepts_max: int = Field(
        default=200,
        description="Maximum known concepts passed to subsequent concept-extraction batches",
        ge=0,
        le=5000,
    )
    concept_extraction_progress_ttl_seconds: int = Field(
        default=604800,
        description="TTL of persisted per-batch extraction progress (seconds)",
        ge=60,
        le=2592000,
    )
    concept_importance_guidance: str = Field(
        default=DEFAULT_CONCEPT_IMPORTANCE_GUIDANCE,
        description=(
            "Importance criteria for concepts, interpolated into the batch prompt; "
            "must state what makes a concept important and require descending-importance order."
        ),
    )
    relation_importance_guidance: str = Field(
        default=DEFAULT_RELATION_IMPORTANCE_GUIDANCE,
        description=(
            "Importance criteria for relations, interpolated into the relation prompt; "
            "must state what makes a relation important and require descending-importance order."
        ),
    )
    enable_knowledge_graph: bool = Field(
        default=False,
        description=(
            "Display-only flag for the frontend; it does not gate backend "
            "concept writes or retrieval. Use enable_concept_relations to "
            "control LLM concept/relation extraction."
        ),
    )
    enable_student_knowledge_graph: bool = Field(
        default=False,
        description="Used only by the frontend visualisation; no backend extraction/retrieval gating.",
    )

    # Performance
    connection_pool_size: int = Field(default=50,description="Neo4j connection pool size")

    model_config = ConfigDict(
        json_schema_extra={
            "humanReadableName": "Neo4j GraphRAG Advanced",
            "description": "Advanced GraphRAG with entity extraction, knowledge graph, and native vector indexes",
            "link": "https://neo4j.com/docs/vector-indexes/",
        }
    )

    @model_validator(mode="after")
    def _validate_relation_group_overlap(self) -> "Neo4jGraphRAGConfig":
        if self.concept_relation_group_overlap >= self.concept_relation_group_concepts:
            raise ValueError(
                "concept_relation_group_overlap must be less than concept_relation_group_concepts"
            )
        return self

    @classmethod
    def parse_config(cls, config: Dict[str, Any]) -> Dict[str, Any]:
        # Merge stored config with model defaults so new fields appear in
        # existing saved configs.
        config = super().parse_config(config)
        return cls(**config).model_dump()

    @classmethod
    def pyclass(cls) -> Type[GraphRAGHandler]:
        return GraphRAGHandler
