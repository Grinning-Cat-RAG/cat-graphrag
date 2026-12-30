# Neo4j GraphRAG Advanced for Grinning Cat

Bring graph-aware memory retrieval to your Grinning Cat instance.

**Neo4j GraphRAG Advanced** is a plugin that replaces the standard vector-only memory layer with a hybrid GraphRAG pipeline powered by **Neo4j** and **spaCy**. It stores memories as documents, extracts entities and relations into a knowledge graph, and combines **vector similarity**, **direct entity matches**, and **graph expansion** to retrieve more relevant context.

If your Cat needs to remember not only *similar text* but also *who*, *what*, *where*, and *how things are connected*, this plugin is built for that.

---

## Why this plugin exists

Traditional vector search is great at semantic similarity, but it can miss documents that are topically relevant when the same concept is expressed with different wording.

This plugin improves recall by adding a graph layer on top of embeddings:

- documents are stored in Neo4j
- entities are extracted from each memory
- relationships are created between entities
- retrieval combines semantic search with graph-aware expansion

The result is a memory system that can better answer queries involving:

- people, organizations, products, dates, and locations
- technical stacks and domain keywords
- connections between concepts across multiple memories
- multi-hop knowledge that would be hard to recover with vectors alone

---

## What it does

### Core features

- **Native Neo4j vector search** for document embeddings
- **Entity extraction with spaCy** during ingestion
- **Technology keyword detection** with regex patterns for tools and frameworks
- **Knowledge graph construction** with `Entity`, `Document`, and `Collection` nodes
- **Semantic relationship extraction** between entities
- **Hybrid recall pipeline**:
  - direct entity match from the user query
  - related-entity graph traversal
  - vector similarity search
  - score merging and reranking
- **Collection-aware storage** for Grinning Cat memories
- **Tenant isolation** using the Cat agent identifier
- **Cross-document entity reuse** so knowledge persists across multiple memories

### Retrieval strategy at a glance

When Grinning Cat searches memory, the plugin can:

1. capture the raw user message before recall starts
2. extract entities from the query
3. find documents that directly mention those entities
4. traverse related entities in the graph up to a configurable depth
5. run standard vector search in parallel
6. merge and rerank all candidates into a final result list

This makes retrieval both **semantic** and **topically grounded**.

---

## How it integrates with Grinning Cat

This repository is a plugin for **Grinning Cat** and depends on the `base_plugin` package.

At runtime it provides:

- a custom vector database handler: `GraphRAGHandler`
- a settings model: `Neo4jGraphRAGConfig`, registered through `factory_allowed_vector_databases`
- ingestion hooks: embedder injection and chunk ordering (`before_rabbithole_stores_documents`), and the two graph phases added to the core's ingestion (`rabbithole_ingestion_phases`, see below)
- a query hook that captures the raw user message before memory recall
- maintenance hooks: provenance reconciliation of a newly created agent, and old-store cleanup on vector-memory switch (`after_vector_memory_transfer_on_agent`)

The query hook is important: it allows the retrieval stage to extract entities from the actual query text, instead of relying only on whatever vector search returns.

---

## Architecture overview

### Ingestion

When a memory is added:

1. the document is saved in Neo4j with its embedding
2. the document is linked to a collection
3. entity extraction runs during the graph phases (page by page, bounded sub-batches)
4. the graph phases join it: extracted entities are deduplicated and merged across documents
5. `MENTIONS` edges are created from documents to entities
6. `RELATED_TO`-style edges are created between entities
7. `SIMILAR_TO` document relationships are generated from vector similarity

### Retrieval

The recall pipeline combines three signals:

- **Direct entity recall**: documents mentioning the same entities found in the query
- **Related entity recall**: documents linked through entity relationships in the graph
- **Vector recall**: standard semantic nearest-neighbor search on document embeddings

Results found by both graph and vector phases receive a boost during reranking.

---

## Graph phases of the ingestion

The core RabbitHole ingests every source through recorded **phases** (`parsing_chunking`, then `embedding`, plus the phases of the plugins), keeps a diary of each one per source, resumes an ingestion interrupted by a crash and runs a phase again when its settings change (see the `Ingestion` section of the Grinning Cat README). Where the vector memory of the agent is GraphRAG, this plugin adds **two** phases through the `rabbithole_ingestion_phases` hook (`phases.py`):

| Phase | Runs after | Does | Tag (what makes it run again) |
|---|---|---|---|
| **`graph_spacy_extraction`** | `embedding` | purges the spaCy graph the source contributed (the LLM concepts are left untouched), then writes its spaCy NER + entity linking graph over the source's real text only (blank, image and catalogue-card points are skipped) page by page (bounded extraction sub-batches, batched writes) and recreates its similarity edges | spaCy models, `enable_entity_extraction`, `enable_concept_relations` |
| **`graph_llm_extraction`** | `graph_spacy_extraction` | extracts concepts and relations with the agent's LLM from the source's real text selected by the settings-driven budget (`concept_extraction_batch_chars × concept_extraction_max_batches`, two-pass paged selector, no vectors), planned into deterministic batches: default two-stage concepts per batch (known-concept feedback, importance ordering/caps) then relations over sliding groups of all global deduplicated concepts (importance ordering/caps), with per-call `max_tokens` guard, recursive length-limit split, per-batch adaptive timeout and persistent progress; custom prompts run one-stage per batch; writes the merged product once in batches of at most 200 items per transaction | parsed `concept_definitions`, parsed `relation_definitions`, whitespace-stripped `concept_relations_prompt`, agent LLM identity, `enable_concept_relations`, every batched-extraction setting (batch/group/cap/split/ranking numbers, importance guidance, progress TTL) and `batch_pipeline_version` |

How a source goes through them:

- **upload / re-upload**: the embedding phase stores the points; the spaCy phase streams the source's points page by page, extracts the real text in bounded sub-batches and writes the graph per page, then recreates its similarity edges. A re-upload replaces the points, and the spaCy phase replaces the graph: nothing of the previous content survives (a current point without its extraction makes the phase re-extract the page's chunks).
- **embedder change**: the core runs the embedding again on the kept chunks, then both graph phases. The handler adopts the current system embedder before the extraction starts, so entity embeddings never use a stale one.
- **settings change**: a change of the spaCy models or of a toggle moves the spaCy tag, and the core's automatic resume runs the phases again on every completed source (a source in error waits for a new upload or the maintenance, by the core's choice). The LLM phase tag and reuse key fold the parsed `concept_definitions`, parsed `relation_definitions`, whitespace-stripped `concept_relations_prompt`, the agent's LLM identity (`<config class name>:<model>`), `enable_concept_relations`, every batched-extraction setting (batch/group/cap/split/ranking numbers, importance guidance, progress TTL) and `batch_pipeline_version`, because each of them changes what the phase extracts; changing one re-runs the LLM phase on the affected sources. Saving definitions or prompt triggers the concept recompute hook with its atomic generation flip; a change of any other material setting (including the batched-extraction settings) moves the fingerprint, so the next recall or ingestion notices stale visible concepts and starts the same recompute. `refresh_technology_entities` owns the **technology patterns**, which are deliberately out of both tags so a per-source re-run does not repeat the same work, LLM calls included. `enable_concept_relations` is in the spaCy tag too: turning it off re-runs the spaCy phase, and the LLM phase after it purges the concepts it wrote before (it is then `skipped`), so the concepts are removed. Migration impact: existing phase tags, reuse keys and `concept_gen` tokens were computed without the batched-extraction material and `batch_pipeline_version` and are invalidated once; affected sources re-run the LLM phase and concepts are recomputed under the new fingerprint.
- **crash / restart**: the core resumes the source from the phase that was running; with no extraction task in memory, the spaCy phase re-extracts every stored chunk of real text page by page (blank, image and catalogue-card points are skipped; purge first, so the result is the same).
- **deletion**: each graph phase removes only its own product (`purge_source_graph_artifacts(..., phase=...)`: the spaCy phase the untagged nodes/edges, the LLM phase the concept-tagged ones); the documents go with the points of the source. The purge and the RELATED_TO provenance strip walk bounded candidate pages (`DELETE_BATCH_MAX_ITEMS` ids per query, no full id list in memory), resolving candidate entities before deleting their edges so shared entities survive until their last edge goes.
- **switch of the vector memory to GraphRAG**: the core records the transfer and keeps the agent in maintenance while it copies the points. The copy writes them outside any ingestion and leaves the rows of the sources alone (a changed row would be embedded again by the core); once the copy is done, `after_vector_memory_transfer_on_agent` makes the graph phases of every source due (failed ones included), except for the sources the core has just embedded again with their graph (in flight or updated during the transfer); the core's automatic resume builds them once the transfer ends (across the pods, surviving a restart; not with `CAT_INGESTION_RESUME_INTERVAL_SECONDS<=0`). A failed or interrupted copy is left to the core (every source is embedded again by the automatic resume, graph included); switching away from GraphRAG wipes the agent's graph.

Outcomes: `done` (the spaCy phase reports `processed` = entities + relations, or an `empty-extraction` warning when the content has none), `skipped` (the LLM phase with `enable_concept_relations` off), `not_ready` for a transient LLM outcome (retried by the core within the phase's 3600 s budget, overridable with `CAT_INGESTION_LLM_PHASE_NOT_READY_BUDGET_SECONDS`), `error` otherwise — including a source without stored points, which the embedding phase always writes before. A failed spaCy phase fails the LLM phase after it (the core marks the dependents of a failed phase). The LLM phase persists per-batch progress outside Neo4j (core `cat.db.crud` JSON helpers, keyed by agent, collection, chat, source, content hash, concept fingerprint and batch-plan hash, TTL `concept_extraction_progress_ttl_seconds`, default 7 days; in-memory fallback with a warning when Redis is unavailable): a retry skips completed batches/groups and restores the merged partial product, an interrupted split batch restarts its split tree from the root, and progress is cleared on `done`, terminal `error` or a generation/fingerprint change. Budget exhaustion returns `error` while retaining progress so the next rerun resumes. `recompute_concept_relations` returns `True` when disabled or every source completed `done` and `False` when any source returned a non-done outcome (the error is logged and the remaining sources are still processed); the caller flips the concept generation only on `True`, leaving a failed recompute to the job retry/forget path.

**Content reuse**: both graph phases implement `reuse_key`/`copy`. The key folds the upstream parsing/embedding reuse keys (and the spaCy key for the concept phase) plus the phase settings, never the source name, so two sources with identical bytes and settings share it, even across agents. For the LLM phase the settings are the same canonical material as the concept fingerprint: parsed `concept_definitions` and `relation_definitions`, whitespace-stripped `concept_relations_prompt`, the agent's LLM identity, `enable_concept_relations`, every batched-extraction setting (batch/group/cap/split/ranking numbers, importance guidance, progress TTL) and `batch_pipeline_version`. `copy` clones the donor source's graph (Document/Entity nodes, MENTIONS/RELATED_TO/SIMILAR_TO edges and versioned embeddings/index state) for the new source without calling the LLM. The clone writes are split into sequential transactions of at most `GRAPH_WRITE_BATCH_MAX_ITEMS` items per slice (entities, mentions, provenance, relations and similar edges independently); a mid-clone failure propagates and a retry converges on the same graph because every MERGE is idempotent. A donor of another agent is read through that agent's tenant-scoped GraphRAG handler (read-only, outside its write lock), while all writes go through the source tenant's handler with every agent-dependent identifier (entity ids, mentions, provenance, relation endpoints, `source_documents`, `source_files`, `SIMILAR_TO` endpoints) remapped to the source tenant. A donor whose graph no longer matches the content hash raises `ReuseStale`, so the phase processes; the spaCy phase also raises `ReuseStale` when the donor's spaCy phase settings differ, and the LLM phase when the donor's active concept generation differs from the source's concept fingerprint. The LLM clone validates the donor's active generation and visible concepts, tags copied concept nodes/edges with the source's `concept_gen` (never the donor's), clears `concept_gen_active` to `null` like `_store_concept_relations`, and falls back to processing when the source tenant's `concept_gen_active` marker does not match the source fingerprint. Accepted limitation: technology entities copied from a donor follow the donor's technology patterns; saving the source's patterns refreshes them through `refresh_technology_entities`. A concurrent worker holding the in-flight claim stops the phase as `busy`; the source stays in flight and the automatic resume retries it later, copying the donor once it exists.

**Sources are scoped by name AND chat**: a file with the same name in the knowledge base and in a chat are two sources. The points read by the phases, their pending tasks and the purge are limited to the collection (declarative / episodic) and the chat of the source. The `source_files` provenance of the `RELATED_TO` relations is scoped too: the name for a knowledge base file, `chat:<chat_id>:<name>` for a chat file. Every deletion strips only its own scope: a source deleted, a chat destroyed (all its keys), a whole collection deleted (the knowledge base keys, or all the chat keys). Relations written by an earlier version for a chat file carry the name alone, as if they came from the knowledge base: on upgrade, run `--graph` (maintenance CLI) on the agents with files uploaded in chats, which rebuilds them scoped. Deleting another collection (e.g. `procedural`, at every plugin toggle) strips no provenance.

### Graph diagnostics

Each graph phase diagnoses the artifacts it produces through its `diagnose` method, called by the core's read-only doctor mode. `GraphSpacyPhase.diagnose` owns the shared graph checks plus its own `graph.empty_extraction`; `GraphConceptPhase.diagnose` owns only its own `graph.empty_extraction` and `graph.relation_dangling`, so the shared checks are never reported twice.

Finding codes:

- `graph.empty_extraction` — the phase's diary carries an `empty-extraction` warning
- `graph.document_missing` — a chunk point has no `Document` node
- `graph.document_embedding_missing` — a `Document` lacks the current-generation embedding
- `graph.entity_embedding_missing` — an `Entity` lacks the current-generation embedding
- `graph.mentions_dangling` — a `MENTIONS` edge crosses the tenant boundary
- `graph.duplicate_entities` — more than one `Entity` shares the same `toLower(trim(name))` in the tenant
- `graph.orphan_entity` — an `Entity` has no incoming `MENTIONS` in the tenant
- `graph.relation_dangling` — a `RELATED_TO` or `SIMILAR_TO` edge crosses the tenant boundary
- `graph.index_missing` — the document or entity vector index is absent
- `graph.index_dim_mismatch` — an index dimension differs from the embedder size
- `graph.epoch_mismatch` — the stored `Epoch` generation differs from the handler generation
- `graph.collection_missing` — the `Collection` node or a `BELONGS_TO` edge is absent
- `graph.document_count_mismatch` — the `Document` count differs from the chunk points

Diagnostics are read-only: they never write to Neo4j and never create the `Epoch`. The generation probe `_peek_generation` runs a `MATCH`-only query (no `MERGE`, `SET` or `CREATE`) and returns `"v1"` when no `Epoch` node exists. Tenant-wide checks (duplicate/orphan entities, vector indexes, Collection presence, generation) are computed once per agent/collection/generation by `diagnose_agent_context` and cached for a short TTL; the phases pass that context to `diagnose_source`, so a doctor run over N sources runs those Cypher queries once instead of N times, and a generation change invalidates the cache. The per-source result is also reused by the two graph phases for the same source (short TTL, `refresh=True` bypasses it), and the entity-embedding check starts from the indexed `Collection` when all source Documents are linked. Tenant-wide findings are emitted once per agent/run rather than repeated for every source. The `graph.duplicate_entities` and `graph.orphan_entity` checks are tenant-wide: they count across the whole tenant, not only the diagnosed source. These codes are the `graph.*` family of the extended doctor catalog (v1.1); the point read is bounded by `CAT_DOCTOR_MAX_POINTS` (default 5000).

### Concept and relation extraction (agent-level LLM)

The LLM phase extracts `concept` nodes and typed `RELATED_TO` relations using the **agent's own LLM** (`cat.llm`, resolved per agent from that agent's saved `llm` configuration) — it is **not** a system-level service, so two agents can use different models and prompts.

The core per-agent settings are:

- **`concept_definitions`** — one `TYPE: definition` per line; each key becomes an admissible concept type (uppercased) and is interpolated into `{concept_definitions}`.
- **`relation_definitions`** — one `TYPE: definition` per line; each key becomes an admissible relation type and is interpolated into `{relation_definitions}`.
- **`concept_relations_prompt`** — the prompt template. Empty or a known default template selects the default two-stage pipeline; any other prompt is a custom prompt and runs one-stage per batch (see below).

**Default two-stage pipeline.** The source's usable text is planned into deterministic batches (`concept_extraction_batch_chars` per batch, at most `concept_extraction_max_batches`, optional `concept_extraction_batch_overlap_chars`; the selector budget is `batch_chars × max_batches`, default 3,000 × 4 = 12,000 chars, and a capped source logs a warning). Stage 1 extracts concepts per batch with the concepts-only prompt and capped `ConceptBatchOutput` model: each batch receives the compact known-concept list (`name (TYPE)`, importance order, capped at `concept_extraction_known_concepts_max`) from earlier batches and is asked for only new concepts, reusing canonical names/synonyms; the prompt carries `concept_importance_guidance` and requires descending-importance order; returned concepts are truncated to the top `concept_extraction_max_concepts_per_batch` (warning on truncation) and merged globally by the store's normalized identity (`_normalize_entity_name`), resolving types and keeping the longest definition and provenance. Stage 2 extracts relations over **all** global deduplicated concepts in importance order: deterministic sliding groups of `concept_relation_group_concepts` with `concept_relation_group_overlap` (default 25 with 12 overlap), at most `concept_relation_max_calls` calls per source; when the required groups exceed the cap, the top-importance groups run and a warning reports the selected/total groups and uncovered concept count. Each group call gets the group's canonical concepts, bounded relevant batch text snippets (up to `concept_relation_text_chars`, default 6,000), `relation_importance_guidance`, the relation definitions and the capped `RelationGroupOutput` model (`concept_relation_max_per_call`, default 50, descending importance); relations are merged/deduplicated by normalized `(origin, destination, type)`, endpoints are resolved to global concepts and unknown endpoints are dropped before the single `_store_concept_relations` call (no fallback `CONCEPT` node).

**Output bounds and provider limits.** Every structured call carries a per-call `max_tokens` guard from `concept_extraction_max_output_tokens` (default 8,192); a provider that rejects the guard is retried once without it, and the agent's global LLM config is never mutated. Native and lenient parsing enforce the item caps after parsing, preserving importance order and logging a truncation warning. A provider length-limit error is detected before the lenient/`not_ready` branches and recursively splits the batch at point → paragraph → sentence → character boundaries, stopping at `concept_extraction_min_split_chars` (default 500) or `concept_extraction_max_split_depth` (default 4); a single chunk that still hits the limit becomes a truthful `error`, and a length limit never increments the timeout multiplier.

**Timeouts, progress and resume.** Each structured LLM call is bounded by a wall-clock deadline, `CAT_INGESTION_LLM_CALL_TIMEOUT_SECONDS` (default `180` seconds; invalid/non-positive values fall back to the default), and runs with streaming disabled (`stream=False`); when the LLM's base URL is OpenRouter, reasoning is also turned off through a `reasoning: {"enabled": false}` override in `extra_body` (other providers reject that field, so they never receive it). Both apply per call only — the agent's LLM config is never changed. Timeout escalation is per batch/group and independent: 1x → 2x → 4x only after a real timeout, persisted with the progress record; a stalled socket becomes `not_ready` and the phase's 3600 s not-ready budget (overridable with `CAT_INGESTION_LLM_PHASE_NOT_READY_BUDGET_SECONDS`) governs retries, then `error` naming the timeout, never an unbounded `processing` phase. Per-batch progress is persisted outside Neo4j for both the default two-stage and custom one-stage paths (core `cat.db.crud` JSON helpers, keyed by agent, collection, chat, source, content hash, concept fingerprint and batch-plan hash, TTL `concept_extraction_progress_ttl_seconds`, default 7 days; in-memory fallback with a warning when Redis is unavailable): a retry skips completed batches/groups and restores the merged partial product, an interrupted split batch restarts its split tree from the root, and progress is cleared on `done`, terminal `error` or a generation/fingerprint change. Budget exhaustion returns `error` while retaining progress so the next rerun resumes.

**Custom prompts.** Any `concept_relations_prompt` that is not empty and not a known default template runs one-stage per planned batch with the custom prompt and the unbounded `ExtractionResult` model, then merges the results with the same normalization and endpoint resolution. The custom prompt is not injected with item caps or importance guidance; the `max_tokens` guard, recursive length-limit split and dedup still apply. Custom batches also persist per-batch progress (completed batches are skipped on retry and the merged concepts/raw relations are restored) and use independent per-batch timeout/attempt state (1x → 2x → 4x only after a real timeout), like the default pipeline.

**Fingerprint and migration.** The fingerprint includes the **agent-level LLM identity** (`<config class name>:<model>`, resolved from the agent's `llm` category), the `enable_concept_relations` toggle, the parsed definitions, the whitespace-stripped prompt, every batched-extraction setting (batch/group/cap/split/ranking numbers, importance guidance, progress TTL) and `batch_pipeline_version`; `enable_student_knowledge_graph` and the display-only `enable_knowledge_graph` are deliberately excluded. `_concept_fingerprint` is SHA-256 over that canonical material (`concept_phase_settings`). When any material input changes, the fingerprint changes: the next ingestion tags its concepts with it, and saving the definitions or the prompt re-runs the extraction for the existing documents and flips the active generation; a change of any other material setting (including the batched-extraction settings) moves the fingerprint, so the next recall or ingestion notices stale visible concepts and starts the same recompute. A change of the agent's LLM fires no hook: before a recall or an ingestion the plugin checks, once per agent and fingerprint in each process, whether concepts of another generation are still visible (one tenant-scoped Neo4j read) and then starts the same recompute. An agent never recomputed, whose concepts are those of the current fingerprint, triggers nothing. The recompute runs in background on an agent of its own (the end of the request that noticed the change does not stop it) and holds a Redis lock per agent and generation (2 h, expiring on its own if the pod dies): two pods noticing the same change pay the LLM pass once, and the pod finding the lock taken checks again after 10 minutes. A recompute that fails, is cancelled or finds the agent gone is checked again at the next recall. `recompute_concept_relations` returns `True` when disabled or every source completed `done` and `False` when any source returned a non-done outcome (the error is logged and the remaining sources are still processed); the caller flips the concept generation only on `True`, so a failed recompute leaves the generation unflipped and the job retry/forget path retries it later. A concept the recompute finds again takes the new generation as soon as it is found (like its relations), so the flip keeps it visible and the cleanup keeps it; between that moment and the flip it is hidden, as its relations already were. Migration impact: existing phase tags, reuse keys and `concept_gen` tokens were computed without the batched-extraction material and `batch_pipeline_version` and are invalidated once; affected sources re-run the LLM phase and concepts are recomputed under the new fingerprint.

Writes are **generation-versioned**: every concept node/edge is tagged with the fingerprint as its `concept_gen`, the tenant's active generation is persisted on its `Collection` node (`concept_gen_active`), and superseded generations are hidden by the retrieval gate and garbage-collected. The stale-concept GC only deletes nodes marked inactive **and** with no remaining `MENTIONS` edge, so shared spaCy-owned entities survive a generation flip.

Toggles and phase markers:

- The document-structure graph (`:SourceFile`, `[:PART_OF]`, `[:NEXT]`, `[:HAS_SUMMARY]`) is **always built**. There is one `:SourceFile` per source, keyed like the provenance (the name for a knowledge base file, `chat:<chat_id>:<name>` for a chat file), so a file with the same name in the knowledge base and in a chat has two; a node written by an earlier version (unscoped) is swept once all its pieces are replaced (a new ingestion) or deleted.
- **`enable_concept_relations`** is the only switch for the LLM concept/relation phase; with it off, that phase is `skipped` and writes nothing. **`enable_knowledge_graph`** is display-only: the frontend UI uses it, but it does not gate any backend write or retrieval. **`enable_student_knowledge_graph`** is display-only as well. The spaCy phase independently honours `enable_entity_extraction`.
- The tags of the two phases are listed in the table of the graph phases above; the concept generation (`_concept_fingerprint`) is a separate token, tagging the concept writes.

### Shared Entity-node schema (internal contract)

Both phases write to the SAME `Entity` nodes, which is why the LLM phase is NOT extracted into a separate plugin. The contract is internal to this plugin:

- the spaCy phase (`_write_source_graph`) writes shared Entity nodes and `REMOVE`s the `concept_gen` / `concept_gen_active` tags from them;
- the LLM concept-relations step tags its own Entity nodes with `concept_gen`;
- the stale-concept GC (`_gc_stale_concept_nodes`) only deletes nodes marked `concept_gen_active = false` AND with no remaining `MENTIONS` edge — the `NOT (e)<-[:MENTIONS]-()` guard protects shared spaCy nodes, so an entity that spaCy picked up keeps its `MENTIONS` edge and is never deleted when the LLM generation flips.

Because the two phases coordinate on the same node schema, they must live in the same plugin.

### Configuration scope

Only two services are **system-level** in Cat; everything else is **per-agent**:

| Setting / service | Scope | Notes |
|---|---|---|
| `embedder` | **system** | embedding model / dimension |
| `llm` (agent LLM) | per-agent | used by concept/relation extraction |
| `chunker` | per-agent | |
| vector store (`Neo4jGraphRAGConfig` / `GraphRAGHandler`) | per-agent | |
| concept definitions / relation definitions / prompt / batched-extraction settings / `enable_concept_relations` / agent `llm` | per-agent | drive `_concept_fingerprint` |

## Requirements

Before using this plugin, make sure you have:

- a working **Grinning Cat** installation
- the `base_plugin` dependency available in your Cat environment
- a running **Neo4j** instance
- a Neo4j version with **vector index support** available
- the Python dependencies declared in `pyproject.toml`
- at least one installed **spaCy model**

### Python dependencies

From this repository:

```bash
uv sync
```

### Install a spaCy model

The default configuration uses `en_core_web_lg` for English and `it_core_news_lg` for Italian.

```bash
python -m spacy download en_core_web_lg
python -m spacy download it_core_news_lg
```

If the configured model is unavailable, the extractor attempts to fall back to `en_core_web_sm`.

Only standard statistical spaCy pipelines (e.g. `en_core_web_sm/lg`, `it_core_news_lg`) are supported; `*_trf` transformer pipelines are not supported and `spacy-transformers` is not a dependency.

All configured models are loaded by the extractor, so an agent using the default `spacy_models` requires `it_core_news_lg` in addition to `en_core_web_lg`. Because the model map is part of the spaCy phase tag and reuse key, existing spaCy phase tags and reuse keys computed with the previous English-only default are invalidated once and the spaCy phase re-runs on those agents.

---

## Installation

Add this plugin to your Grinning Cat plugins environment, then ensure the Python dependencies and spaCy model are installed.

A typical setup is carried out by using the [Admin UI](https://github.com/matteocacciola/grinning-cat-admin), or by
using the proper endpoint exposed by the Grinning Cat API.

---

## Configuration

The plugin exposes a `Neo4jGraphRAGConfig` settings model.

### Connection settings

| Setting          | Default                  | Description          |
|------------------|--------------------------|----------------------|
| `neo4j_uri`      | `neo4j://localhost:7687` | Neo4j connection URI |
| `neo4j_user`     | `neo4j`                  | Neo4j username       |
| `neo4j_password` | `None`                   | Neo4j password       |
| `neo4j_database` | `neo4j`                  | Neo4j database name  |

### Vector index settings

| Setting                       | Default               | Description                              |
|-------------------------------|-----------------------|------------------------------------------|
| `document_vector_index`       | `document_embeddings` | Prefix for the per-agent document vector index (`{prefix}_{tenant_token}_{gen}`) |
| `entity_vector_index`         | `entity_embeddings`   | Prefix for the per-agent entity vector index (`{prefix}_{tenant_token}_{gen}`) |
| `vector_similarity_threshold` | `0.7`                 | Minimum score for vector matches         |

### Per-agent versioned Neo4j schema

Each agent owns its Neo4j schema names, derived from its tenant id and current
generation token (`(:Epoch {tenant_id, generation})`):

- embedding properties: `embedding_{tenant_token}_{gen}` and
  `entity_embedding_{tenant_token}_{gen}`
- vector indexes: `{document_vector_index}_{tenant_token}_{gen}` and
  `{entity_vector_index}_{tenant_token}_{gen}`
- similarity relationship type: `SIMILAR_TO_{tenant_token}_{gen}` (keeps the
  `SIMILAR_TO_` prefix used by purge/wipe queries)

`tenant_token` is the first 16 hex characters of `sha256(tenant_id)`, so raw
agent ids are never inlined in Cypher. Two agents can run different embedder
models or dimensions on the same generation without dropping or reusing each
other's indexes or properties; index dimension repair (`initialize`, lazy
alignment) and generation GC only touch the calling agent's names.

There is **no data migration**: legacy global names (`embedding_{gen}`,
`document_embeddings_{gen}`, `entity_embeddings_{gen}`, and the unversioned
`embedding` / `document_embeddings` / `entity_embeddings`) remain untouched and
are ignored by the new reads/writes. Run a global reingest to populate the
per-agent names; old global names can be removed later by a separate one-time
cleanup once verification passes.

### Entity extraction settings

| Setting                     | Default          | Description                                         |
|-----------------------------|------------------|-----------------------------------------------------|
| `enable_entity_extraction`  | `True`           | Enables spaCy-based entity extraction               |
| `enable_entity_embeddings`  | `False`          | Enables entity embeddings and entity vector index   |
| `enable_entity_expansion`   | `True`           | Enables graph-aware expansion during recall         |
| `spacy_models`              | `{"en": "en_core_web_lg", "it": "it_core_news_lg"}` | spaCy model per language, used for extraction |
| `extra_technology_patterns` | `[]`             | Extra regex patterns for domain-specific tech terms |

### Graph retrieval settings

| Setting                 | Default | Description                   |
|-------------------------|---------|-------------------------------|
| `graph_retrieval_depth` | `2`     | Maximum graph traversal depth |
| `graph_decay_factor`    | `0.8`   | Score decay applied per hop   |

### Performance and maintenance

| Setting                 | Default | Description                     |
|-------------------------|---------|---------------------------------|
| `connection_pool_size`  | `50`    | Neo4j connection pool size      |
| `save_memory_snapshots` | `False` | Enables snapshot backup support |

### Graph building and LLM extraction

| Setting | Default | Description |
|---|---|---|
| `enable_knowledge_graph` | `False` | Display-only frontend flag; no backend extraction/retrieval gating |
| `enable_concept_relations` | `False` | Enables LLM concept/relation extraction (the only concept-write gate) |
| `concept_definitions` | built-in RITA defaults | Admissible concept types, one `TYPE: definition` per line |
| `relation_definitions` | built-in RITA defaults | Admissible relation types, one `TYPE: definition` per line |
| `concept_relations_prompt` | built-in template | Prompt sent to the agent LLM; empty or a known default template selects the default two-stage pipeline, any other prompt runs one-stage per batch with the document text appended |
| `enable_student_knowledge_graph` | `False` | Frontend-visualisation flag only; no backend extraction/retrieval gating |

### Batched concept/relation extraction settings

All numbers are per-agent settings and part of the concept fingerprint (with `batch_pipeline_version`, a code constant, not a setting).

| Setting | Default | Description |
|---|---|---|
| `concept_extraction_batch_chars` | `3000` | Maximum characters of source text per concept-extraction batch (200–100000) |
| `concept_extraction_max_batches` | `4` | Maximum number of concept-extraction batches processed per source (1–100); selector budget is `batch_chars × max_batches` |
| `concept_extraction_batch_overlap_chars` | `0` | Characters of overlap between consecutive concept-extraction batches (0–100000) |
| `concept_extraction_max_concepts_per_batch` | `25` | Maximum concepts kept per batch after importance ordering (1–500) |
| `concept_relation_max_per_call` | `50` | Maximum relations kept per relation-extraction call after importance ordering (1–500) |
| `concept_relation_group_concepts` | `25` | Concepts per relation-extraction group (2–500) |
| `concept_relation_group_overlap` | `12` | Overlap between consecutive relation-extraction groups; must be less than `concept_relation_group_concepts` (0–499) |
| `concept_relation_max_calls` | `20` | Maximum relation-extraction calls per source (1–500) |
| `concept_extraction_max_output_tokens` | `8192` | Per-call `max_tokens` guard for concept/relation extraction (256–131072) |
| `concept_extraction_min_split_chars` | `500` | Minimum characters of a batch before recursive length-limit splitting stops (50–100000) |
| `concept_extraction_max_split_depth` | `4` | Maximum recursive split depth on provider length-limit errors (0–10) |
| `concept_relation_text_chars` | `6000` | Maximum characters of source text attached to a relation-extraction call (200–100000) |
| `concept_extraction_known_concepts_max` | `200` | Maximum known concepts passed to subsequent concept-extraction batches (0–5000) |
| `concept_extraction_progress_ttl_seconds` | `604800` | TTL of persisted per-batch extraction progress in seconds (60–2592000) |
| `concept_importance_guidance` | built-in criteria | Importance criteria for concepts interpolated into the batch prompt; must state what makes a concept important and require descending-importance order |
| `relation_importance_guidance` | built-in criteria | Importance criteria for relations interpolated into the relation prompt; must state what makes a relation important and require descending-importance order |

---

## Custom technology patterns

Besides spaCy NER, the plugin also uses regex patterns to catch technology names that NER models often miss.

Built-in patterns already cover terms such as:

- Neo4j
- MongoDB
- PostgreSQL
- Docker
- Kubernetes
- Python
- TypeScript
- LangChain
- spaCy
- RAG / GraphRAG / LLM / GPT
- AWS / Azure / GCP

You can extend this list with `extra_technology_patterns`, for example:

```python
[
    r"\\b(MyFramework|MyTool|InternalPlatform)\\b",
    r"\\b(CatOps|KnowledgeMesh)\\b",
]
```

This is especially useful for:

- internal project names
- domain-specific technologies
- non-English technical vocabulary
- branded tools that spaCy may not recognize reliably

---

## Data model

The graph is centered around a few core concepts:

- **`Collection`**: a logical memory collection for a Cat tenant
- **`Document`**: a stored memory chunk with content, metadata, and embedding
- **`Entity`**: a normalized concept extracted from documents

Main relationships:

- **`BELONGS_TO`**: document → collection
- **`MENTIONS`**: document → entity
- **`RELATED_TO`**: entity ↔ entity semantic relation
- **`SIMILAR_TO`**: document ↔ document similarity relation
  (stored per agent as `SIMILAR_TO_{tenant_token}_{gen}`)

Entities are hashed using tenant ID, entity type, and normalized name so they can be reused across multiple documents.

---

## Entity and relation extraction

The extraction pipeline supports:

- standard spaCy named entities
- technology detection via regex
- entity deduplication by normalized name
- relation extraction from dependency parsing
- fallback relation inference from local text proximity
- optional co-occurrence links for small entity sets

Supported entity categories include:

- `PERSON`
- `ORGANIZATION`
- `TECHNOLOGY`
- `CONCEPT`
- `LOCATION`
- `DATE`
- `PRODUCT`
- `EVENT`
- `FINANCIAL`
- `UNKNOWN`

---

## Notes on collections and deletion

Collections are isolated by tenant and collection name.

When a collection is deleted:

- its collection node is removed
- its documents are deleted
- orphaned entities are pruned only if they are not mentioned anywhere else

This preserves shared knowledge across collections whenever entities are still referenced.

---

## Operational notes

### Embedding dimension must match

The plugin validates that the running embedder size matches the configured
Neo4j vector index dimensions of the agent's current generation.

Each agent's indexes and vector properties are per-agent (see "Per-agent
versioned Neo4j schema"); changing one agent's embedding model or dimension
only rebuilds that agent's new generation. Legacy global indexes are left
untouched and ignored.

### Neo4j is treated as a remote database

This handler is designed for a remote database backend and uses the Neo4j async driver.

### Graph work during ingestion and outside it

During an ingestion the `graph_spacy_extraction` phase streams the source's points page by page (finite page size, `CAT_INGESTION_POINT_BATCH_SIZE`), extracts the real text in bounded sub-batches (32 chunks) and writes the graph per page, then creates the similarity edges of the page's valid vectors; the embedding phase starts no per-chunk extraction or similarity task. The document-structure graph (`:SourceFile`, `[:PART_OF]`, `[:NEXT]`, `[:HAS_SUMMARY]`, …) is built once after the last embedding batch (the core calls the handler's optional `finalize_source_graph` after the stale points are deleted), not on every batch; writes outside an ingestion keep their per-call build. The `Document` row stores the caller's metadata without `source_chunks` (the full source element list, already summarized by `page_start`/`page_end` and kept in the chunks artifact), so a large source no longer duplicates its whole text on every chunk row. The `graph_llm_extraction` phase selects the source's real text with a two-pass paged selector (no vectors, no all-source content in memory) using the settings-driven budget (`concept_extraction_batch_chars × concept_extraction_max_batches`, default 12,000 chars), plans it into deterministic batches, runs the batched concept/relation pipeline (two-stage default or custom one-stage per batch, with per-call `max_tokens` guard, recursive length-limit split, per-batch adaptive timeout and persistent progress) and writes the merged concepts/relations once in batches of at most 200 items per transaction. The per-source purge and RELATED_TO provenance strip use bounded candidate loops (`DELETE_BATCH_MAX_ITEMS` ids per query, no full id list in memory), and the clone writes run in bounded sequential transactions (`GRAPH_WRITE_BATCH_MAX_ITEMS` items per slice). The tenant-wide settings-change operations stream too: `recompute_concept_relations` enumerates the tenant's sources per collection with the lightweight paged source listing and feeds each source's settings-budgeted prefix to the same batched LLM pipeline (returning `False` without flipping the generation when any source is non-done); `refresh_technology_entities` keyset-pages the tenant's documents (`CAT_INGESTION_POINT_BATCH_SIZE`) and reconciles one page per transaction, pruning orphans once at the end; `_reembed_tenant_impl` keyset-pages the documents, embeds slices of at most `CAT_INGESTION_EMBED_BATCH_SIZE` texts outside the tenant write lock and writes each slice under it; the old-generation GC and the tenant data drop run their bulk DELETE/REMOVE statements in batched server-side transactions (`IN TRANSACTIONS OF 5000 ROWS`). The maintenance CLI's source listing uses the lightweight paged source listing when the handler provides it (GraphRAG) and pages the points otherwise. The CPU-heavy steps of an ingestion (the spaCy analysis of a chunk, the embedding of its entities, the re-embedding of the tenant on a change of the embedder) run on the core's ingestion lane (`run_in_ingestion_executor`: `CAT_INGESTION_WORKERS` de-prioritized threads, `CAT_INGESTION_NICENESS`), never on the threads serving the chats (with the lane disabled, `CAT_INGESTION_WORKERS<=0`, they share the default executor, as the core's own parsing and embedding do); the analysis of a chat message and the one-off loading of a spaCy model stay off it. Points written outside an ingestion get their graph too, told apart by the source's state row: a source with a row (e.g. a cloned agent, whose rows are copied completed or in error, or a vector-database transfer) has its graph phases made due again at once and rerun through the core by a background worker of the plugin (if the pod dies first, the core's automatic resume rebuilds a completed one); a source without a row (e.g. a memory dump, `store_documents`, a point of the memory API, whose source is the user by default) is rebuilt whole by that worker, on an agent of its own, one source at a time and under the core's lock of the source (a burst of writes to one source is rebuilt once). That rebuild is best effort: with no state, a pod dying meanwhile loses it, and a later change of the spaCy or concept settings does not rebuild it. The procedures get no graph; a point without a source gets its similarity edges only (a background task).

---

## Limitations and practical considerations

A few things are worth knowing before production use:

- the plugin is optimized for **graph-aware recall**, not as a general-purpose graph management UI
- vector indexes must be compatible with the embedding dimension produced by your Cat embedder
- spaCy model quality strongly affects entity extraction quality
- relation extraction is heuristic by nature and may need tuning for specialized domains
- enabling entity embeddings increases storage usage
- large memory imports may queue many background graph rebuilds (one per source)
- the `save_dump` method is not implemented; Neo4j-native backup tools should be used instead
- hybrid collections are currently not supported

---

## Repository structure

| File | Purpose |
|---|---|
| `main.py` | Hook registration: query capture, embedder injection, graph phase registration, transfer cleanup, provenance reconciliation of a new agent, concept recompute on save and on an LLM change |
| `phases.py` | The two graph phases added to the core's ingestion (`graph_spacy_extraction`, `graph_llm_extraction`) |
| `graphrag_handler.py` | `GraphRAGHandler` core logic + `Neo4jGraphRAGConfig` settings model |
| `entity_extractor.py` | spaCy-based entity and relation extraction pipeline |
| `constants.py` | Entity mappings, regex technology patterns, relation verb map, default concept/relation definitions |
| `models.py` | Pydantic models for entities and extracted relations |
| `epoch.py` / `versioning.py` | Generation-token helpers and versioned read/write decorators |
| `plugin.json` | Plugin metadata for Grinning Cat |
| `pyproject.toml` | Python dependencies |
| `tests/` | Standalone, import-safe behavioral harnesses (run as scripts) |
| `scripts/` | `maintenance_agent.py` and `cleanup_null_vectors.py` utilities |

Structured LLM output (native `with_structured_output` when supported, JSON-schema fallback otherwise) is provided by the core helper `cat.services.structured_llm`, not by a plugin-local module.

### Maintenance CLI

`maintenance_agent.py` runs inside the Cat container, as a process of its own,
and drives the core's public ingestion API (`RabbitHole.reingest_source` /
`rerun_source`): every source goes through the same phase engine as an upload,
under the lock of the source, with its state updated. Scope is `--agent <id>`
(repeatable; an explicit id is the only way to target a protected/`__*__`
agent) or `--all` (protected agents always skipped). Ops are combinable and run
in this order:

| Op | What runs again |
|---|---|
| `--reingest` | every phase of every source, from the bytes kept for it |
| `--reembed` | the embedding of every source, on its stored chunks, and the phases depending on it (all invalidated together: if the CLI dies midway, the automatic resume still finds them to do) |
| `--resume-failed` | the failed phases of every source in error, with the phases depending on them (the completed ones are kept), as the core's `POST /ingestion/retry`; a source in error with phases still to do (e.g. left by a `--graph` that died) runs them; a source that failed before any phase (e.g. a download) is reported: it needs a new upload |
| `--graph` | GraphRAG agents: wipe of the tenant graph, then the graph phases of every source and the alignment of the concept generation marker; it runs whatever the concept toggle |

`--collection declarative` (default: the knowledge base) or `episodic` (the
sources uploaded in the chats) picks the sources; `--graph` always covers both,
since its wipe is tenant-wide. A source ingested before the ingestion states
existed (points in the vector memory, no state) has no stored chunks: `--reingest`,
`--reembed` and `--graph` reingest it, which gives it a state. A source whose
bytes were not kept (a file ingested without storing it) cannot be reingested:
it is reported `source-not-kept` (exit 1) and left untouched; under `--graph`
its graph is wiped like every other and cannot be rebuilt (its text and
vectors stay).

```bash
# Re-embed only (the stored chunks are reused) for one agent
docker exec cheshire_cat_core python /app/cat/plugins/cat_graphrag/scripts/maintenance_agent.py --agent <id> --reembed --yes

# Re-ingest from scratch for all agents
docker exec cheshire_cat_core python /app/cat/plugins/cat_graphrag/scripts/maintenance_agent.py --all --reingest --yes

# Run again ONLY the failed phases
docker exec cheshire_cat_core python /app/cat/plugins/cat_graphrag/scripts/maintenance_agent.py --agent <id> --resume-failed --yes

# Rebuild the GraphRAG graph
docker exec cheshire_cat_core python /app/cat/plugins/cat_graphrag/scripts/maintenance_agent.py --agent <id> --graph --yes

# Show the plan without touching anything (exits 2)
docker exec cheshire_cat_core python /app/cat/plugins/cat_graphrag/scripts/maintenance_agent.py --all --resume-failed --dry-run
```

Safety contract: `--dry-run` prints the plan (per agent and op the steps, and
the sources in error with their failed phases for `--resume-failed`) and exits
**2** with zero writes and without loading any agent; without `--yes` the same
plan is printed and the run aborts with **2**. Agents are processed one at a
time; a failing source never stops the others and a failing op never stops the
next one. The outcome of every op counts the sources completed, the ones deleted
meanwhile (`gone`) and the failures (with the failed phases and their reasons);
`--json` prints the plan, every op outcome and the final summary as one JSON
document per line.

`--verify` (read-only) checks that every source of the collection is completed
with the current tag of every phase (nothing left for the automatic resume) and,
for a GraphRAG agent, that every Document has the embedding of the current
generation, that no entity is left without edges and that the visible concept
generation is the one of the current settings.

Exit codes: **0** = every op succeeded (and `--verify` passed), **1** = partial
failure (a source or an op failed, or a `--verify` check failed), **2** =
aborted (dry-run, missing `--yes`, unknown agent, or `--graph` without the
plugin deployed).

### Maintenance script coordination

While an agent is processed it is in maintenance
(`crud_ingestions.set_maintenance`, TTL 2h, refreshed before every source;
cleared in a `finally`, on success or failure): the automatic resume of the
server leaves the agent alone meanwhile. If the CLI process dies the marker
expires on its own, then the resume takes over what it left in flight.
`--graph` resets the graph entries of the diaries BEFORE its wipe: if it dies
or fails at any later point the sources are stale, and the resume runs their
graph phases again (sources without a state are not in the resume: run
`--graph` again). An ingestion of the server running on a source meanwhile is
waited for (the lock of the source). A save of the concept settings during
`--graph` flips the concept marker on its own: the CLI then does not bring the
older generation back and reports `concept-marker-conflict` (exit 1).

---

## Best fit use cases

This plugin is especially useful when your Grinning Cat needs to work with:

- technical documentation
- project knowledge bases
- product or team memory
- entity-rich conversations
- domain knowledge with many cross-references
- retrieval tasks where graph structure matters as much as semantics

---

## Author

Created by **Matteo Cacciola**.

Plugin metadata name: **Neo4j GraphRAG Advanced**

---

## Known Limitations

### Technology pattern list is English-centric

The built-in `TECHNOLOGY_PATTERNS` list targets English proper nouns (framework names, cloud providers, programming
languages). It will miss technology terms written in other scripts or domain-specific jargon outside the list.

Two mitigations are available:

- **Use a multilingual spaCy model** — models such as `xx_ent_wiki_sm` cover named entities across many languages.
  The NER component is language-agnostic; only the regex patterns are English-centric.
  Set `spacy_models` in the plugin configuration to switch model.
- **Extend the regex list** — use `extra_technology_patterns` to add domain-specific or non-English terms at
  configuration time.

For knowledge bases in languages other than English, combining a multilingual model with a curated
`extra_technology_patterns` list gives the best coverage.


---

## Final note

If your Grinning Cat should reason over memories like a connected knowledge space instead of a flat vector pile, this
plugin gives it sharper recall, richer context, and a more structured memory backbone.
