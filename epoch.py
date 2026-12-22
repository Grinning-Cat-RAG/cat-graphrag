"""Epoch generation helpers for the versioned schema (todo 11, P4).

Import-safe: no side effects at import time (the Cat plugin loader imports
every ``.py`` in the plugin folder).

A single ``(:Epoch {tenant_id, generation})`` node per tenant holds the
current generation token (e.g. ``"v1"``, ``"v2"``). All versioned schema
names derive from it and are scoped per agent with a deterministic token:

- embedding property: ``embedding_{token}_{gen}``
- vector index: ``{document_vector_index}_{token}_{gen}``
- relation: ``SIMILAR_TO_{token}_{gen}``

The token is ``sha256(tenant_id)`` truncated to 16 hex characters, so names are
safe to inline in Cypher and never contain raw agent identifiers. Committed
legacy global names (``embedding_{gen}``, ``document_embeddings_{gen}``,
``entity_embeddings_{gen}`` and the unversioned ones) are left untouched and
ignored by the per-agent schema.

Queries are compiled once per (tenant token, generation) into version-suffixed
Cypher strings (the versioned names are INLINED, never passed as params) and
cached in ``{query_key: {"{token}:{gen}": compiled_cypher}}``; they are
re-written only when the generation or tenant scope changes. No transactions
are used anywhere in these paths.
"""

import hashlib
import re
from typing import Any, Dict, Optional, cast, LiteralString


_GENERATION_TOKEN_RE = re.compile(r"^[A-Za-z0-9_]+$")


def _tenant_token(tenant_id: str) -> str:
    """Deterministic Cypher-safe token for a tenant id."""
    if not isinstance(tenant_id, str) or not tenant_id:
        raise ValueError("tenant_id must be a non-empty string")
    return hashlib.sha256(tenant_id.encode("utf-8")).hexdigest()[:16]


def _validated_generation(gen: str) -> str:
    """Validate the generation token before it is inlined in Cypher."""
    if not isinstance(gen, str) or not _GENERATION_TOKEN_RE.fullmatch(gen):
        raise ValueError(f"Invalid generation token: {gen!r}")
    return gen


# ── Concept-generation retrieval gates (todo 11, concurrency lifecycle) ──────
# An edge/node is VISIBLE iff it is untagged (spaCy: ``concept_gen IS NULL``)
# or tagged with the ACTIVE generation. It is HIDDEN iff tagged AND its
# ``concept_gen`` differs from the active one. The ``concept_gen_active``
# boolean set by ``_flip_concept_gen`` is GC bookkeeping ONLY — the retrieval
# gate never reads it (Metis M1). Module-level constants so the QA harness can
# assert on the exact predicate text without a live Neo4j instance.
CONCEPT_GATE_RELATION_PREDICATE = (
    "ALL(r IN relationships(path) "
    "WHERE r.concept_gen IS NULL OR r.concept_gen = $active_concept_gen)"
)
CONCEPT_GATE_NODE_PREDICATE = (
    "ALL(n IN nodes(path) "
    "WHERE n.concept_gen IS NULL OR n.concept_gen = $active_concept_gen)"
)


class EpochMixin:
    """Provides the generation-token helpers used by the versioned schema."""

    async def _read_generation(self, tenant_id: Optional[str] = None) -> str:
        """Probe the tenant's generation token.

        Single always-1-row read: ``MATCH (e:Epoch {tenant_id:$t})
        RETURN e.generation AS gen``. If no Epoch node exists yet, create it
        with ``generation='v1'`` (MERGE) and return ``"v1"``. Never returns
        an empty string.
        """
        tenant_id = tenant_id or self.agent_id
        await self._ensure_connected()
        async with self._get_session() as session:
            result = await session.run(
                cast(
                    LiteralString,
                    "MATCH (e:Epoch {tenant_id: $tenant_id}) RETURN e.generation AS gen",
                ),
                tenant_id=tenant_id,
            )
            record = await result.single()
            if record is not None and record["gen"]:
                return str(record["gen"])

            # No Epoch node yet -> create it with the initial generation.
            await session.run(
                cast(
                    LiteralString,
                    "MERGE (e:Epoch {tenant_id: $tenant_id}) "
                    "ON CREATE SET e.generation = 'v1'",
                ),
                tenant_id=tenant_id,
            )
            return "v1"

    async def _peek_generation(self, tenant_id: Optional[str] = None) -> str:
        """Read the tenant's generation token without writing.

        Read-only, never creates the Epoch: runs only ``MATCH (e:Epoch
        {tenant_id: $tenant_id}) RETURN e.generation AS gen``. Returns the
        stored generation string, or ``"v1"`` when no Epoch node exists.
        """
        tenant_id = tenant_id or self.agent_id
        await self._ensure_connected()
        async with self._get_session() as session:
            result = await session.run(
                cast(
                    LiteralString,
                    "MATCH (e:Epoch {tenant_id: $tenant_id}) RETURN e.generation AS gen",
                ),
                tenant_id=tenant_id,
            )
            record = await result.single()
            if record is not None and record["gen"]:
                return str(record["gen"])
            return "v1"

    async def _set_generation(self, tenant_id: str, gen: str) -> None:
        """Atomically set the tenant's generation token (single MERGE SET)."""
        await self._ensure_connected()
        async with self._get_session() as session:
            await session.run(
                cast(
                    LiteralString,
                    "MERGE (e:Epoch {tenant_id: $tenant_id}) SET e.generation = $gen",
                ),
                tenant_id=tenant_id,
                gen=gen,
            )

    def _versioned_names(self, gen: str, tenant_id: Optional[str] = None) -> Dict[str, str]:
        """Resolve the per-agent version-suffixed schema names for a generation."""
        gen = _validated_generation(gen)
        tenant_id = tenant_id or getattr(self, "agent_id", None)
        if not tenant_id:
            raise ValueError("tenant_id is required to resolve versioned schema names")
        token = _tenant_token(tenant_id)
        return {
            "embedding_prop": f"embedding_{token}_{gen}",
            "index": f"{self._document_vector_index}_{token}_{gen}",
            "relation": f"SIMILAR_TO_{token}_{gen}",
            # Entity embeddings follow the SAME per-agent generation scheme as
            # document embeddings, so entity vector search always targets the
            # property and index of the CURRENT generation (no legacy e.embedding).
            "entity_embedding_prop": f"entity_embedding_{token}_{gen}",
            "entity_index": f"{self._entity_vector_index}_{token}_{gen}",
        }

    def _rebuild_for_generation(self, gen: str, tenant_id: Optional[str] = None) -> None:
        """Re-suffix and re-cache the versioned names for a generation."""
        tenant_id = tenant_id or self.agent_id
        names = self._versioned_names(gen, tenant_id)
        self._generation = gen
        self._names = names

    def _compile_query(self, key: str, gen: str, tenant_id: Optional[str] = None) -> str:
        """Return the version-suffixed Cypher for (key, tenant, gen), compiled once.

        The compiled string has the versioned names INLINED (not passed as
        params), so the cache is genuinely per-tenant and per-generation: the
        same key is re-written only when ``tenant_id`` or ``gen`` changes.
        """
        tenant_id = tenant_id or self.agent_id
        cache_id = f"{_tenant_token(tenant_id)}:{_validated_generation(gen)}"
        cache = getattr(self, "_query_cache", None)
        if cache is None:
            cache = self._query_cache = {}
        per_gen = cache.setdefault(key, {})
        if cache_id not in per_gen:
            per_gen[cache_id] = self._build_query(key, gen, tenant_id)
        return per_gen[cache_id]

    async def _run_cached(
        self,
        key: str,
        gen: str,
        params: Dict[str, Any],
        tenant_id: Optional[str] = None,
    ):
        """Run the compiled version-suffixed query for (key, tenant, gen).

        Plain ``session.run`` — no transactions in the decorated paths.
        Returns the full result rows (``result.data()``).
        """
        query = self._compile_query(key, gen, tenant_id)
        await self._ensure_connected()
        async with self._get_session() as session:
            result = await session.run(cast(LiteralString, query), **params)
            return await result.data()

    def _build_query(self, key: str, gen: str, tenant_id: Optional[str] = None) -> str:
        """Build the version-suffixed Cypher for a query key and generation.

        The versioned names are inlined as literals (``d.embedding_{token}_{gen}``,
        ``document_embeddings_{token}_{gen}``, ``[:SIMILAR_TO_{token}_{gen}]``)
        so the compiled string is stable per (key, tenant, gen) and safe to
        cache.
        """
        names = self._versioned_names(gen, tenant_id)
        emb = names["embedding_prop"]
        index = names["index"]
        rel = names["relation"]

        if key == "find_similar":
            return f"""
            MATCH (c:Collection {{name: $collection_name, tenant_id: $tenant_id}})
            CALL db.index.vector.queryNodes('{index}', 20, $vector)
            YIELD node, score
            WHERE EXISTS {{ MATCH (node)-[:BELONGS_TO]->(c) }}
              AND node.id <> $point_id
              AND score >= $threshold
            RETURN node.id AS id, score
            ORDER BY score DESC
            """

        if key == "create_similar_rel":
            return f"""
            UNWIND $similar AS sim
            MATCH (a:Document {{id: $point_id}})
            MATCH (b:Document {{id: sim.id}})
            MERGE (a)-[r1:{rel}]->(b)
            SET r1.score = sim.score, r1.updated_at = datetime()
            MERGE (b)-[r2:{rel}]->(a)
            SET r2.score = sim.score, r2.updated_at = datetime()
            """

        if key == "recall_by_vector":
            return f"""
            CALL db.index.vector.queryNodes('{index}', $k_fetch, $vector)
            YIELD node AS doc, score AS doc_score
            WHERE doc_score >= $threshold
              AND EXISTS {{
                  MATCH (doc)-[:BELONGS_TO]->(:Collection {{name: $collection_name, tenant_id: $tenant_id}})
              }}
            RETURN doc.id        AS id,
                   doc.content   AS content,
                   doc.metadata  AS metadata,
                   doc.{emb} AS embedding,
                   doc_score     AS score
            ORDER BY score DESC
            LIMIT $k_fetch
            """

        if key == "recall_entity_direct":
            return f"""
            UNWIND $entity_names AS q_name
            MATCH (q_e:Entity {{tenant_id: $tenant_id}})
            WHERE q_e.name = q_name
            WITH DISTINCT q_e

            MATCH (d:Document {{tenant_id: $tenant_id}})-[:MENTIONS]->(q_e)
            WHERE EXISTS {{
                MATCH (d)-[:BELONGS_TO]->(:Collection {{name: $collection_name, tenant_id: $tenant_id}})
            }}

            WITH d, count(DISTINCT q_e) AS matched_count
            RETURN d.id        AS id,
                   d.content   AS content,
                   d.metadata  AS metadata,
                   d.{emb} AS embedding,
                   toFloat(matched_count) / $num_entities AS score
            ORDER BY score DESC
            LIMIT $k
            """

        if key.startswith("recall_entity_related:"):
            depth = key.split(":", 1)[1]
            return f"""
            UNWIND $entity_names AS q_name
            MATCH (q_e:Entity {{tenant_id: $tenant_id}})
            WHERE q_e.name = q_name

            MATCH path = (q_e)-[:RELATED_TO*1..{depth}]-(r_e:Entity {{tenant_id: $tenant_id}})
            WHERE NOT r_e.name IN $entity_names
              AND {CONCEPT_GATE_RELATION_PREDICATE}
              AND {CONCEPT_GATE_NODE_PREDICATE}

            MATCH (d:Document {{tenant_id: $tenant_id}})-[:MENTIONS]->(r_e)
            WHERE EXISTS {{
                MATCH (d)-[:BELONGS_TO]->(:Collection {{name: $collection_name, tenant_id: $tenant_id}})
            }}

            WITH d, min(length(path)) AS min_hops
            RETURN d.id        AS id,
                   d.content   AS content,
                   d.metadata  AS metadata,
                   d.{emb} AS embedding,
                   $decay ^ min_hops AS score
            ORDER BY score DESC
            LIMIT $k
            """

        if key == "recall_entity_by_vector":
            return f"""
            CALL db.index.vector.queryNodes('{names["entity_index"]}', $k, $vector)
            YIELD node AS ent, score AS ent_score
            WHERE ent.tenant_id = $tenant_id
            MATCH (d:Document {{tenant_id: $tenant_id}})-[:MENTIONS]->(ent)
            WHERE EXISTS {{
                MATCH (d)-[:BELONGS_TO]->(:Collection {{name: $collection_name, tenant_id: $tenant_id}})
            }}
            WITH d, max(ent_score) AS score
            RETURN d.id        AS id,
                   d.content   AS content,
                   d.metadata  AS metadata,
                   d.{emb} AS embedding,
                   score
            ORDER BY score DESC
            LIMIT $k
            """

        if key == "search_in_tenant":
            return f"""
            MATCH (c:Collection {{name: $collection_name, tenant_id: $tenant_id}})
            CALL db.index.vector.queryNodes('{index}', $limit, $vector)
            YIELD node, score
            WHERE EXISTS {{ MATCH (node)-[:BELONGS_TO]->(c) }}
              AND score >= $threshold
            RETURN node.id AS id, node.content AS content, node.metadata AS metadata,
                   node.{emb} AS embedding, score
            ORDER BY score DESC
            LIMIT $limit
            """

        if key == "retrieve_tenant_points":
            return f"""
            MATCH (d:Document)
            WHERE d.id IN $ids AND d.tenant_id = $tenant_id
            RETURN d.id AS id, d.content AS content, d.metadata AS metadata, d.{emb} AS embedding
            """

        if key == "recall_tenant_memory":
            return f"""
            MATCH (c:Collection {{name: $collection_name, tenant_id: $tenant_id}})<-[:BELONGS_TO]-(d:Document)
            RETURN d.id AS id, d.content AS content, d.metadata AS metadata, d.{emb} AS embedding
            """

        if key.startswith("get_all_tenant_points:"):
            rest = key.split(":", 1)[1]
            if rest.startswith("novec:"):
                where_str = rest.split(":", 1)[1]
                return f"""
                MATCH (c:Collection)<-[:BELONGS_TO]-(d:Document)
                WHERE {where_str}
                RETURN d.id AS id, d.content AS content, d.metadata AS metadata
                ORDER BY d.id
                SKIP $skip
                LIMIT $limit
                """
            if rest.startswith("vec:"):
                where_str = rest.split(":", 1)[1]
            else:
                # Legacy key (``get_all_tenant_points:<where>``): keep the
                # embedding projection for backward compatibility.
                where_str = rest
            return f"""
            MATCH (c:Collection)<-[:BELONGS_TO]-(d:Document)
            WHERE {where_str}
            RETURN d.id AS id, d.content AS content, d.metadata AS metadata, d.{emb} AS embedding
            ORDER BY d.id
            SKIP $skip
            LIMIT $limit
            """

        if key.startswith("get_all_tenant_sources:"):
            where_str = key.split(":", 1)[1]
            return f"""
            MATCH (c:Collection)<-[:BELONGS_TO]-(d:Document)
            WHERE {where_str}
            RETURN d.id AS id,
                   apoc.convert.fromJsonMap(d.metadata).source AS source,
                   apoc.convert.fromJsonMap(d.metadata).chat_id AS chat_id
            ORDER BY d.id
            SKIP $skip
            LIMIT $limit
            """

        raise KeyError(f"Unknown versioned query key: {key}")