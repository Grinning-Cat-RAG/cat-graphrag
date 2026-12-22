#!/usr/bin/env python3
"""
Script per eliminare vettori nulli dal database Neo4j.

Usage:
    # Singolo database
    python cleanup_null_vectors.py --uri <neo4j_uri> --user <user> --password <password> --database <db>

    # Tutti i database (Enterprise)
    python cleanup_null_vectors.py --uri <neo4j_uri> --user <user> --password <password> --all-databases

    # Database di sistema (solo Enterprise)
    python cleanup_null_vectors.py --uri <neo4j_uri> --user <user> --password <password> --include-system

    # Un solo tenant
    python cleanup_null_vectors.py --uri bolt://localhost:7687 --user neo4j --password password --tenant <tenant_id>

Example:
    python cleanup_null_vectors.py --uri bolt://localhost:7687 --user neo4j --password password --all-databases
"""

import argparse
import asyncio
import os
import sys

from neo4j import AsyncGraphDatabase

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from epoch import _tenant_token, _validated_generation


async def list_databases(session) -> list[str]:
    """Lista tutti i database disponibili."""
    result = await session.run("SHOW DATABASES")
    records = await result.data()
    return [r["name"] for r in records if r["name"] not in ["system", "neo4j"] or r["name"] == "neo4j"]


async def _tenant_generations(session, tenant_id: str | None = None) -> dict[str, str]:
    """Resolve each tenant's generation token (default v1 when no Epoch exists)."""
    generations: dict[str, str] = {}
    epoch_result = await session.run(
        "MATCH (e:Epoch) WHERE e.tenant_id IS NOT NULL "
        "RETURN e.tenant_id AS tenant_id, e.generation AS generation"
    )
    for record in await epoch_result.data():
        generations[record["tenant_id"]] = record["generation"] or "v1"
    for label in ("Document", "Entity"):
        result = await session.run(
            f"MATCH (n:{label}) WHERE n.tenant_id IS NOT NULL "
            "RETURN DISTINCT n.tenant_id AS tenant_id"
        )
        for record in await result.data():
            generations.setdefault(record["tenant_id"], "v1")
    if tenant_id:
        generations.setdefault(tenant_id, "v1")
        return {tenant_id: generations[tenant_id]}
    return generations


async def cleanup_database(
    session, database: str, tenant_id: str | None = None
) -> dict:
    """Controlla e pulisce un singolo database, per tenant e generazione agent-scoped.

    Only nodes carrying an EXPLICITLY EMPTY vector are deleted, using each
    tenant's resolved per-agent property names
    (``embedding_{tenant_token}_{gen}`` / ``entity_embedding_{tenant_token}_{gen}``).
    Nodes whose embedding property is simply MISSING (``IS NULL``) are legitimate
    chunks/entities stored without a vector (the two-phase ingestion) and are
    preserved. Legacy unversioned/global properties are reported but never
    touched.
    """
    print(f"\n--- Database: {database} ---")
    generations = await _tenant_generations(session, tenant_id)
    total_doc = 0
    total_ent = 0
    tenant_rows: list[dict] = []

    for current_tenant, generation in sorted(generations.items()):
        gen = _validated_generation(generation)
        token = _tenant_token(current_tenant)
        doc_prop = f"embedding_{token}_{gen}"
        ent_prop = f"entity_embedding_{token}_{gen}"

        doc_result = await session.run(
            f"MATCH (d:Document {{tenant_id: $tenant_id}}) "
            f"WHERE d.{doc_prop} = [] RETURN count(d) AS count",
            tenant_id=current_tenant,
        )
        doc_count = await doc_result.single()
        doc_null_count = (doc_count["count"] if doc_count else 0) or 0

        ent_result = await session.run(
            f"MATCH (e:Entity {{tenant_id: $tenant_id}}) "
            f"WHERE e.{ent_prop} = [] RETURN count(e) AS count",
            tenant_id=current_tenant,
        )
        ent_count = await ent_result.single()
        ent_null_count = (ent_count["count"] if ent_count else 0) or 0

        legacy_doc = await session.run(
            f"MATCH (d:Document {{tenant_id: $tenant_id}}) "
            f"WHERE d.embedding IS NOT NULL AND d.{doc_prop} IS NULL "
            "RETURN count(d) AS count",
            tenant_id=current_tenant,
        )
        legacy_doc_count = ((await legacy_doc.single()) or {}).get("count") or 0
        legacy_ent = await session.run(
            f"MATCH (e:Entity {{tenant_id: $tenant_id}}) "
            f"WHERE e.embedding IS NOT NULL AND e.{ent_prop} IS NULL "
            "RETURN count(e) AS count",
            tenant_id=current_tenant,
        )
        legacy_ent_count = ((await legacy_ent.single()) or {}).get("count") or 0
        if legacy_doc_count or legacy_ent_count:
            print(
                f"  [{current_tenant}] NOTE: {legacy_doc_count} doc / "
                f"{legacy_ent_count} entity carry only a legacy embedding "
                f"property (not touched; per-agent schema uses {doc_prop} / "
                f"{ent_prop})."
            )

        if doc_null_count or ent_null_count:
            print(
                f"  [{current_tenant}] {gen}: documents={doc_null_count}, "
                f"entities={ent_null_count} with empty vectors "
                f"({doc_prop} / {ent_prop})"
            )

        if doc_null_count > 0:
            await session.run(
                f"MATCH (d:Document {{tenant_id: $tenant_id}}) "
                f"WHERE d.{doc_prop} = [] DETACH DELETE d",
                tenant_id=current_tenant,
            )

        if ent_null_count > 0:
            await session.run(
                f"MATCH (e:Entity {{tenant_id: $tenant_id}}) "
                f"WHERE e.{ent_prop} = [] DETACH DELETE e",
                tenant_id=current_tenant,
            )

        doc_check = await session.run(
            f"MATCH (d:Document {{tenant_id: $tenant_id}}) "
            f"WHERE d.{doc_prop} = [] RETURN count(d) AS count",
            tenant_id=current_tenant,
        )
        doc_remaining = ((await doc_check.single()) or {}).get("count") or 0
        ent_check = await session.run(
            f"MATCH (e:Entity {{tenant_id: $tenant_id}}) "
            f"WHERE e.{ent_prop} = [] RETURN count(e) AS count",
            tenant_id=current_tenant,
        )
        ent_remaining = ((await ent_check.single()) or {}).get("count") or 0
        remaining = doc_remaining + ent_remaining
        if remaining > 0:
            print(
                f"  [{current_tenant}] ATTENZIONE: {remaining} nodi ancora con "
                "embedding vuoto!"
            )

        total_doc += doc_null_count
        total_ent += ent_null_count
        tenant_rows.append(
            {
                "tenant_id": current_tenant,
                "generation": gen,
                "doc_deleted": doc_null_count,
                "ent_deleted": ent_null_count,
                "total": doc_null_count + ent_null_count,
                "remaining": remaining,
            }
        )

    total = total_doc + total_ent
    if total == 0:
        print("  Nessun vettore esplicitamente vuoto trovato.")
    else:
        print(f"  Totale da eliminare: {total} ({total_doc} documenti, {total_ent} entità)")
        print(f"  Pulito: {total} nodi eliminati")

    return {
        "database": database,
        "doc_deleted": total_doc,
        "ent_deleted": total_ent,
        "total": total,
        "tenants": tenant_rows,
    }


async def cleanup_all_databases(
    uri: str,
    user: str,
    password: str,
    exclude_system: bool = True,
    tenant_id: str | None = None,
) -> list[dict]:
    """Esplora e pulisce tutti i database."""
    driver = AsyncGraphDatabase.driver(uri, auth=(user, password))

    # Prima ottiene la lista dei database usando la sessione di sistema
    async with driver.session(database="system") as sys_session:
        result = await sys_session.run("SHOW DATABASES")
        records = await result.data()

        databases = []
        for r in records:
            db_name = r["name"]
            # Escludi database di sistema a meno che non sia esplicitamente richiesto
            if exclude_system and db_name in ("system", "neo4j"):
                continue
            if db_name == "neo4j":
                databases.append("neo4j")
            elif not exclude_system or db_name not in ("system",):
                databases.append(db_name)

    results = []

    for db in databases:
        try:
            async with driver.session(database=db) as session:
                res = await cleanup_database(session, db, tenant_id=tenant_id)
                results.append(res)
        except Exception as e:
            print(f"  Errore sul database {db}: {e}")
            results.append({"database": db, "error": str(e)})

    await driver.close()
    return results


async def cleanup_null_vectors(
    uri: str,
    user: str,
    password: str,
    database: str | None = None,
    all_databases: bool = False,
    tenant_id: str | None = None,
) -> None:
    driver = AsyncGraphDatabase.driver(uri, auth=(user, password))

    if all_databases:
        print("=== Controllo tutti i database ===")
        results = await cleanup_all_databases(
            uri, user, password, exclude_system=True, tenant_id=tenant_id
        )

        print("\n" + "=" * 50)
        print("=== RIEPILOGO ===")
        print("=" * 50)
        total = 0
        for r in results:
            if "error" in r:
                print(f"  {r['database']}: ERRORE - {r['error']}")
            else:
                print(f"  {r['database']}: {r['total']} nodi eliminati")
                total += r["total"]
        print(f"\nTotale nodi eliminati: {total}")

    else:
        db = database or "neo4j"
        async with driver.session(database=db) as session:
            print(f"=== Controllo database: {db} ===\n")
            res = await cleanup_database(session, db, tenant_id=tenant_id)

            print("\n" + "=" * 50)
            print(f"=== RIEPILOGO: {res['total']} nodi eliminati ===")

    await driver.close()


def main():
    parser = argparse.ArgumentParser(
        description="Elimina vettori nulli dal database Neo4j (per tenant/generazione)"
    )
    parser.add_argument(
        "--uri",
        default="bolt://localhost:7687",
        help="URI di Neo4j (default: bolt://localhost:7687)",
    )
    parser.add_argument(
        "--user",
        default="neo4j",
        help="Username Neo4j (default: neo4j)",
    )
    parser.add_argument(
        "--password",
        required=True,
        help="Password Neo4j",
    )
    parser.add_argument(
        "--database",
        default="neo4j",
        help="Nome del database (default: neo4j)",
    )
    parser.add_argument(
        "--all-databases",
        action="store_true",
        help="Esplora e pulisci tutti i database disponibili",
    )
    parser.add_argument(
        "--include-system",
        action="store_true",
        help="Includi il database di sistema (solo Enterprise)",
    )
    parser.add_argument(
        "--tenant",
        default=None,
        help="Limita la pulizia a un tenant_id (default: tutti i tenant)",
    )

    args = parser.parse_args()

    if args.all_databases and args.database != "neo4j":
        print("Errore: --all-databases e --database sono mutualmente esclusivi")
        sys.exit(1)

    try:
        asyncio.run(
            cleanup_null_vectors(
                args.uri,
                args.user,
                args.password,
                database=args.database if not args.all_databases else None,
                all_databases=args.all_databases,
                tenant_id=args.tenant,
            )
        )
    except KeyboardInterrupt:
        print("\nOperazione annullata.")
        sys.exit(1)
    except Exception as e:
        print(f"Errore: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
