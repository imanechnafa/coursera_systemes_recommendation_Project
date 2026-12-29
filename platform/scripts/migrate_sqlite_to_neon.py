"""Copy an existing SQLite store into an empty Neon PostgreSQL database."""
import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path
from urllib.parse import quote

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from app.store import SCHEMA

TABLES = (
    "users",
    "interactions",
    "exposures",
    "request_log",
    "feature_store",
    "etl_runs",
    "settings",
    "deletion_log",
)
BATCH_SIZE = 1000


def _open_sqlite(path):
    uri = "file:" + quote(Path(path).resolve().as_posix()) + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _create_schema(conn):
    for statement in SCHEMA.split(";"):
        if statement.strip():
            conn.execute(statement)


def _source_columns(source, table):
    return [row["name"] for row in source.execute(f'PRAGMA table_info("{table}")')]


def _target_columns(conn, table):
    rows = conn.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_schema=current_schema() AND table_name=%s ORDER BY ordinal_position",
        (table,),
    ).fetchall()
    return [row["column_name"] for row in rows]


def _table_count(conn, table):
    return conn.execute(sql.SQL("SELECT COUNT(*) AS n FROM {}").format(sql.Identifier(table))).fetchone()["n"]


def _sync_identity_sequences(conn):
    identities = conn.execute(
        "SELECT table_name, column_name FROM information_schema.columns "
        "WHERE table_schema=current_schema() AND is_identity='YES'"
    ).fetchall()
    for identity in identities:
        table, column = identity["table_name"], identity["column_name"]
        maximum = conn.execute(
            sql.SQL("SELECT MAX({}) AS max_id FROM {}").format(
                sql.Identifier(column), sql.Identifier(table)
            )
        ).fetchone()["max_id"]
        if maximum is None:
            continue
        sequence = conn.execute("SELECT pg_get_serial_sequence(%s,%s) AS name", (table, column)).fetchone()["name"]
        if sequence:
            conn.execute("SELECT setval(%s,%s,true)", (sequence, maximum))


def migrate_sqlite(source_path, conn, verify_only=False):
    source = _open_sqlite(source_path)
    try:
        source_tables = {
            row["name"]
            for row in source.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        missing = sorted(set(TABLES) - source_tables)
        extra = sorted(source_tables - set(TABLES))
        if missing or extra:
            raise RuntimeError(f"Schéma SQLite inattendu (tables manquantes={missing}, supplémentaires={extra}).")

        if not verify_only:
            _create_schema(conn)

        columns = {}
        for table in TABLES:
            source_cols = _source_columns(source, table)
            target_cols = _target_columns(conn, table)
            if source_cols != target_cols:
                raise RuntimeError(f"Colonnes différentes pour {table}: SQLite={source_cols}, PostgreSQL={target_cols}.")
            columns[table] = source_cols

        source_counts = {
            table: source.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            for table in TABLES
        }
        target_counts = {table: _table_count(conn, table) for table in TABLES}

        if verify_only:
            return {
                table: {"sqlite": source_counts[table], "postgresql": target_counts[table],
                        "match": source_counts[table] == target_counts[table]}
                for table in TABLES
            }

        populated = {table: count for table, count in target_counts.items() if count}
        if populated:
            raise RuntimeError(
                f"Migration annulée : la base PostgreSQL n'est pas vide ({populated}). "
                "Aucune ligne n'a été modifiée; vérifiez les comptes avant de continuer."
            )

        migrated = {}
        for table in TABLES:
            table_columns = columns[table]
            insert = sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
                sql.Identifier(table),
                sql.SQL(",").join(map(sql.Identifier, table_columns)),
                sql.SQL(",").join(sql.Placeholder() for _ in table_columns),
            )
            cursor = source.execute(
                sql.SQL("SELECT {} FROM {}").format(
                    sql.SQL(",").join(map(sql.Identifier, table_columns)), sql.Identifier(table)
                ).as_string(conn)
            )
            count = 0
            while True:
                batch = cursor.fetchmany(BATCH_SIZE)
                if not batch:
                    break
                with conn.cursor() as pg_cursor:
                    pg_cursor.executemany(insert, [tuple(row) for row in batch])
                count += len(batch)
            migrated[table] = count

        _sync_identity_sequences(conn)
        return {
            table: {"sqlite": source_counts[table], "postgresql": migrated[table], "match": True}
            for table in TABLES
        }
    finally:
        source.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite", required=True, help="Chemin vers l'ancienne base SQLite (lecture seule).")
    parser.add_argument("--verify-only", action="store_true", help="Comparer les nombres de lignes sans migrer.")
    args = parser.parse_args()

    database_url = os.environ.get("DATABASE_URL")
    if not database_url or not database_url.startswith(("postgres://", "postgresql://")):
        parser.error("Définissez DATABASE_URL avec une URL PostgreSQL Neon; aucune valeur SQLite de secours n'est utilisée.")
    if not Path(args.sqlite).is_file():
        parser.error(f"Fichier SQLite introuvable: {args.sqlite}")

    try:
        with psycopg.connect(database_url, row_factory=dict_row, prepare_threshold=None) as conn:
            with conn.transaction():
                report = migrate_sqlite(args.sqlite, conn, verify_only=args.verify_only)
    except psycopg.Error as exc:
        print(f"Échec PostgreSQL ({type(exc).__name__}); URL et identifiants masqués.", file=sys.stderr)
        return 1
    except (OSError, sqlite3.Error, RuntimeError) as exc:
        print(f"Migration annulée: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if all(row["match"] for row in report.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
