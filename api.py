from __future__ import annotations

import csv
import io
import json
import re
import threading
import time
import tempfile
import uuid
from collections import deque
from contextlib import contextmanager
from datetime import date, time as datetime_time, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import psycopg2
from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, StreamingResponse
from openpyxl import Workbook
from pydantic import BaseModel, Field
from psycopg2 import sql
from psycopg2.extras import RealDictCursor
from starlette.staticfiles import StaticFiles


app = FastAPI(title="SnapSchema API")
SESSIONS: dict[str, dict[str, Any]] = {}
SESSIONS_LOCK = threading.Lock()
SESSION_TTL_SECONDS = 8 * 60 * 60


class ConnectionConfig(BaseModel):
    host: str = Field(min_length=1, max_length=255)
    port: int = Field(default=5432, ge=1, le=65535)
    database: str = Field(min_length=1, max_length=255)
    username: str = Field(min_length=1, max_length=255)
    password: str = Field(default="")
    sslmode: Literal["disable", "prefer", "require", "verify-ca", "verify-full"] = "prefer"


class ConnectRequest(ConnectionConfig):
    pass


class SchemaRequest(BaseModel):
    session_id: str
    schema_name: str = Field(alias="schema")


class FilterSpec(BaseModel):
    type: Literal["list", "range"]
    values: list[Any] = Field(default_factory=list)
    minimum: Any | None = None
    maximum: Any | None = None


class ChartSpec(BaseModel):
    type: Literal["auto", "ranking", "distribution", "trend", "scatter", "histogram", "map"] = "auto"
    visualization: Literal[
        "auto", "bar", "column", "line", "area", "pie", "donut", "histogram", "scatter", "map"
    ] = "auto"
    category: str | None = None
    measure: str | None = None
    aggregation: Literal["sum", "average", "count"] = "sum"
    x: str | None = None
    y: str | None = None
    date_column: str | None = None
    period: Literal["day", "month", "year"] = "month"


class AnalyzeRequest(SchemaRequest):
    tables: list[str] = Field(min_length=1)
    filters: dict[str, FilterSpec] = Field(default_factory=dict)
    relationship_choices: dict[str, str] = Field(default_factory=dict)
    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=25, ge=1, le=500)
    chart: ChartSpec = Field(default_factory=ChartSpec)


class ExportRequest(AnalyzeRequest):
    format: Literal["csv", "xlsx"] = "csv"


class OptionsRequest(SchemaRequest):
    table: str
    column: str


def _normalize_connection_config(config: ConnectionConfig) -> None:
    config.host = config.host.strip()
    config.database = config.database.strip()
    config.username = config.username.strip()
    if not config.host or not config.database or not config.username:
        raise HTTPException(
            status_code=422,
            detail="Host, database, and username cannot be blank.",
        )


def _connection(session_id: str):
    with SESSIONS_LOCK:
        entry = SESSIONS.get(session_id)
        if entry is None or entry["expires_at"] <= time.monotonic():
            SESSIONS.pop(session_id, None)
            raise HTTPException(status_code=401, detail="Connection expired. Connect again.")
        entry["expires_at"] = time.monotonic() + SESSION_TTL_SECONDS
        config = entry["config"]
    return psycopg2.connect(
        host=config.host,
        port=config.port,
        dbname=config.database,
        user=config.username,
        password=config.password,
        sslmode=config.sslmode,
        connect_timeout=5,
        application_name="snapschema",
    )


@contextmanager
def _database(session_id: str):
    conn = _connection(session_id)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _schemas(conn) -> list[str]:
    with conn.cursor() as cursor:
        cursor.execute(
            """
            SELECT schema_name
            FROM information_schema.schemata
            WHERE schema_name NOT IN ('pg_catalog', 'information_schema')
              AND schema_name NOT LIKE 'pg_toast%'
            ORDER BY schema_name
            """
        )
        return [row[0] for row in cursor.fetchall()]


def _require_schema(conn, schema: str) -> None:
    if schema not in _schemas(conn):
        raise HTTPException(status_code=404, detail="The selected schema is not accessible.")


def _get_schema_details(conn, schema: str) -> dict[str, Any]:
    _require_schema(conn, schema)
    with conn.cursor(cursor_factory=RealDictCursor) as cursor:
        cursor.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = %s AND table_type = 'BASE TABLE'
            ORDER BY table_name
            """,
            (schema,),
        )
        table_names = [row["table_name"] for row in cursor.fetchall()]

        columns: dict[str, list[dict[str, Any]]] = {
            table: [] for table in table_names
        }
        cursor.execute(
            """
            SELECT table_name, column_name, data_type, udt_name, is_nullable
            FROM information_schema.columns
            WHERE table_schema = %s
            ORDER BY table_name, ordinal_position
            """,
            (schema,),
        )
        for row in cursor.fetchall():
            column = dict(row)
            column["is_enum"] = False
            if column["data_type"] == "USER-DEFINED":
                cursor.execute(
                    """
                    SELECT t.typtype = 'e'
                    FROM pg_type t
                    JOIN pg_namespace n ON n.oid = t.typnamespace
                    WHERE n.nspname = %s AND t.typname = %s
                    """,
                    (schema, column["udt_name"]),
                )
                result = cursor.fetchone()
                column["is_enum"] = bool(result and result[0])
            columns.setdefault(row["table_name"], []).append(column)

        cursor.execute(
            """
            SELECT tc.constraint_catalog,
                   tc.constraint_schema,
                   tc.constraint_name,
                   tc.table_name AS foreign_table,
                   kcu.column_name AS foreign_column,
                   kcu.ordinal_position AS constraint_ordinal,
                   rku.table_name AS primary_table,
                   rku.column_name AS primary_column
            FROM information_schema.table_constraints tc
            JOIN information_schema.key_column_usage kcu
              ON tc.constraint_catalog = kcu.constraint_catalog
             AND tc.constraint_schema = kcu.constraint_schema
             AND tc.constraint_name = kcu.constraint_name
             AND tc.table_name = kcu.table_name
            JOIN information_schema.referential_constraints rc
              ON tc.constraint_catalog = rc.constraint_catalog
             AND tc.constraint_schema = rc.constraint_schema
             AND tc.constraint_name = rc.constraint_name
            JOIN information_schema.key_column_usage rku
              ON rc.unique_constraint_catalog = rku.constraint_catalog
             AND rc.unique_constraint_schema = rku.constraint_schema
             AND rc.unique_constraint_name = rku.constraint_name
             AND rku.ordinal_position = kcu.position_in_unique_constraint
            WHERE tc.constraint_type = 'FOREIGN KEY'
              AND tc.table_schema = %s
              AND rku.table_schema = %s
            ORDER BY tc.table_name, kcu.column_name
            """,
            (schema, schema),
        )
        relationships_by_constraint = {}
        for row in cursor.fetchall():
            if row["foreign_table"] not in columns or row["primary_table"] not in columns:
                continue
            constraint_key = (
                row["constraint_catalog"],
                row["constraint_schema"],
                row["constraint_name"],
                row["foreign_table"],
                row["primary_table"],
            )
            relationship = relationships_by_constraint.setdefault(
                constraint_key,
                {
                    "foreign_table": row["foreign_table"],
                    "foreign_columns": [],
                    "primary_table": row["primary_table"],
                    "primary_columns": [],
                    "kind": "foreign key",
                },
            )
            relationship["foreign_columns"].append(
                (row["constraint_ordinal"], row["foreign_column"])
            )
            relationship["primary_columns"].append(
                (row["constraint_ordinal"], row["primary_column"])
            )
        relationships = []
        for relationship in relationships_by_constraint.values():
            relationship["foreign_columns"] = [
                column for _ordinal, column in sorted(relationship["foreign_columns"])
            ]
            relationship["primary_columns"] = [
                column for _ordinal, column in sorted(relationship["primary_columns"])
            ]
            relationship["foreign_column"] = relationship["foreign_columns"][0]
            relationship["primary_column"] = relationship["primary_columns"][0]
            relationships.append(relationship)
        explicit_pairs = {
            (
                rel["foreign_table"],
                tuple(rel["foreign_columns"]),
                rel["primary_table"],
                tuple(rel["primary_columns"]),
            )
            for rel in relationships
        }

        primary_keys: dict[str, set[str]] = {}
        cursor.execute(
            """
            SELECT tc.table_name, kcu.column_name
            FROM information_schema.table_constraints tc
            JOIN information_schema.key_column_usage kcu
              ON tc.constraint_name = kcu.constraint_name
             AND tc.constraint_schema = kcu.constraint_schema
             AND tc.table_name = kcu.table_name
            WHERE tc.constraint_type = 'PRIMARY KEY'
              AND tc.table_schema = %s
            """,
            (schema,),
        )
        for row in cursor.fetchall():
            primary_keys.setdefault(row["table_name"], set()).add(row["column_name"])

        normalized_tables: dict[str, list[str]] = {}
        for table in table_names:
            normalized_tables.setdefault(_singular(table).replace("_", ""), []).append(table)

        for source_table in table_names:
            source_types = {
                column["column_name"]: column["udt_name"]
                for column in columns[source_table]
            }
            for source_column, source_type in source_types.items():
                target_matches = set()
                for target_name in _foreign_key_target_names(source_column):
                    target_matches = set(
                        normalized_tables.get(_singular(target_name).replace("_", ""), [])
                    )
                    if target_matches:
                        break
                if len(target_matches) != 1:
                    continue
                target_table = next(iter(target_matches))
                if target_table == source_table:
                    continue
                target_columns = {
                    column["column_name"]: column["udt_name"]
                    for column in columns[target_table]
                }
                target_keys = primary_keys.get(target_table) or (
                    {"id"} if "id" in target_columns else set()
                )
                matching_keys = [
                    key
                    for key in target_keys
                    if target_columns.get(key) == source_type
                ]
                if len(matching_keys) != 1:
                    continue
                pair = (
                    source_table,
                    (source_column,),
                    target_table,
                    (matching_keys[0],),
                )
                if pair not in explicit_pairs:
                    relationships.append(
                        {
                            "foreign_table": source_table,
                            "foreign_columns": [source_column],
                            "foreign_column": source_column,
                            "primary_table": target_table,
                            "primary_columns": [matching_keys[0]],
                            "primary_column": matching_keys[0],
                            "kind": "inferred",
                        }
                    )

        cursor.execute(
            """
            SELECT c.relname AS table_name,
                   GREATEST(c.reltuples::bigint, 0) AS estimated_rows
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = %s AND c.relkind = 'r'
            """,
            (schema,),
        )
        estimates = {row["table_name"]: row["estimated_rows"] for row in cursor.fetchall()}

    for relationship in relationships:
        relationship["pair_key"] = _relationship_pair_key(relationship)
        relationship["choice_value"] = _relationship_value(relationship)

    return {
        "schema": schema,
        "tables": [
            {
                "name": table,
                "estimated_rows": estimates.get(table),
                "columns": columns[table],
            }
            for table in table_names
        ],
        "relationships": relationships,
    }


def _singular(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9_]", "", value.lower())
    if normalized.endswith("ies") and len(normalized) > 3:
        return normalized[:-3] + "y"
    if normalized.endswith("s") and not normalized.endswith("ss"):
        return normalized[:-1]
    return normalized


def _foreign_key_target_names(column: str) -> list[str]:
    separated = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", column)
    normalized = re.sub(r"[^a-z0-9_]", "", separated.lower()).strip("_")
    for suffix in ("_foreign_key", "_fk", "_key", "_id", "foreignkey", "fk", "key", "id"):
        if normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)].rstrip("_")
            break
    if not normalized:
        return []
    names = [normalized]
    last_part = normalized.rsplit("_", 1)[-1]
    if last_part != normalized:
        names.append(last_part)
    if normalized.startswith("id_"):
        names.append(normalized[3:])
    return list(dict.fromkeys(names))


def _is_numeric_type(data_type: str) -> bool:
    return data_type.lower() in {
        "smallint",
        "integer",
        "bigint",
        "numeric",
        "decimal",
        "real",
        "double precision",
        "money",
    }


def _is_calendar_type(data_type: str) -> bool:
    normalized = data_type.lower()
    return normalized == "date" or normalized.startswith("timestamp")


def _is_country_column(column_name: str) -> bool:
    separated = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", column_name)
    normalized = separated.lower()
    return bool(
        re.search(
            r"(?:^|_)(?:country|nation)(?:_|$)|"
            r"(?:^|_)iso_?country(?:_|$)|"
            r"(?:^|_)country_?(?:code|name)(?:_|$)",
            normalized,
        )
    )


def _relationship_pair_key(relationship: dict[str, Any]) -> str:
    return json.dumps(
        sorted([relationship["foreign_table"], relationship["primary_table"]]),
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _relationship_value(relationship: dict[str, Any]) -> str:
    foreign_columns = relationship.get("foreign_columns") or [
        relationship["foreign_column"]
    ]
    primary_columns = relationship.get("primary_columns") or [
        relationship["primary_column"]
    ]
    return json.dumps(
        [
            relationship["foreign_table"],
            foreign_columns,
            relationship["primary_table"],
            primary_columns,
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _validate_tables(details: dict[str, Any], requested: list[str]) -> list[str]:
    available = {table["name"] for table in details["tables"]}
    if len(set(requested)) != len(requested):
        raise HTTPException(status_code=422, detail="A table was selected more than once.")
    if any(table not in available for table in requested):
        raise HTTPException(status_code=422, detail="A selected table is not in this schema.")
    return requested


def _table_columns(details: dict[str, Any], tables: list[str]):
    tables_by_name = {table["name"]: table for table in details["tables"]}
    columns = {}
    for table in tables:
        for column in tables_by_name[table]["columns"]:
            alias = f"field_{len(columns)}"
            data_type = (
                f"enum ({column['udt_name']})"
                if column["is_enum"]
                else column["data_type"]
            )
            columns[alias] = (table, column["column_name"], data_type)
    return columns


def _joined_from(
    schema: str,
    tables: list[str],
    all_tables: list[str],
    relationships: list[dict[str, Any]],
    relationship_choices: dict[str, str] | None = None,
):
    base_table = tables[0]
    relationship_choices = relationship_choices or {}
    joined = {base_table}
    joined_order = [base_table]
    remaining = list(tables[1:])
    table_set = set(all_tables)
    adjacency: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for relationship in relationships:
        foreign = relationship["foreign_table"]
        primary = relationship["primary_table"]
        if foreign == primary or foreign not in table_set or primary not in table_set:
            continue
        adjacency.setdefault(foreign, []).append((primary, relationship))
        adjacency.setdefault(primary, []).append((foreign, relationship))
    for neighbors in adjacency.values():
        neighbors.sort(
            key=lambda item: (
                0 if item[1].get("kind") == "foreign key" else 1,
                item[0],
                tuple(item[1].get("foreign_columns") or [item[1].get("foreign_column")]),
                tuple(item[1].get("primary_columns") or [item[1].get("primary_column")]),
            )
        )
    joins = []

    while remaining:
        queue = deque(joined_order)
        visited = set(joined)
        parents: dict[str, tuple[str, dict[str, Any]]] = {}
        target = None
        unresolved_choice = None
        while queue and target is None:
            current = queue.popleft()
            candidates_by_neighbor: dict[str, list[dict[str, Any]]] = {}
            for neighbor, relationship in adjacency.get(current, []):
                if neighbor in visited:
                    continue
                candidates_by_neighbor.setdefault(neighbor, []).append(relationship)

            for neighbor in sorted(candidates_by_neighbor):
                candidates = candidates_by_neighbor[neighbor]
                if len(candidates) > 1:
                    first = candidates[0]
                    selected_pair = relationship_choices.get(
                        _relationship_pair_key(first)
                    )
                    matching_candidates = [
                        relationship
                        for relationship in candidates
                        if _relationship_value(relationship) == selected_pair
                    ]
                    if not matching_candidates:
                        if unresolved_choice is None:
                            unresolved_choice = first
                        continue
                    candidates = matching_candidates
                parents[neighbor] = (current, candidates[0])
                visited.add(neighbor)
                if neighbor in remaining:
                    target = neighbor
                    break
                queue.append(neighbor)

        if target is None:
            if unresolved_choice is not None:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"Choose which columns join "
                        f"{unresolved_choice['foreign_table']} to "
                        f"{unresolved_choice['primary_table']}."
                    ),
                )
            raise HTTPException(
                status_code=422,
                detail="Selected tables do not have a connected relationship path.",
            )

        path = []
        current = target
        while current not in joined:
            previous, relationship = parents[current]
            path.append((previous, current, relationship))
            current = previous
        for previous, current, relationship in reversed(path):
            foreign = relationship["foreign_table"]
            primary = relationship["primary_table"]
            foreign_columns = relationship.get("foreign_columns") or [
                relationship["foreign_column"]
            ]
            primary_columns = relationship.get("primary_columns") or [
                relationship["primary_column"]
            ]
            if len(foreign_columns) != len(primary_columns):
                raise HTTPException(
                    status_code=500,
                    detail="A discovered relationship has mismatched key columns.",
                )
            conditions = []
            for foreign_column, primary_column in zip(foreign_columns, primary_columns):
                if current == foreign:
                    left = sql.Identifier(schema, current, foreign_column)
                    right = sql.Identifier(schema, previous, primary_column)
                else:
                    left = sql.Identifier(schema, previous, foreign_column)
                    right = sql.Identifier(schema, current, primary_column)
                conditions.append(sql.SQL("{} = {}").format(left, right))
            joins.append(
                sql.SQL("LEFT JOIN {} ON {}").format(
                    sql.Identifier(schema, current),
                    sql.SQL(" AND ").join(conditions),
                )
            )
            joined.add(current)
            joined_order.append(current)
            if current in remaining:
                remaining.remove(current)

    from_clause = sql.SQL(" FROM {}{}").format(
        sql.Identifier(schema, base_table),
        sql.SQL(" ").join(joins) if joins else sql.SQL(""),
    )
    return from_clause


def _build_query(
    details: dict[str, Any],
    schema: str,
    tables: list[str],
    filters,
    relationship_choices: dict[str, str] | None = None,
):
    tables = _validate_tables(details, tables)
    available_columns = _table_columns(details, tables)
    fields = [
        sql.SQL("{}.{} AS {}").format(
            sql.Identifier(table),
            sql.Identifier(column),
            sql.Identifier(alias),
        )
        for alias, (table, column, _dtype) in available_columns.items()
    ]
    from_clause = _joined_from(
        schema,
        tables,
        [table["name"] for table in details["tables"]],
        details["relationships"],
        relationship_choices or {},
    )

    conditions = []
    parameters = []
    for alias, filter_spec in filters.items():
        if alias not in available_columns:
            raise HTTPException(status_code=422, detail="A filter column is not selected.")
        table, column, data_type = available_columns[alias]
        identifier = sql.Identifier(schema, table, column)
        if "enum (" in data_type.lower():
            identifier = sql.SQL("{}::text").format(identifier)
        if filter_spec.type == "list":
            if filter_spec.values:
                conditions.append(sql.SQL("{} = ANY(%s)").format(identifier))
                parameters.append(filter_spec.values)
        elif filter_spec.minimum is not None and filter_spec.maximum is not None:
            if _is_calendar_type(data_type):
                try:
                    start = date.fromisoformat(str(filter_spec.minimum)[:10])
                    end_exclusive = date.fromisoformat(str(filter_spec.maximum)[:10]) + timedelta(days=1)
                except ValueError as exc:
                    raise HTTPException(status_code=422, detail="A date filter is invalid.") from exc
                conditions.append(
                    sql.SQL("{} >= %s AND {} < %s").format(identifier, identifier)
                )
                parameters.extend((start.isoformat(), end_exclusive.isoformat()))
            else:
                conditions.append(
                    sql.SQL("{} >= %s AND {} <= %s").format(identifier, identifier)
                )
                parameters.extend((filter_spec.minimum, filter_spec.maximum))

    query = sql.SQL("SELECT {}{}").format(sql.SQL(", ").join(fields), from_clause)
    if conditions:
        query += sql.SQL(" WHERE ") + sql.SQL(" AND ").join(conditions)
    return query, parameters, available_columns


def _execute_rows(conn, query, parameters):
    with conn.cursor(cursor_factory=RealDictCursor) as cursor:
        cursor.execute(query, parameters)
        return [dict(row) for row in cursor.fetchall()]


@app.post("/api/connect")
def connect(request: ConnectRequest):
    _normalize_connection_config(request)
    conn = None
    try:
        conn = psycopg2.connect(
            host=request.host,
            port=request.port,
            dbname=request.database,
            user=request.username,
            password=request.password,
            sslmode=request.sslmode,
            connect_timeout=5,
            application_name="snapschema",
        )
        with conn:
            with conn.cursor() as cursor:
                cursor.execute("SELECT current_database(), version()")
                database_name, server_version = cursor.fetchone()
            schemas = _schemas(conn)
    except psycopg2.Error as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not connect or discover schemas: {exc}",
        ) from exc
    finally:
        if conn is not None:
            conn.close()

    session_id = uuid.uuid4().hex
    with SESSIONS_LOCK:
        expired = [
            key
            for key, entry in SESSIONS.items()
            if entry["expires_at"] <= time.monotonic()
        ]
        for key in expired:
            SESSIONS.pop(key, None)
        SESSIONS[session_id] = {
            "config": request,
            "expires_at": time.monotonic() + SESSION_TTL_SECONDS,
        }
    return {
        "session_id": session_id,
        "database": database_name,
        "server_version": server_version.splitlines()[0],
        "schemas": schemas,
    }


@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/disconnect")
def disconnect(request: SchemaRequest):
    with SESSIONS_LOCK:
        SESSIONS.pop(request.session_id, None)
    return {"ok": True}


@app.post("/api/schema")
def schema_details(request: SchemaRequest):
    try:
        with _database(request.session_id) as conn:
            return jsonable_encoder(_get_schema_details(conn, request.schema_name))
    except HTTPException:
        raise
    except psycopg2.Error as exc:
        raise HTTPException(status_code=400, detail=f"Schema discovery failed: {exc}") from exc


@app.post("/api/options")
def filter_options(request: OptionsRequest):
    try:
        with _database(request.session_id) as conn:
            details = _get_schema_details(conn, request.schema_name)
            table_info = next(
                (table for table in details["tables"] if table["name"] == request.table),
                None,
            )
            if table_info is None:
                raise HTTPException(status_code=404, detail="Table not found in this schema.")
            column_info = next(
                (
                    column
                    for column in table_info["columns"]
                    if column["column_name"] == request.column
                ),
                None,
            )
            if column_info is None:
                raise HTTPException(status_code=404, detail="Column not found in this table.")
            with conn.cursor() as cursor:
                data_type = column_info["data_type"].lower()
                if column_info["is_enum"] or any(
                    kind in data_type for kind in ("char", "text", "boolean", "enum")
                ):
                    cursor.execute(
                        sql.SQL("SELECT DISTINCT {} FROM {} WHERE {} IS NOT NULL ORDER BY {} LIMIT 100").format(
                            sql.Identifier(request.column),
                            sql.Identifier(request.schema_name, request.table),
                            sql.Identifier(request.column),
                            sql.Identifier(request.column),
                        )
                    )
                    return {"type": "list", "values": [row[0] for row in cursor.fetchall()]}
                cursor.execute(
                    sql.SQL("SELECT MIN({}), MAX({}) FROM {}").format(
                        sql.Identifier(request.column),
                        sql.Identifier(request.column),
                        sql.Identifier(request.schema_name, request.table),
                    )
                )
                minimum, maximum = cursor.fetchone()
                return {
                    "type": "range",
                    "minimum": jsonable_encoder(minimum),
                    "maximum": jsonable_encoder(maximum),
                    "data_type": column_info["data_type"],
                }
    except HTTPException:
        raise
    except psycopg2.Error as exc:
        raise HTTPException(status_code=400, detail=f"Could not load filter options: {exc}") from exc


def _chart_data(conn, base_query, base_params, columns, chart):
    categorical = [
        alias
        for alias, (_table, _column, data_type) in columns.items()
        if any(kind in data_type.lower() for kind in ("char", "text", "boolean", "enum"))
    ]
    numeric = [
        alias
        for alias, (_table, _column, data_type) in columns.items()
        if _is_numeric_type(data_type)
    ]
    datetime_columns = [
        alias
        for alias, (_table, _column, data_type) in columns.items()
        if _is_calendar_type(data_type)
    ]
    map_categories = [
        alias
        for alias, (_table, column, data_type) in columns.items()
        if _is_country_column(column)
        and (
            _is_numeric_type(data_type)
            or any(kind in data_type.lower() for kind in ("char", "text", "enum"))
        )
    ]

    def require(alias, allowed):
        if alias not in allowed:
            raise HTTPException(status_code=422, detail="Chart field is not valid for this view.")

    if chart.type in ("ranking", "distribution", "map"):
        available_categories = list(dict.fromkeys(categorical + map_categories))
        category = chart.category or (
            map_categories[0] if chart.type == "map" and map_categories
            else categorical[0] if categorical
            else None
        )
        if category is None:
            return []
        require(category, available_categories if chart.type == "map" else categorical)
        category_id = sql.Identifier(category)
        if chart.type == "distribution" or chart.aggregation == "count":
            aggregate = sql.SQL("COUNT(*)")
        else:
            measure = chart.measure or (numeric[0] if numeric else None)
            if measure is None:
                return []
            require(measure, numeric)
            measure_id = sql.Identifier(measure)
            aggregate = (
                sql.SQL("SUM({})").format(measure_id)
                if chart.aggregation == "sum"
                else sql.SQL("AVG({})").format(measure_id)
            )
        if chart.type == "map":
            query = sql.SQL(
                "SELECT {category} AS label, {aggregate} AS value "
                "FROM ({base}) AS filtered WHERE {category} IS NOT NULL "
                "GROUP BY {category} ORDER BY value DESC LIMIT 300"
            ).format(category=category_id, aggregate=aggregate, base=base_query)
        else:
            query = sql.SQL(
                "SELECT {category} AS label, {aggregate} AS value "
                "FROM ({base}) AS filtered GROUP BY {category} "
                "ORDER BY value DESC LIMIT 20"
            ).format(category=category_id, aggregate=aggregate, base=base_query)
        return _execute_rows(conn, query, base_params)

    if chart.type == "trend":
        date_column = chart.date_column or (datetime_columns[0] if datetime_columns else None)
        measure = chart.measure or (numeric[0] if numeric else None)
        if date_column is None or measure is None:
            return []
        require(date_column, datetime_columns)
        require(measure, numeric)
        trunc = {"day": "day", "month": "month", "year": "year"}[chart.period]
        query = sql.SQL(
            "SELECT DATE_TRUNC('{trunc}', {date_column}) AS label, "
            "SUM({measure}) AS value FROM ({base}) AS filtered "
            "WHERE {date_column} IS NOT NULL GROUP BY label ORDER BY label"
        ).format(
            trunc=sql.SQL(trunc),
            date_column=sql.Identifier(date_column),
            measure=sql.Identifier(measure),
            base=base_query,
        )
        return _execute_rows(conn, query, base_params)

    if chart.type == "scatter":
        x_column = chart.x or (numeric[0] if numeric else None)
        y_column = chart.y or (numeric[1] if len(numeric) > 1 else None)
        if x_column is None or y_column is None:
            return []
        require(x_column, numeric)
        require(y_column, numeric)
        query = sql.SQL(
            "SELECT {x} AS x, {y} AS y FROM ({base}) AS filtered "
            "WHERE {x} IS NOT NULL AND {y} IS NOT NULL LIMIT 3000"
        ).format(
            x=sql.Identifier(x_column),
            y=sql.Identifier(y_column),
            base=base_query,
        )
        return _execute_rows(conn, query, base_params)

    if chart.type == "histogram":
        measure = chart.measure or (numeric[0] if numeric else None)
        if measure is None:
            return []
        require(measure, numeric)
        query = sql.SQL(
            "SELECT {measure} AS value FROM ({base}) AS filtered "
            "WHERE {measure} IS NOT NULL LIMIT 5000"
        ).format(measure=sql.Identifier(measure), base=base_query)
        return _execute_rows(conn, query, base_params)

    return []


def _copy_chart(chart: ChartSpec, updates: dict[str, Any]) -> ChartSpec:
    model_copy = getattr(chart, "model_copy", None)
    if model_copy is not None:
        return model_copy(update=updates)
    return chart.copy(update=updates)


def _recommend_chart(columns, chart: ChartSpec) -> ChartSpec:
    def column_name(alias):
        return columns[alias][1].lower()

    categorical = [
        alias
        for alias, (_table, _column, data_type) in columns.items()
        if any(kind in data_type.lower() for kind in ("char", "text", "boolean", "enum"))
    ]
    numeric = [
        alias
        for alias, (_table, _column, data_type) in columns.items()
        if _is_numeric_type(data_type)
    ]
    dates = [
        alias
        for alias, (_table, _column, data_type) in columns.items()
        if _is_calendar_type(data_type)
    ]
    categorical.sort(
        key=lambda alias: (
            0 if re.search(r"status|category|type|region|country|state|segment|department|channel|priority|class", column_name(alias)) else 1,
            1 if re.search(r"description|comment|notes|address|email|url", column_name(alias)) else 0,
            alias,
        )
    )
    dates.sort(
        key=lambda alias: (
            0 if re.search(r"created|order|transaction|event", column_name(alias)) else 1,
            alias,
        )
    )
    numeric.sort(
        key=lambda alias: (
            1 if re.search(r"(^|_)(id|key)$", column_name(alias)) or column_name(alias).endswith("_id") else 0,
            0 if re.search(r"amount|price|cost|total|sales|revenue|quantity|qty|balance|value|score|rating|weight", column_name(alias)) else 1,
            alias,
        )
    )
    useful_numeric = [
        alias
        for alias in numeric
        if not (
            re.search(r"(^|_)(id|key)$", column_name(alias))
            or column_name(alias).endswith("_id")
        )
    ] or numeric
    country_categories = [
        alias
        for alias, (_table, name, data_type) in columns.items()
        if _is_country_column(name)
        and (
            _is_numeric_type(data_type)
            or any(kind in data_type.lower() for kind in ("char", "text", "enum"))
        )
    ]
    country_categories.sort(
        key=lambda alias: (
            1 if re.search(r"(?:^|_)(?:code|iso|id)(?:_|$)", column_name(alias)) else 0,
            alias,
        )
    )

    def preferred(value, candidates):
        return value if value in candidates else candidates[0] if candidates else None

    if country_categories:
        map_numeric = [
            alias
            for alias in numeric
            if alias not in country_categories
            and not (
                re.search(r"(^|_)(id|key)$", column_name(alias))
                or column_name(alias).endswith("_id")
            )
        ]
        return _copy_chart(
            chart,
            {
                "type": "map",
                "visualization": "map",
                "category": preferred(chart.category, country_categories),
                "measure": preferred(chart.measure, map_numeric),
                "aggregation": chart.aggregation if map_numeric else "count",
            },
        )

    if dates and useful_numeric:
        return _copy_chart(
            chart,
            {
                "type": "trend",
                "visualization": "line",
                "date_column": preferred(chart.date_column, dates),
                "measure": preferred(chart.measure, numeric),
            },
        )
    if categorical and useful_numeric:
        return _copy_chart(
            chart,
            {
                "type": "ranking",
                "visualization": "bar",
                "category": preferred(chart.category, categorical),
                "measure": preferred(chart.measure, numeric),
            },
        )
    if len(useful_numeric) > 1:
        x_column = preferred(chart.x, numeric)
        y_candidates = [alias for alias in numeric if alias != x_column]
        useful_y = [alias for alias in useful_numeric if alias != x_column]
        return _copy_chart(
            chart,
            {
                "type": "scatter",
                "visualization": "scatter",
                "x": x_column,
                "y": preferred(chart.y, useful_y or y_candidates),
            },
        )
    if categorical:
        return _copy_chart(
            chart,
            {
                "type": "distribution",
                "visualization": "donut",
                "category": preferred(chart.category, categorical),
            },
        )
    if useful_numeric:
        return _copy_chart(
            chart,
            {
                "type": "histogram",
                "visualization": "histogram",
                "measure": preferred(chart.measure, numeric),
            },
        )
    return _copy_chart(chart, {"type": "ranking", "visualization": "bar"})


@app.post("/api/analyze")
def analyze(request: AnalyzeRequest):
    try:
        with _database(request.session_id) as conn:
            details = _get_schema_details(conn, request.schema_name)
            _validate_tables(details, request.tables)
            base_query, parameters, columns = _build_query(
                details,
                request.schema_name,
                request.tables,
                request.filters,
                request.relationship_choices,
            )
            page_query = base_query + sql.SQL(" LIMIT %s OFFSET %s")
            page_parameters = parameters + [
                request.page_size,
                (request.page - 1) * request.page_size,
            ]
            rows = _execute_rows(conn, page_query, page_parameters)

            count_query = sql.SQL("SELECT COUNT(*) AS total FROM ({}) AS filtered").format(
                base_query
            )
            total = _execute_rows(conn, count_query, parameters)[0]["total"]

            numeric = [
                alias
                for alias, (_table, column, data_type) in columns.items()
                if _is_numeric_type(data_type)
                and not re.search(r"(?:^|_)(id|key)$", column, re.I)
            ]
            prioritized = [
                alias
                for alias in numeric
                if re.search(
                    r"(amount|price|cost|total|sales|revenue|value|fee)",
                    columns[alias][1],
                    re.I,
                )
            ] or numeric
            kpis = [{"label": "Filtered rows", "value": total}]
            aggregate_parts = []
            aggregate_operations = {}
            for index, alias in enumerate(prioritized[:4]):
                _table, column, _data_type = columns[alias]
                aggregate = "SUM" if re.search(
                    r"(amount|price|cost|total|sales|revenue|fee)",
                    column,
                    re.I,
                ) else "AVG"
                aggregate_operations[alias] = aggregate
                aggregate_parts.append(
                    sql.SQL("{}({}) AS {}").format(
                        sql.SQL(aggregate),
                        sql.Identifier(alias),
                        sql.Identifier(f"kpi_{index}"),
                    )
                )
            if aggregate_parts:
                aggregate_query = sql.SQL(
                    "SELECT {} FROM ({}) AS filtered"
                ).format(sql.SQL(", ").join(aggregate_parts), base_query)
                aggregate_values = _execute_rows(conn, aggregate_query, parameters)[0]
                for index, alias in enumerate(prioritized[:4]):
                    value = aggregate_values[f"kpi_{index}"]
                    if value is not None:
                        kpis.append(
                            {
                                "label": f"{aggregate_operations[alias]} {columns[alias][0]}.{columns[alias][1]}",
                                "value": value,
                            }
                        )

            chart = request.chart
            if chart.type == "auto":
                chart = _recommend_chart(columns, chart)
            chart_data = _chart_data(
                conn,
                base_query,
                parameters,
                columns,
                chart,
            )
            return jsonable_encoder(
                {
                    "rows": rows,
                    "total": total,
                    "page": request.page,
                    "page_size": request.page_size,
                    "kpis": kpis,
                    "columns": [
                        {
                            "name": alias,
                            "label": f"{table}.{column}",
                            "data_type": data_type,
                            "table": table,
                            "column": column,
                        }
                        for alias, (table, column, data_type) in columns.items()
                    ],
                    "chart_data": chart_data,
                    "chart_type": chart.type,
                    "chart_visualization": chart.visualization,
                    "chart_category": chart.category,
                    "chart_measure": chart.measure,
                    "chart_aggregation": chart.aggregation,
                }
            )
    except HTTPException:
        raise
    except psycopg2.Error as exc:
        raise HTTPException(status_code=400, detail=f"Analysis query failed: {exc}") from exc


@app.post("/api/export")
def export_data(request: ExportRequest):
    try:
        with _database(request.session_id) as conn:
            details = _get_schema_details(conn, request.schema_name)
            base_query, parameters, columns = _build_query(
                details,
                request.schema_name,
                request.tables,
                request.filters,
                request.relationship_choices,
            )
            headings = [
                f"{table}.{column}"
                for table, column, _data_type in columns.values()
            ]
    except HTTPException:
        raise
    except psycopg2.Error as exc:
        raise HTTPException(status_code=400, detail=f"Could not prepare export: {exc}") from exc

    def generate_csv():
        connection = _connection(request.session_id)
        try:
            with connection:
                with connection.cursor(name=f"export_{uuid.uuid4().hex}") as cursor:
                    cursor.execute(base_query, parameters)
                    buffer = io.StringIO()
                    writer = csv.writer(buffer)
                    writer.writerow(headings)
                    yield buffer.getvalue()
                    buffer.seek(0)
                    buffer.truncate(0)
                    while True:
                        batch = cursor.fetchmany(1000)
                        if not batch:
                            break
                        writer.writerows(batch)
                        yield buffer.getvalue()
                        buffer.seek(0)
                        buffer.truncate(0)
        finally:
            connection.close()

    safe_schema = re.sub(r"[^A-Za-z0-9._-]+", "-", request.schema_name)
    if request.format == "xlsx":
        if len(headings) > 16384:
            raise HTTPException(
                status_code=413,
                detail="Excel supports at most 16,384 columns. Export this view as CSV.",
            )

        with _database(request.session_id) as conn:
            count_query = sql.SQL(
                "SELECT COUNT(*) AS total FROM ({}) AS filtered"
            ).format(base_query)
            total = _execute_rows(conn, count_query, parameters)[0]["total"]
        if total > 1_048_575:
            raise HTTPException(
                status_code=413,
                detail="Excel supports up to 1,048,575 data rows per sheet. Export this view as CSV.",
            )

        def generate_xlsx():
            buffer = tempfile.SpooledTemporaryFile(max_size=10 * 1024 * 1024)
            connection = _connection(request.session_id)
            try:
                with connection:
                    with connection.cursor(name=f"export_{uuid.uuid4().hex}") as cursor:
                        cursor.execute(base_query, parameters)
                        workbook = Workbook(write_only=True)
                        sheet = workbook.create_sheet(title="Analysis")
                        sheet.append(headings)
                        while True:
                            batch = cursor.fetchmany(1000)
                            if not batch:
                                break
                            for row in batch:
                                sheet.append([_xlsx_value(value) for value in row])
                        workbook.save(buffer)
                buffer.seek(0)
                while True:
                    chunk = buffer.read(64 * 1024)
                    if not chunk:
                        break
                    yield chunk
            finally:
                connection.close()
                buffer.close()

        return StreamingResponse(
            generate_xlsx(),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={
                "Content-Disposition": f'attachment; filename="{safe_schema}-analysis.xlsx"'
            },
        )

    return StreamingResponse(
        generate_csv(),
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="{safe_schema}-analysis.csv"'
        },
    )


def _xlsx_value(value: Any):
    if value is None or isinstance(
        value, (str, int, float, bool, Decimal, date, datetime_time, timedelta)
    ):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).hex()
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, default=str, ensure_ascii=False)
    return str(value)


frontend_dist = Path(__file__).parent / "frontend" / "dist"
if frontend_dist.exists():
    app.mount("/assets", StaticFiles(directory=frontend_dist / "assets"), name="assets")

    @app.get("/")
    def frontend():
        return FileResponse(frontend_dist / "index.html")
