import unittest
from datetime import date
from decimal import Decimal

from fastapi import HTTPException
from psycopg2 import sql

from api import (
    AnalyzeRequest,
    ChartSpec,
    ConnectRequest,
    FilterSpec,
    _build_query,
    _chart_data,
    _foreign_key_target_names,
    _get_schema_details,
    _is_numeric_type,
    _joined_from,
    _normalize_connection_config,
    _relationship_pair_key,
    _relationship_value,
    _recommend_chart,
    _singular,
    _xlsx_value,
)


def flatten_sql(composable):
    if isinstance(composable, sql.Composed):
        return "".join(flatten_sql(part) for part in composable._wrapped)
    if isinstance(composable, sql.SQL):
        return composable.string
    return ""


class ApiHelperTests(unittest.TestCase):
    def test_numeric_type_matching_does_not_treat_interval_as_integer(self):
        self.assertTrue(_is_numeric_type("integer"))
        self.assertTrue(_is_numeric_type("double precision"))
        self.assertFalse(_is_numeric_type("interval"))

    def test_singular_table_and_reference_names_match(self):
        self.assertEqual(_singular("categories"), "category")
        self.assertEqual(_singular("category"), "category")

    def test_analysis_request_accepts_more_than_twelve_tables(self):
        request = AnalyzeRequest(
            session_id="session",
            schema="public",
            tables=[f"table_{index}" for index in range(14)],
        )
        self.assertEqual(len(request.tables), 14)

    def test_connection_config_trims_identity_fields_but_preserves_password(self):
        config = ConnectRequest(
            host=" localhost ",
            port=5433,
            database="olist ",
            username=" postgres ",
            password="  unchanged  ",
        )

        _normalize_connection_config(config)

        self.assertEqual(config.host, "localhost")
        self.assertEqual(config.database, "olist")
        self.assertEqual(config.username, "postgres")
        self.assertEqual(config.password, "  unchanged  ")

    def test_join_path_supports_more_than_twelve_selected_tables(self):
        tables = [f"table_{index}" for index in range(14)]
        relationships = [
            {
                "foreign_table": tables[index],
                "foreign_column": "next_id",
                "primary_table": tables[index + 1],
                "primary_column": "id",
                "kind": "foreign key",
            }
            for index in range(len(tables) - 1)
        ]

        join = _joined_from("public", tables, tables, relationships)

        self.assertEqual(flatten_sql(join).count("LEFT JOIN"), len(tables) - 1)

    def test_foreign_key_names_support_snake_case_and_camel_case(self):
        self.assertEqual(_foreign_key_target_names("product_id"), ["product"])
        self.assertEqual(_foreign_key_target_names("productId"), ["product"])
        self.assertEqual(_foreign_key_target_names("id_product"), ["id_product", "product"])
        self.assertEqual(_foreign_key_target_names("order_item_fk"), ["order_item", "item"])

    def test_join_path_can_include_an_unselected_bridge_table(self):
        relationships = [
            {
                "foreign_table": "orders",
                "foreign_column": "customer_id",
                "primary_table": "customers",
                "primary_column": "id",
                "kind": "foreign key",
            },
            {
                "foreign_table": "order_items",
                "foreign_column": "order_id",
                "primary_table": "orders",
                "primary_column": "id",
                "kind": "foreign key",
            },
        ]

        join = _joined_from(
            "sales",
            ["customers", "order_items"],
            ["customers", "orders", "order_items"],
            relationships,
        )

        self.assertEqual(flatten_sql(join).count("LEFT JOIN"), 2)

    def test_join_path_is_deterministic_for_multiple_shortest_paths(self):
        relationships = [
            {"foreign_table": "c", "foreign_column": "a_id", "primary_table": "d", "primary_column": "id", "kind": "foreign key"},
            {"foreign_table": "a", "foreign_column": "c_id", "primary_table": "c", "primary_column": "id", "kind": "foreign key"},
            {"foreign_table": "b", "foreign_column": "a_id", "primary_table": "d", "primary_column": "id", "kind": "foreign key"},
            {"foreign_table": "a", "foreign_column": "b_id", "primary_table": "b", "primary_column": "id", "kind": "foreign key"},
        ]
        join = _joined_from("public", ["a", "d"], ["a", "b", "c", "d"], relationships)

        def identifier_names(composable):
            if isinstance(composable, sql.Identifier):
                return list(composable._wrapped)
            if isinstance(composable, sql.Composed):
                return [
                    name
                    for part in composable._wrapped
                    for name in identifier_names(part)
                ]
            return []

        identifiers = identifier_names(join)
        self.assertIn("b", identifiers)
        self.assertNotIn("c", identifiers)
        self.assertEqual(flatten_sql(join).count("LEFT JOIN"), 2)

    def test_join_path_rejects_unrelated_tables(self):
        with self.assertRaises(HTTPException):
            _joined_from("public", ["customers", "events"], ["customers", "events"], [])

    def test_multiple_foreign_keys_require_an_explicit_join_choice(self):
        relationships = [
            {
                "foreign_table": "orders",
                "foreign_column": "billing_customer_id",
                "primary_table": "customers",
                "primary_column": "id",
                "kind": "foreign key",
            },
            {
                "foreign_table": "orders",
                "foreign_column": "shipping_customer_id",
                "primary_table": "customers",
                "primary_column": "id",
                "kind": "foreign key",
            },
        ]
        with self.assertRaises(HTTPException):
            _joined_from("public", ["orders", "customers"], ["orders", "customers"], relationships)

        selected_relationship = relationships[1]
        chosen = {
            _relationship_pair_key(selected_relationship): _relationship_value(
                selected_relationship
            )
        }
        join = _joined_from(
            "public",
            ["orders", "customers"],
            ["orders", "customers"],
            relationships,
            chosen,
        )
        self.assertEqual(flatten_sql(join).count("LEFT JOIN"), 1)

    def test_composite_foreign_key_is_one_join_with_all_key_columns(self):
        relationship = {
            "foreign_table": "orders",
            "foreign_column": "region_id",
            "foreign_columns": ["region_id", "customer_id"],
            "primary_table": "customers",
            "primary_column": "region_id",
            "primary_columns": ["region_id", "customer_id"],
            "kind": "foreign key",
        }
        join = _joined_from(
            "public",
            ["orders", "customers"],
            ["orders", "customers"],
            [relationship],
        )
        self.assertEqual(flatten_sql(join).count("LEFT JOIN"), 1)
        self.assertIn(" AND ", flatten_sql(join))

    def test_timestamp_range_includes_the_entire_end_date(self):
        details = {
            "tables": [
                {
                    "name": "events",
                    "columns": [
                        {
                            "column_name": "created_at",
                            "data_type": "timestamp without time zone",
                            "udt_name": "timestamp",
                            "is_enum": False,
                        }
                    ],
                }
            ],
            "relationships": [],
        }

        _query, parameters, _columns = _build_query(
            details,
            "public",
            ["events"],
            {
                "field_0": FilterSpec(
                    type="range",
                    minimum="2026-02-01",
                    maximum="2026-02-28",
                )
            },
        )

        self.assertEqual(parameters, ["2026-02-01", "2026-03-01"])

    def test_excel_export_serializes_postgres_complex_values(self):
        self.assertEqual(_xlsx_value(Decimal("12.50")), Decimal("12.50"))
        self.assertEqual(_xlsx_value(date(2026, 2, 1)), date(2026, 2, 1))
        self.assertEqual(_xlsx_value({"status": "active"}), '{"status": "active"}')
        self.assertEqual(_xlsx_value(b"\x00\xff"), "00ff")

    def test_schema_relationships_match_referenced_key_column_positions(self):
        class Cursor:
            rows = []

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return None

            def execute(self, query, _parameters=None):
                if "FROM information_schema.schemata" in query:
                    self.rows = [("public",)]
                elif "FROM information_schema.tables" in query:
                    self.rows = [
                        {"table_name": "customers"},
                        {"table_name": "orders"},
                    ]
                elif "FROM information_schema.columns" in query:
                    self.rows = []
                elif "tc.constraint_type = 'FOREIGN KEY'" in query:
                    if "ccu.ordinal_position" in query:
                        raise AssertionError("constraint_column_usage has no ordinal_position")
                    if "rku.ordinal_position = kcu.position_in_unique_constraint" not in query:
                        raise AssertionError("Foreign-key columns must match referenced-key positions")
                    self.rows = [
                        {
                            "constraint_catalog": "test_db",
                            "constraint_schema": "public",
                            "constraint_name": "orders_billing_customer_fk",
                            "constraint_ordinal": 1,
                            "foreign_table": "orders",
                            "foreign_column": "billing_region_id",
                            "primary_table": "customers",
                            "primary_column": "region_id",
                        },
                        {
                            "constraint_catalog": "test_db",
                            "constraint_schema": "public",
                            "constraint_name": "orders_billing_customer_fk",
                            "constraint_ordinal": 2,
                            "foreign_table": "orders",
                            "foreign_column": "billing_customer_id",
                            "primary_table": "customers",
                            "primary_column": "customer_id",
                        },
                    ]
                elif "tc.constraint_type = 'PRIMARY KEY'" in query:
                    self.rows = []
                elif "FROM pg_class c" in query:
                    self.rows = []
                else:
                    raise AssertionError(f"Unexpected schema discovery query: {query}")

            def fetchall(self):
                return self.rows

        class Connection:
            def cursor(self, **_kwargs):
                return Cursor()

        details = _get_schema_details(Connection(), "public")
        self.assertEqual(
            details["relationships"][0]["foreign_columns"],
            ["billing_region_id", "billing_customer_id"],
        )
        self.assertEqual(details["relationships"][0]["primary_columns"], ["region_id", "customer_id"])

    def test_schema_relationships_infer_camel_case_foreign_key_columns(self):
        class Cursor:
            rows = []

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return None

            def execute(self, query, _parameters=None):
                if "FROM information_schema.schemata" in query:
                    self.rows = [("public",)]
                elif "FROM information_schema.tables" in query:
                    self.rows = [{"table_name": "orderItems"}, {"table_name": "ProductCatalog"}]
                elif "FROM information_schema.columns" in query:
                    self.rows = [
                        {"table_name": "orderItems", "column_name": "productCatalogId", "data_type": "bigint", "udt_name": "int8", "is_nullable": "YES"},
                        {"table_name": "ProductCatalog", "column_name": "id", "data_type": "bigint", "udt_name": "int8", "is_nullable": "NO"},
                    ]
                elif "tc.constraint_type = 'FOREIGN KEY'" in query:
                    self.rows = []
                elif "tc.constraint_type = 'PRIMARY KEY'" in query:
                    self.rows = [{"table_name": "ProductCatalog", "column_name": "id"}]
                elif "FROM pg_class c" in query:
                    self.rows = []
                else:
                    raise AssertionError(f"Unexpected schema discovery query: {query}")

            def fetchall(self):
                return self.rows

            def fetchone(self):
                return None

        class Connection:
            def cursor(self, **_kwargs):
                return Cursor()

        details = _get_schema_details(Connection(), "public")
        self.assertEqual(len(details["relationships"]), 1)
        self.assertEqual(details["relationships"][0]["foreign_table"], "orderItems")
        self.assertEqual(details["relationships"][0]["foreign_column"], "productCatalogId")
        self.assertEqual(details["relationships"][0]["primary_table"], "ProductCatalog")

    def test_auto_chart_prefers_a_date_trend_then_a_numeric_comparison(self):
        columns = {
            "field_0": ("orders", "created_at", "timestamp without time zone"),
            "field_1": ("orders", "total", "numeric"),
            "field_2": ("orders", "status", "text"),
        }
        recommendation = _recommend_chart(columns, ChartSpec())
        self.assertEqual(recommendation.type, "trend")
        self.assertEqual(recommendation.visualization, "line")
        self.assertEqual(recommendation.date_column, "field_0")
        self.assertEqual(recommendation.measure, "field_1")

        recommendation = _recommend_chart(
            {
                "field_0": ("orders", "order_id", "bigint"),
                "field_1": ("orders", "description", "text"),
                "field_2": ("orders", "status", "text"),
                "field_3": ("orders", "total_amount", "numeric"),
            },
            ChartSpec(),
        )
        self.assertEqual(recommendation.type, "ranking")
        self.assertEqual(recommendation.visualization, "bar")
        self.assertEqual(recommendation.category, "field_2")
        self.assertEqual(recommendation.measure, "field_3")

    def test_auto_chart_recommends_country_map_for_text_and_numeric_iso_fields(self):
        recommendation = _recommend_chart(
            {
                "field_0": ("orders", "ship_country", "text"),
                "field_1": ("orders", "total_amount", "numeric"),
                "field_2": ("orders", "country_code", "integer"),
            },
            ChartSpec(),
        )
        self.assertEqual((recommendation.type, recommendation.visualization), ("map", "map"))
        self.assertEqual(recommendation.category, "field_0")
        self.assertEqual(recommendation.measure, "field_1")

        recommendation = _recommend_chart(
            {"field_0": ("orders", "country_code", "integer")},
            ChartSpec(),
        )
        self.assertEqual(recommendation.aggregation, "count")

    def test_map_chart_aggregates_country_values_without_top_twenty_limit(self):
        class Cursor:
            query = None

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return None

            def execute(self, query, _parameters=None):
                self.query = query

            def fetchall(self):
                return [{"label": "US", "value": 12}]

        class Connection:
            def __init__(self):
                self.cursor_instance = Cursor()

            def cursor(self, **_kwargs):
                return self.cursor_instance

        connection = Connection()
        rows = _chart_data(
            connection,
            sql.SQL("SELECT *"),
            [],
            {
                "field_0": ("orders", "country", "text"),
                "field_1": ("orders", "total_amount", "numeric"),
            },
            ChartSpec(
                type="map",
                visualization="map",
                category="field_0",
                measure="field_1",
                aggregation="sum",
            ),
        )

        self.assertEqual(rows, [{"label": "US", "value": 12}])
        self.assertIn("LIMIT 300", flatten_sql(connection.cursor_instance.query))
        self.assertIn("SUM(", flatten_sql(connection.cursor_instance.query))
        self.assertIn("IS NOT NULL", flatten_sql(connection.cursor_instance.query))

    def test_auto_chart_falls_back_to_distribution_histogram_or_scatter(self):
        recommendation = _recommend_chart(
            {"field_0": ("users", "status", "text")},
            ChartSpec(),
        )
        self.assertEqual((recommendation.type, recommendation.visualization), ("distribution", "donut"))

        recommendation = _recommend_chart(
            {"field_0": ("orders", "total", "numeric")},
            ChartSpec(),
        )
        self.assertEqual((recommendation.type, recommendation.visualization), ("histogram", "histogram"))

        recommendation = _recommend_chart(
            {
                "field_0": ("measurements", "height", "numeric"),
                "field_1": ("measurements", "weight", "numeric"),
            },
            ChartSpec(),
        )
        self.assertEqual((recommendation.type, recommendation.visualization), ("scatter", "scatter"))


if __name__ == "__main__":
    unittest.main()
