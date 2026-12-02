import itertools
import os
import re
from datetime import date, timedelta
from decimal import Decimal
from io import BytesIO

import pandas as pd
import psycopg2
import plotly.express as px
import streamlit as st

try:
    from st_aggrid import AgGrid, GridOptionsBuilder
    AGGRID_AVAILABLE = True
except ImportError:
    AGGRID_AVAILABLE = False


st.set_page_config(
    page_title="SnapSchema",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #172b3a;
        --muted: #647887;
        --line: #e2e9ed;
        --accent: #167d78;
        --surface: #ffffff;
    }
    .stApp { background: #f4f7f8; color: var(--ink); }
    .block-container { max-width: 1540px; padding-top: 1.2rem; padding-bottom: 3rem; }
    [data-testid="stSidebar"] { background: #f9fbfb; border-right: 1px solid var(--line); }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] label { color: #344b59; }
    [data-testid="stSidebar"] [data-testid="stTextInput"] input,
    [data-testid="stSidebar"] [data-testid="stSelectbox"] [role="combobox"] {
        background: #ffffff; color: var(--ink); border-color: var(--line); border-radius: 9px;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button {
        border-radius: 9px; color: #ffffff; font-weight: 650;
    }
    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 12px;
        padding: 14px 16px;
        box-shadow: 0 2px 8px rgba(23,43,58,.035);
    }
    [data-testid="stMetricLabel"] { color: var(--muted); font-weight: 600; }
    [data-testid="stMetricValue"] { color: var(--ink); }
    .hero {
        border: 1px solid #dce8e7;
        border-radius: 14px;
        padding: 24px 28px;
        margin-bottom: 18px;
        color: var(--ink);
        background: linear-gradient(110deg, #ffffff 0%, #f1f8f7 100%);
    }
    .hero h1 { margin: 3px 0 0; font-size: 30px; letter-spacing: -.025em; }
    .hero p { margin: 6px 0 0; color: var(--muted); font-size: 15px; }
    .status-pill {
        display: inline-block; border-radius: 999px; padding: 5px 10px;
        background: #e5f4f0; color: #17685f; font-size: 12px; font-weight: 650;
    }
    .eyebrow { color: var(--accent); font-size: 11px; font-weight: 750; letter-spacing: .12em; }
    [data-testid="stTabs"] button { font-weight: 600; }
    [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
        border: 1px solid var(--line); border-radius: 12px; overflow: hidden;
        background: #ffffff;
    }
    div[data-testid="stExpander"] { border-color: var(--line); border-radius: 10px; }
    h2, h3 { letter-spacing: -.015em; }
    </style>
    """,
    unsafe_allow_html=True,
)


DEFAULTS = {
    "connected": False,
    "connection": {},
    "schemas": [],
    "schema": "public",
    "tables": [],
    "relationships": [],
    "single_filters": {},
    "cross_filters": {},
    "single_page": 1,
    "cross_page": 1,
    "single_page_size": 50,
    "cross_page_size": 50,
    "active_data": pd.DataFrame(),
    "active_source": "",
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


def quote_identifier(value):
    return '"' + str(value).replace('"', '""') + '"'


def quote_value(value):
    return psycopg2.extensions.adapt(value).getquoted().decode("utf-8")


def connection_values():
    env_host = os.getenv("PGHOST", "localhost")
    env_db = os.getenv("PGDATABASE", "")
    env_user = os.getenv("PGUSER", "postgres")
    env_port = os.getenv("PGPORT", "5433")
    env_password = os.getenv("PGPASSWORD", "")
    return env_host, env_db, env_user, env_password, env_port


def get_connection(details):
    return psycopg2.connect(
        host=details["host"],
        dbname=details["dbname"],
        user=details["user"],
        password=details["password"],
        port=details["port"],
        connect_timeout=5,
    )


@st.cache_data(ttl=300)
def test_connection(details):
    try:
        with get_connection(details) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT current_database(), version()")
                return True, cur.fetchone()
    except Exception as exc:
        return False, str(exc)


@st.cache_data(ttl=300)
def get_schemas(details):
    with get_connection(details) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT schema_name
                FROM information_schema.schemata
                WHERE schema_name NOT IN ('pg_catalog','information_schema')
                  AND schema_name NOT LIKE 'pg_toast%'
                ORDER BY schema_name
                """
            )
            return [row[0] for row in cur.fetchall()]


@st.cache_data(ttl=300)
def get_tables(details, schema):
    with get_connection(details) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = %s AND table_type = 'BASE TABLE'
                ORDER BY table_name
                """,
                (schema,),
            )
            return [row[0] for row in cur.fetchall()]


@st.cache_data(ttl=300)
def get_table_schema(details, table, schema):
    with get_connection(details) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT column_name, data_type
                FROM information_schema.columns
                WHERE table_schema = %s AND table_name = %s
                ORDER BY ordinal_position
                """,
                (schema, table),
            )
            return {row[0]: row[1] for row in cur.fetchall()}


@st.cache_data(ttl=300)
def get_foreign_keys(details, schema):
    with get_connection(details) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    tc.table_name,
                    kcu.column_name,
                    ccu.table_name,
                    ccu.column_name
                FROM information_schema.table_constraints tc
                JOIN information_schema.key_column_usage kcu
                  ON tc.constraint_name = kcu.constraint_name
                 AND tc.constraint_schema = kcu.constraint_schema
                JOIN information_schema.constraint_column_usage ccu
                  ON tc.constraint_name = ccu.constraint_name
                 AND tc.constraint_schema = ccu.constraint_schema
                WHERE tc.constraint_type = 'FOREIGN KEY'
                  AND tc.table_schema = %s
                """,
                (schema,),
            )
            return [
                {
                    "foreign_table": row[0],
                    "foreign_column": row[1],
                    "primary_table": row[2],
                    "primary_column": row[3],
                }
                for row in cur.fetchall()
            ]


@st.cache_data(ttl=300)
def get_row_counts(details, tables, schema):
    counts = {}
    with get_connection(details) as conn:
        with conn.cursor() as cur:
            for table in tables:
                cur.execute(
                    f"SELECT COUNT(*) FROM {quote_identifier(schema)}.{quote_identifier(table)}"
                )
                counts[table] = cur.fetchone()[0]
    return counts


def detect_relationships(details, tables, schema):
    relationships = [
        relationship
        for relationship in get_foreign_keys(details, schema)
        if relationship["foreign_table"] in tables
        and relationship["primary_table"] in tables
    ]
    existing = {
        (rel["foreign_table"], rel["foreign_column"], rel["primary_table"], rel["primary_column"])
        for rel in relationships
    }
    schemas = {table: get_table_schema(details, table, schema) for table in tables}
    for first, second in itertools.combinations(tables, 2):
        for column in set(schemas[first]).intersection(schemas[second]):
            if (
                "id" in column.lower()
                or column.lower().endswith("_id")
                or column.lower().startswith("id")
            ):
                pair = (first, column, second, column)
                reverse = (second, column, first, column)
                if pair not in existing and reverse not in existing:
                    relationships.append(
                        {
                            "foreign_table": first,
                            "foreign_column": column,
                            "primary_table": second,
                            "primary_column": column,
                        }
                    )
                    existing.add(pair)
    return relationships


@st.cache_data(ttl=300)
def load_query(details, query):
    try:
        with get_connection(details) as conn:
            df = pd.read_sql(query, conn)
        for column in df.columns:
            if "date" in column.lower() or "time" in column.lower():
                df[column] = pd.to_datetime(df[column], errors="coerce")
        return df
    except Exception as exc:
        st.error(f"Unable to execute query: {exc}")
        return pd.DataFrame()


def is_numeric(dtype):
    text = str(dtype).lower()
    return any(term in text for term in ("int", "numeric", "decimal", "float", "double", "real"))


def is_datetime(dtype):
    text = str(dtype).lower()
    return "date" in text or "time" in text


def is_categorical(dtype):
    text = str(dtype).lower()
    return any(term in text for term in ("char", "text", "boolean"))


def filter_ui(df, schema_map, key_prefix):
    if df.empty:
        return {}
    state_key = f"{key_prefix}_filters"
    active = {}
    columns = st.columns(3)
    for index, (column, dtype) in enumerate(sorted(schema_map.items())):
        with columns[index % 3]:
            series = df.get(column)
            if series is None:
                continue
            if len(series.dropna()) == 0:
                continue

            if is_categorical(dtype) or pd.api.types.is_object_dtype(series):
                options = sorted(series.dropna().astype(str).unique().tolist())[:200]
                if len(options) <= 1:
                    continue
                selected = st.multiselect(
                    column.replace("_", " ").title(),
                    options,
                    key=f"{key_prefix}_{column}",
                )
                if selected:
                    active[column] = {"type": "list", "values": selected}
            elif is_numeric(dtype):
                numeric = pd.to_numeric(series, errors="coerce").dropna()
                if numeric.empty:
                    continue
                minimum, maximum = float(numeric.min()), float(numeric.max())
                if minimum == maximum:
                    continue
                selected = st.slider(
                    column.replace("_", " ").title(),
                    minimum,
                    maximum,
                    (minimum, maximum),
                    key=f"{key_prefix}_{column}",
                )
                if selected != (minimum, maximum):
                    active[column] = {"type": "range", "min": selected[0], "max": selected[1]}
            elif is_datetime(dtype):
                dates = pd.to_datetime(series, errors="coerce").dropna()
                if dates.empty:
                    continue
                minimum, maximum = dates.min().date(), dates.max().date()
                if minimum == maximum:
                    continue
                selected = st.date_input(
                    column.replace("_", " ").title(),
                    (minimum, maximum),
                    min_value=minimum,
                    max_value=maximum,
                    key=f"{key_prefix}_{column}",
                )
                if isinstance(selected, tuple) and len(selected) == 2:
                    if selected != (minimum, maximum):
                        active[column] = {"type": "range", "min": selected[0], "max": selected[1]}
    st.session_state[state_key] = active
    return active


def build_where(table, filters, schema_map, column_sources):
    clauses = []
    for alias, condition in filters.items():
        source = column_sources.get(alias)
        if source is None or source[0] != table:
            continue
        column = source[1]
        dtype = schema_map.get(alias)
        qualified = f"{quote_identifier(table)}.{quote_identifier(column)}"
        if condition["type"] == "range":
            minimum, maximum = condition["min"], condition["max"]
            if is_datetime(dtype) and isinstance(minimum, date):
                end_exclusive = maximum + timedelta(days=1)
                clauses.append(
                    f"{qualified} >= {quote_value(minimum.isoformat())} "
                    f"AND {qualified} < {quote_value(end_exclusive.isoformat())}"
                )
            else:
                clauses.append(
                    f"{qualified} BETWEEN {quote_value(minimum)} AND {quote_value(maximum)}"
                )
        elif condition["type"] == "list":
            values = ", ".join(quote_value(value) for value in condition["values"])
            clauses.append(f"{qualified} IN ({values})")
    return " AND ".join(clauses)


def build_join(tables, relationships, schema):
    if not tables:
        return ""
    joined = {tables[0]}
    remaining = list(tables[1:])
    joins = []
    while remaining:
        progress = False
        for rel in relationships:
            left = rel["primary_table"]
            right = rel["foreign_table"]
            if left in joined and right in remaining:
                joins.append(
                    f"LEFT JOIN {quote_identifier(schema)}.{quote_identifier(right)} "
                    f"ON {quote_identifier(left)}.{quote_identifier(rel['primary_column'])} "
                    f"= {quote_identifier(right)}.{quote_identifier(rel['foreign_column'])}"
                )
                joined.add(right)
                remaining.remove(right)
                progress = True
                break
            if right in joined and left in remaining:
                joins.append(
                    f"LEFT JOIN {quote_identifier(schema)}.{quote_identifier(left)} "
                    f"ON {quote_identifier(right)}.{quote_identifier(rel['foreign_column'])} "
                    f"= {quote_identifier(left)}.{quote_identifier(rel['primary_column'])}"
                )
                joined.add(left)
                remaining.remove(left)
                progress = True
                break
        if not progress:
            return None
    return " ".join(joins)


@st.cache_data(ttl=300)
def count_query(details, base_query):
    return int(load_scalar(details, f"SELECT COUNT(*) FROM ({base_query}) AS filtered"))


@st.cache_data(ttl=300)
def load_scalar(details, query):
    with get_connection(details) as conn:
        with conn.cursor() as cur:
            cur.execute(query)
            value = cur.fetchone()
            return value[0] if value else 0


def generate_kpis(details, base_query, schema_map):
    numeric_aliases = [
        alias
        for alias, dtype in schema_map.items()
        if is_numeric(dtype)
        and not re.search(r"(?:^|_)(id|key)$", alias, re.I)
    ]
    prioritized = [
        alias
        for alias in numeric_aliases
        if re.search(r"(amount|price|cost|total|sales|revenue|value|fee)", alias, re.I)
    ] or numeric_aliases
    kpis = {"Rows": count_query(details, base_query)}
    for alias in prioritized[:4]:
        aggregate = "SUM" if re.search(r"(amount|price|cost|total|sales|revenue|fee)", alias, re.I) else "AVG"
        value = load_scalar(
            details,
            f"SELECT {aggregate}(sub.{quote_identifier(alias)}) FROM ({base_query}) AS sub",
        )
        if value is not None:
            label = alias.replace("_", " ").title()
            kpis[f"{aggregate} {label}"] = value
    return kpis


def render_kpis(kpis):
    if not kpis:
        st.info("No KPIs are available for this view.")
        return
    columns = st.columns(min(len(kpis), 5))
    for index, (label, value) in enumerate(kpis.items()):
        with columns[index % len(columns)]:
            if isinstance(value, (int, float, Decimal)):
                display = f"{value:,.2f}" if isinstance(value, (float, Decimal)) else f"{value:,}"
            else:
                display = str(value)
            st.metric(label, display)


def smart_visualization(details, base_query, schema_map, key_prefix):
    numeric = [alias for alias, dtype in schema_map.items() if is_numeric(dtype)]
    categorical = [alias for alias, dtype in schema_map.items() if is_categorical(dtype)]
    datetime = [alias for alias, dtype in schema_map.items() if is_datetime(dtype)]
    options = []
    if categorical and numeric:
        options.append("Category ranking")
    if categorical:
        options.append("Category distribution")
    if datetime and numeric:
        options.append("Time trend")
    if len(numeric) >= 2:
        options.append("Relationship scatter")
    if numeric:
        options.append("Value distribution")
    if not options:
        st.info("No suitable columns for automatic visualizations.")
        return

    chart_type = st.segmented_control(
        "Choose a view",
        options,
        key=f"{key_prefix}_chart",
    )
    if chart_type is None:
        chart_type = options[0]

    if chart_type == "Category ranking":
        category = st.selectbox("Category", categorical, key=f"{key_prefix}_rank_cat")
        aggregation = st.selectbox(
            "Aggregation",
            ["Sum", "Average", "Row count"],
            key=f"{key_prefix}_rank_aggregation",
        )
        if aggregation == "Row count":
            aggregate_sql = "COUNT(*)"
        else:
            value = st.selectbox("Measure", numeric, key=f"{key_prefix}_rank_num")
            aggregate_sql = (
                f"SUM({quote_identifier(value)})"
                if aggregation == "Sum"
                else f"AVG({quote_identifier(value)})"
            )
        df = load_query(
            details,
            f"SELECT {quote_identifier(category)}, {aggregate_sql} AS value "
            f"FROM ({base_query}) AS sub GROUP BY {quote_identifier(category)} "
            "ORDER BY value DESC LIMIT 25",
        )
        if not df.empty:
            fig = px.bar(
                df,
                x="value",
                y=category,
                orientation="h",
                text_auto=".2s",
                color="value",
                color_continuous_scale=["#d9eeeb", "#53aaa0", "#17685f"],
            )
            fig.update_layout(
                template="plotly_white",
                height=390,
                coloraxis_showscale=False,
                margin=dict(l=12, r=12, t=24, b=12),
                xaxis_title=aggregation,
                yaxis_title=None,
                font=dict(color="#344b59"),
            )
            st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Category distribution":
        category = st.selectbox("Category", categorical, key=f"{key_prefix}_dist_cat")
        df = load_query(
            details,
            f"SELECT {quote_identifier(category)} AS category, COUNT(*) AS count "
            f"FROM ({base_query}) AS sub GROUP BY {quote_identifier(category)} "
            "ORDER BY count DESC LIMIT 20",
        )
        if not df.empty:
            fig = px.pie(
                df,
                names="category",
                values="count",
                hole=.58,
                color_discrete_sequence=[
                    "#167d78",
                    "#53aaa0",
                    "#a4d5ce",
                    "#d9eeeb",
                    "#506d78",
                ],
            )
            fig.update_layout(
                template="plotly_white",
                height=390,
                margin=dict(l=12, r=12, t=24, b=12),
                font=dict(color="#344b59"),
            )
            st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Time trend":
        date_col = st.selectbox("Date / time", datetime, key=f"{key_prefix}_trend_date")
        value = st.selectbox("Measure", numeric, key=f"{key_prefix}_trend_num")
        periods = ["Daily", "Monthly", "Yearly"]
        period = st.segmented_control(
            "Period",
            periods,
            key=f"{key_prefix}_period",
        )
        if period not in periods:
            period = periods[0]
        trunc = {"Daily": "day", "Monthly": "month", "Yearly": "year"}[period]
        df = load_query(
            details,
            f"SELECT DATE_TRUNC('{trunc}', {quote_identifier(date_col)}) AS period, "
            f"SUM({quote_identifier(value)}) AS value "
            f"FROM ({base_query}) AS sub WHERE {quote_identifier(date_col)} IS NOT NULL "
            "GROUP BY period ORDER BY period",
        )
        if not df.empty:
            fig = px.area(df, x="period", y="value", markers=True)
            fig.update_traces(line_color="#167d78", fillcolor="rgba(22,125,120,.12)")
            fig.update_layout(
                template="plotly_white",
                height=390,
                margin=dict(l=12, r=12, t=24, b=12),
                xaxis_title=period,
                yaxis_title=f"Sum of {value}",
                font=dict(color="#344b59"),
            )
            st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Relationship scatter":
        x_col = st.selectbox("X axis", numeric, key=f"{key_prefix}_scatter_x")
        y_options = [column for column in numeric if column != x_col]
        y_col = st.selectbox("Y axis", y_options, key=f"{key_prefix}_scatter_y")
        df = load_query(
            details,
            f"SELECT {quote_identifier(x_col)}, {quote_identifier(y_col)} "
            f"FROM ({base_query}) AS sub LIMIT 10000",
        )
        if not df.empty:
            fig = px.scatter(df, x=x_col, y=y_col, opacity=.65)
            fig.update_traces(marker_color="#167d78")
            fig.update_layout(
                template="plotly_white",
                height=390,
                margin=dict(l=12, r=12, t=24, b=12),
                font=dict(color="#344b59"),
            )
            st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Value distribution":
        value = st.selectbox("Numeric column", numeric, key=f"{key_prefix}_hist_value")
        df = load_query(
            details,
            f"SELECT {quote_identifier(value)} FROM ({base_query}) AS sub LIMIT 10000",
        )
        if not df.empty:
            fig = px.histogram(df, x=value, nbins=30, color_discrete_sequence=["#167d78"])
            fig.update_layout(
                template="plotly_white",
                height=390,
                margin=dict(l=12, r=12, t=24, b=12),
                font=dict(color="#344b59"),
            )
            st.plotly_chart(fig, use_container_width=True)


def paged_query(base_query, page_size, page_number):
    offset = (page_number - 1) * page_size
    return f"{base_query} LIMIT {page_size} OFFSET {offset}"


def render_data_grid(df, key):
    if AGGRID_AVAILABLE:
        builder = GridOptionsBuilder.from_dataframe(df)
        builder.configure_default_column(filter=True, resizable=True, sortable=True)
        builder.configure_pagination(enabled=True, paginationAutoPageSize=True)
        builder.configure_side_bar()
        AgGrid(
            df,
            gridOptions=builder.build(),
            height=400,
            theme="alpine",
            key=key,
        )
    else:
        st.dataframe(df, use_container_width=True, hide_index=True)


def render_single_table_analysis(details, schema, tables):
    selected = st.selectbox("Table", tables)
    if not selected:
        return

    table_schema = get_table_schema(details, selected, schema)
    aliased_schema = {
        f"{selected}_{column}": dtype
        for column, dtype in table_schema.items()
    }
    single_column_sources = {
        f"{selected}_{column}": (selected, column)
        for column in table_schema
    }
    select_columns = ", ".join(
        f"{quote_identifier(selected)}.{quote_identifier(column)} "
        f"AS {quote_identifier(f'{selected}_{column}')}"
        for column in table_schema
    )
    base_from = (
        f"{select_columns} FROM {quote_identifier(schema)}.{quote_identifier(selected)}"
    )
    sample = load_query(details, f"SELECT {base_from} LIMIT 1000")

    with st.expander("Dynamic filters", expanded=True):
        active_filters = filter_ui(
            sample,
            aliased_schema,
            f"single_{selected}",
        )
    clauses = build_where(
        selected,
        active_filters,
        aliased_schema,
        single_column_sources,
    )
    base_query = f"SELECT {base_from}"
    if clauses:
        base_query += f" WHERE {clauses}"

    total = count_query(details, base_query)
    c1, c2 = st.columns([1, 4])
    with c1:
        page_size = st.selectbox(
            "Rows",
            [25, 50, 100, 500],
            index=[25, 50, 100, 500].index(st.session_state.single_page_size),
            key="single_rows",
        )
    with c2:
        total_pages = max(1, (total + page_size - 1) // page_size)
        st.session_state.single_page = min(
            max(1, st.session_state.single_page),
            total_pages,
        )
        page = st.number_input(
            "Page",
            1,
            total_pages,
            st.session_state.single_page,
            key="single_page",
        )
    st.session_state.single_page_size = page_size

    df = load_query(details, paged_query(base_query, page_size, page))
    kpis = generate_kpis(details, base_query, aliased_schema)

    st.markdown("### Performance overview")
    render_kpis(kpis)

    left, right = st.columns([1.1, .9])
    with left:
        st.markdown("### Data preview")
        st.caption(f"{total:,} filtered rows")
        render_data_grid(df, f"single_grid_{selected}")
    with right:
        st.markdown("### Smart insights")
        if df.empty:
            st.info("No rows match the current filters.")
        else:
            smart_visualization(
                details,
                base_query,
                aliased_schema,
                f"single_{selected}",
            )

    st.session_state.active_data = load_query(details, base_query)
    st.session_state.active_source = selected


def render_cross_table_analysis(details, schema, tables, relationships):
    if not relationships:
        st.info("No foreign-key or inferred ID relationships are available in this schema.")
        return

    st.markdown("### Build a related-table view")
    st.caption(
        "Choose tables that share a relationship. Tables without a join path "
        "are excluded rather than silently producing incomplete results."
    )
    first_relationship = relationships[0]
    default_tables = [
        table
        for table in (
            first_relationship["primary_table"],
            first_relationship["foreign_table"],
        )
        if table in tables
    ]
    selected_tables = st.multiselect(
        "Tables to include",
        tables,
        default=default_tables,
        key="cross_tables",
        help="Choose two or more related tables. Detected relationships are used to join them.",
    )
    if len(selected_tables) < 2:
        st.info("Select at least two tables to configure a cross-table analysis.")
        return

    joins = build_join(selected_tables, relationships, schema)
    if joins is None:
        st.warning(
            "These tables do not form one connected join path. Select tables "
            "that are linked by the detected relationships."
        )
        with st.expander("Detected join paths"):
            relationship_rows = [
                {
                    "From table": rel["foreign_table"],
                    "Column": rel["foreign_column"],
                    "To table": rel["primary_table"],
                    "Column ": rel["primary_column"],
                }
                for rel in relationships
            ]
            st.dataframe(
                pd.DataFrame(relationship_rows),
                use_container_width=True,
                hide_index=True,
            )
        return

    all_columns = []
    full_schema = {}
    cross_column_sources = {}
    for table in selected_tables:
        table_schema = get_table_schema(details, table, schema)
        for column, dtype in table_schema.items():
            alias = f"{table}_{column}"
            all_columns.append(
                f"{quote_identifier(table)}.{quote_identifier(column)} "
                f"AS {quote_identifier(alias)}"
            )
            full_schema[alias] = dtype
            cross_column_sources[alias] = (table, column)

    sample_query = (
        f"SELECT {', '.join(all_columns)} "
        f"FROM {quote_identifier(schema)}.{quote_identifier(selected_tables[0])} "
        f"{joins} LIMIT 1000"
    )
    sample = load_query(details, sample_query)
    with st.expander("Dynamic filters", expanded=True):
        active_filters = filter_ui(sample, full_schema, "cross")

    clauses = []
    for table in selected_tables:
        clause = build_where(
            table,
            active_filters,
            full_schema,
            cross_column_sources,
        )
        if clause:
            clauses.append(clause)

    base_query = (
        f"SELECT {', '.join(all_columns)} "
        f"FROM {quote_identifier(schema)}.{quote_identifier(selected_tables[0])} "
        f"{joins}"
    )
    if clauses:
        base_query += " WHERE " + " AND ".join(clauses)

    total = count_query(details, base_query)
    c1, c2 = st.columns([1, 4])
    with c1:
        page_size = st.selectbox(
            "Rows",
            [25, 50, 100, 500],
            index=[25, 50, 100, 500].index(st.session_state.cross_page_size),
            key="cross_rows",
        )
    with c2:
        total_pages = max(1, (total + page_size - 1) // page_size)
        st.session_state.cross_page = min(
            max(1, st.session_state.cross_page),
            total_pages,
        )
        page = st.number_input(
            "Page",
            1,
            total_pages,
            st.session_state.cross_page,
            key="cross_page",
        )

    df = load_query(details, paged_query(base_query, page_size, page))
    kpis = generate_kpis(details, base_query, full_schema)
    st.markdown("### Joined performance overview")
    render_kpis(kpis)
    left, right = st.columns([1.1, .9])
    with left:
        st.markdown("### Joined data")
        st.caption(f"{total:,} filtered rows")
        render_data_grid(df, "cross_grid")
    with right:
        st.markdown("### Visual insights")
        if df.empty:
            st.info("No rows match the current filters.")
        else:
            smart_visualization(details, base_query, full_schema, "cross")

    st.session_state.active_data = load_query(details, base_query)
    st.session_state.active_source = "Cross-table joined view"


st.markdown(
    """
    <div class="hero">
          <div class="eyebrow">POSTGRESQL WORKSPACE</div>
      <h1>SnapSchema</h1>
          <p>A clear workspace to explore your schema, understand the data, and build useful views.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Connection")
    env_host, env_db, env_user, env_password, env_port = connection_values()
    host = st.text_input("Host", env_host)
    dbname = st.text_input("Database", env_db)
    user = st.text_input("Username", env_user)
    password = st.text_input("Password", value=env_password, type="password")
    port = st.text_input("Port", env_port)

    details = {
        "host": host,
        "dbname": dbname,
        "user": user,
        "password": password,
        "port": port,
    }
    connected = st.button("Connect database", type="primary", use_container_width=True)

    if connected:
        if not all((host, dbname, user, port)):
            st.warning("Complete every connection field.")
        else:
            test_connection.clear()
            success, result = test_connection(details)
            if success:
                try:
                    schemas = get_schemas(details)
                except Exception as exc:
                    st.session_state.connected = False
                    st.error(f"Connected, but schema discovery failed: {exc}")
                else:
                    st.session_state.connected = True
                    st.session_state.connection = details
                    st.session_state.schemas = schemas
                    st.session_state.tables = []
                    st.session_state.relationships = []
                    st.session_state.active_data = pd.DataFrame()
                    st.session_state.active_source = ""
                    if schemas:
                        st.session_state.schema = (
                            "public" if "public" in schemas else schemas[0]
                        )
                        st.success(f"Connected to {result[0]}")
                    else:
                        st.warning(
                            "Connected successfully, but no accessible schemas were found."
                        )
            else:
                st.session_state.connected = False
                st.error(f"Connection failed: {result}")

    if st.session_state.connected:
        st.markdown("### Workspace")
        st.markdown('<span class="status-pill">Database connected</span>', unsafe_allow_html=True)
        schemas = st.session_state.schemas
        if schemas:
            selected_schema = st.selectbox(
                "Schema",
                schemas,
                index=(
                    schemas.index(st.session_state.schema)
                    if st.session_state.schema in schemas
                    else 0
                ),
            )
            if selected_schema != st.session_state.schema:
                st.session_state.schema = selected_schema
                st.session_state.tables = get_tables(
                    st.session_state.connection,
                    selected_schema,
                )
                st.session_state.relationships = []
                st.rerun()

            details = st.session_state.connection
            tables = get_tables(details, st.session_state.schema)
            st.session_state.tables = tables
            if tables:
                with st.expander("Table row counts", expanded=False):
                    counts = get_row_counts(details, tables, st.session_state.schema)
                    for table, count in counts.items():
                        st.write(f"**{table}**  `{count:,}`")


if not st.session_state.connected:
    st.subheader("Start with your database")
    st.write(
        "Connect from the sidebar. Your schemas and tables will appear here, "
        "ready to filter, compare, visualize, and export."
    )
    intro_columns = st.columns(3)
    for column, title, description in zip(
        intro_columns,
        ("Explore", "Understand", "Share"),
        (
            "Browse schemas and inspect table sizes.",
            "Filter records and build charts from real columns.",
            "Export the filtered view as CSV or Excel.",
        ),
    ):
        with column:
            with st.container(border=True):
                st.markdown(f"#### {title}")
                st.caption(description)
    st.info("Enter your PostgreSQL connection details in the sidebar to begin.")
    st.stop()


details = st.session_state.connection
schema = st.session_state.schema
tables = st.session_state.tables
if not st.session_state.schemas or not schema:
    st.warning("No accessible database schemas are available for this connection.")
    st.stop()
if not tables:
    st.warning("No base tables were found in this schema.")
    st.stop()

if not st.session_state.relationships:
    st.session_state.relationships = detect_relationships(details, tables, schema)

overview_columns = st.columns(3)
overview_columns[0].metric("Active schema", schema)
overview_columns[1].metric("Tables available", f"{len(tables):,}")
overview_columns[2].metric(
    "Detected relationships",
    f"{len(st.session_state.relationships):,}",
)
st.caption("Choose a table for a quick profile, or select related tables to build a joined view.")

tab_single, tab_joined, tab_export = st.tabs(
    ["Single table", "Cross-table", "Export center"],
    key="analysis_tabs",
    on_change="rerun",
)

with tab_single:
    if tab_single.open:
        render_single_table_analysis(details, schema, tables)

with tab_joined:
    if tab_joined.open:
        render_cross_table_analysis(
            details,
            schema,
            tables,
            st.session_state.relationships,
        )

with tab_export:
    if tab_export.open:
        st.markdown("### Export center")
        df = st.session_state.active_data
        if df.empty:
            st.info("Open a table or cross-table analysis to prepare export data.")
        else:
            st.caption(
                f"Ready to export: {len(df):,} rows from "
                f"{st.session_state.active_source}"
            )
            csv = df.to_csv(index=False).encode("utf-8")
            excel_buffer = BytesIO()
            df.to_excel(excel_buffer, index=False, engine="openpyxl")
            c1, c2 = st.columns(2)
            c1.download_button(
                "Download CSV",
                csv,
                file_name=f"{st.session_state.active_source.lower().replace(' ', '-')}.csv",
                mime="text/csv",
                use_container_width=True,
            )
            c2.download_button(
                "Download Excel",
                excel_buffer.getvalue(),
                file_name=f"{st.session_state.active_source.lower().replace(' ', '-')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
