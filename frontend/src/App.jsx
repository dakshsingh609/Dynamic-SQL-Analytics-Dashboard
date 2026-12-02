import { lazy, Suspense, useEffect, useMemo, useState } from "react";
import {
  Activity,
  ArrowDownToLine,
  ArrowLeftRight,
  BarChart3,
  Check,
  ChevronDown,
  CircleHelp,
  Database,
  Filter,
  GitBranch,
  Globe2,
  LayoutDashboard,
  LoaderCircle,
  LockKeyhole,
  PlugZap,
  RefreshCw,
  Search,
  ShieldCheck,
  Sparkles,
  Table2,
  Unplug,
  X,
} from "lucide-react";
const chartOptions = [
  { id: "auto", label: "Smart pick", icon: Sparkles },
  { id: "bar", label: "Bar", icon: BarChart3 },
  { id: "column", label: "Column", icon: BarChart3 },
  { id: "line", label: "Line", icon: Activity },
  { id: "area", label: "Area", icon: Activity },
  { id: "pie", label: "Pie", icon: LayoutDashboard },
  { id: "donut", label: "Donut", icon: LayoutDashboard },
  { id: "histogram", label: "Histogram", icon: BarChart3 },
  { id: "scatter", label: "Scatter", icon: ArrowLeftRight },
  { id: "map", label: "World map", icon: Globe2 },
];

const ChartView = lazy(() => import("./ChartView.jsx"));

async function request(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...options.headers,
    },
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = payload.detail;
    const message = Array.isArray(detail)
      ? detail.map((issue) => issue.msg).join("; ")
      : detail || `Request failed (${response.status})`;
    throw new Error(message);
  }
  return payload;
}

function formatValue(value) {
  if (value === null || value === undefined) return "—";
  const number = Number(value);
  if (Number.isFinite(number)) {
    return new Intl.NumberFormat(undefined, {
      maximumFractionDigits: Number.isInteger(number) ? 0 : 2,
    }).format(number);
  }
  return String(value);
}

function relationshipPairKey(relationship) {
  return relationship.pair_key;
}

function relationshipColumnValue(relationship) {
  return relationship.choice_value;
}

function fieldGroups(columns) {
  const fieldName = (column) =>
    (column.column_name || column.column || column.name || column.label || "")
      .replace(/([a-z0-9])([A-Z])/g, "$1_$2")
      .toLowerCase();
  const numeric = columns
    .filter((column) =>
      /^(smallint|integer|bigint|numeric|decimal|real|double precision|money)$/i.test(column.data_type),
    )
    .sort((left, right) => {
      const score = (column) => {
        const name = fieldName(column);
        if (/(^|_)(id|key)$/.test(name) || /_id$/.test(name)) return -20;
        if (/amount|price|cost|total|sales|revenue|quantity|qty|balance|value|score|rating|weight/.test(name)) return 10;
        return 0;
      };
      return score(right) - score(left);
    });
  const categorical = columns
    .filter((column) => /char|text|boolean|enum/i.test(column.data_type))
    .sort((left, right) => {
      const score = (column) => {
        const name = fieldName(column);
        if (/status|category|type|region|country|state|segment|department|channel|priority|class/.test(name)) return 10;
        if (/description|comment|notes|address|email|url/.test(name)) return -10;
        return 0;
      };
      return score(right) - score(left);
    });
  const dates = columns
    .filter((column) => /^(date|timestamp)/i.test(column.data_type))
    .sort((left, right) => {
      const score = (column) => /created|order|transaction|event/.test(fieldName(column)) ? 5 : 0;
      return score(right) - score(left);
    });
  const countries = columns.filter((column) =>
    /(?:^|_)(?:country|nation)(?:_|$)|(?:^|_)iso_?country(?:_|$)|(?:^|_)country_?(?:code|name)(?:_|$)/.test(fieldName(column))
      && /char|text|enum|smallint|integer|bigint|numeric|decimal|real|double precision|money/i.test(column.data_type),
  );
  return { numeric, categorical, dates, countries };
}

function tableScore(table, relationships) {
  const { numeric, categorical, dates } = fieldGroups(
    (table.columns || []).map((column) => ({
      name: column.column_name,
      data_type: column.is_enum ? "enum" : column.data_type,
    })),
  );
  const links = relationships.filter(
    (relationship) =>
      relationship.foreign_table === table.name || relationship.primary_table === table.name,
  );
  const linkScore = links.reduce(
    (score, relationship) => score + (relationship.kind === "foreign key" ? 5 : 2),
    0,
  );
  const rowScore = Math.log10(Math.max(Number(table.estimated_rows) || 0, 0) + 1);
  return linkScore + numeric.length * 2 + dates.length * 2 + categorical.length + rowScore;
}

function rankTables(tables, relationships) {
  return [...tables].sort((left, right) =>
    tableScore(right, relationships) - tableScore(left, relationships)
      || left.name.localeCompare(right.name),
  );
}

function connectedTableNames(startingTables, relationships) {
  const adjacent = new Map();
  for (const relationship of relationships) {
    for (const [table, neighbor] of [
      [relationship.foreign_table, relationship.primary_table],
      [relationship.primary_table, relationship.foreign_table],
    ]) {
      adjacent.set(table, [...(adjacent.get(table) || []), neighbor]);
    }
  }
  const reachable = new Set(startingTables);
  const queue = [...reachable];
  while (queue.length) {
    for (const neighbor of adjacent.get(queue.shift()) || []) {
      if (!reachable.has(neighbor)) {
        reachable.add(neighbor);
        queue.push(neighbor);
      }
    }
  }
  return reachable;
}

function rankRelationships(relationships, tables) {
  const tableByName = new Map(tables.map((table) => [table.name, table]));
  const score = (relationship) => {
    const factTable = tableByName.get(relationship.foreign_table);
    const foreignColumns = relationship.foreign_columns || [relationship.foreign_column];
    const primaryColumns = relationship.primary_columns || [relationship.primary_column];
    const factRows = Math.log10(Math.max(Number(factTable?.estimated_rows) || 0, 0) + 1);
    const keyMatch = foreignColumns.filter((column) => /_id$/i.test(column)).length
      + primaryColumns.filter((column) => column.toLowerCase() === "id").length;
    return (relationship.kind === "foreign key" ? 100 : 20) + factRows * 4 + keyMatch;
  };
  return relationships
    .filter((relationship) => relationship.foreign_table !== relationship.primary_table)
    .sort((left, right) =>
      score(right) - score(left)
        || left.foreign_table.localeCompare(right.foreign_table)
        || left.foreign_column.localeCompare(right.foreign_column),
    );
}

function chartTypeForVisualization(visualization, groups) {
  if (visualization === "map") return "map";
  if (visualization === "pie" || visualization === "donut") return "distribution";
  if (visualization === "histogram") return "histogram";
  if (visualization === "scatter") return "scatter";
  if (visualization === "line" || visualization === "area") {
    if (groups.dates.length && groups.numeric.length) return "trend";
    if (groups.categorical.length && groups.numeric.length) return "ranking";
    if (groups.categorical.length) return "distribution";
    return "histogram";
  }
  if (visualization === "bar" || visualization === "column") {
    if (groups.categorical.length && groups.numeric.length) return "ranking";
    if (groups.categorical.length) return "distribution";
    return "histogram";
  }
  return "auto";
}

function filterInputType(dataType) {
  if (dataType?.toLowerCase() === "date") return "date";
  if (/smallint|integer|bigint|numeric|decimal|real|double precision|money/i.test(dataType || "")) {
    return "number";
  }
  return "text";
}

function App() {
  const [form, setForm] = useState({
    host: "localhost",
    port: "5432",
    database: "",
    username: "postgres",
    password: "",
    sslmode: "prefer",
  });
  const [sessionId, setSessionId] = useState("");
  const [databaseName, setDatabaseName] = useState("");
  const [schemas, setSchemas] = useState([]);
  const [schema, setSchema] = useState("");
  const [workspace, setWorkspace] = useState(null);
  const [selectedTable, setSelectedTable] = useState("");
  const [selectedTables, setSelectedTables] = useState([]);
  const [relationshipChoices, setRelationshipChoices] = useState({});
  const [view, setView] = useState("table");
  const [filters, setFilters] = useState({});
  const [filterColumn, setFilterColumn] = useState("");
  const [filterOptions, setFilterOptions] = useState(null);
  const [filterDraft, setFilterDraft] = useState({ values: [], minimum: "", maximum: "" });
  const [filterValueSearch, setFilterValueSearch] = useState("");
  const [chart, setChart] = useState({ type: "auto", visualization: "auto", aggregation: "sum" });
  const [page, setPage] = useState(1);
  const [analysis, setAnalysis] = useState(null);
  const [lastTables, setLastTables] = useState([]);
  const [loading, setLoading] = useState(false);
  const [connecting, setConnecting] = useState(false);
  const [schemaRefresh, setSchemaRefresh] = useState(0);
  const [tableSearch, setTableSearch] = useState("");
  const [joinTableSearch, setJoinTableSearch] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [showFilterForm, setShowFilterForm] = useState(false);

  const currentTables = view === "joined"
    ? selectedTables
    : selectedTable ? [selectedTable] : [];
  const exportTables = view === "export"
    ? lastTables.length ? lastTables : selectedTable ? [selectedTable] : []
    : currentTables;
  const columns = analysis?.columns || [];
  const groups = useMemo(() => fieldGroups(columns), [columns]);
  const effectiveChart = useMemo(() => {
    const type = chart.visualization === "auto"
      ? "auto"
      : chartTypeForVisualization(chart.visualization, groups);
    const mapMeasures = groups.numeric.filter(
      (field) => !groups.countries.some((country) => country.name === field.name),
    );
    const availableMeasures = chart.visualization === "map" ? mapMeasures : groups.numeric;
    const next = {
      ...chart,
      type,
      aggregation: availableMeasures.length || chart.visualization === "auto"
        ? chart.aggregation
        : "count",
    };
    if (!groups.categorical.some((column) => column.name === next.category)) {
      next.category = groups.categorical[0]?.name;
    }
    if (chart.visualization === "map" && !groups.countries.some((column) => column.name === next.category)) {
      next.category = groups.countries[0]?.name || groups.categorical[0]?.name;
    }
    if (!availableMeasures.some((column) => column.name === next.measure)) {
      next.measure = availableMeasures[0]?.name;
    }
    if (!groups.numeric.some((column) => column.name === next.x)) {
      next.x = groups.numeric[0]?.name;
    }
    if (!groups.numeric.some((column) => column.name === next.y)) {
      next.y = groups.numeric[1]?.name;
    }
    if (!groups.dates.some((column) => column.name === next.date_column)) {
      next.date_column = groups.dates[0]?.name;
    }
    return next;
  }, [chart, groups]);
  const effectiveChartKey = JSON.stringify(effectiveChart);
  const orderedTables = useMemo(
    () => rankTables(workspace?.tables || [], workspace?.relationships || []),
    [workspace],
  );
  const joinReachableTables = useMemo(
    () => selectedTables.length
      ? connectedTableNames([selectedTables[0]], workspace?.relationships || [])
      : new Set((workspace?.tables || []).map((table) => table.name)),
    [selectedTables, workspace],
  );
  const recommendedRelationship = useMemo(
    () => rankRelationships(workspace?.relationships || [], workspace?.tables || [])[0],
    [workspace],
  );
  const filterableColumns = useMemo(
    () => columns.filter((column) => /char|text|boolean|enum|smallint|integer|bigint|numeric|decimal|real|double precision|money|date|time/i.test(column.data_type)),
    [columns],
  );
  const ambiguousRelationships = useMemo(() => {
    const groups = new Map();
    for (const relationship of workspace?.relationships || []) {
      const key = relationshipPairKey(relationship);
      groups.set(key, [...(groups.get(key) || []), relationship]);
    }
    return [...groups.entries()].filter(([, relationships]) => relationships.length > 1);
  }, [workspace]);
  const totalPages = Math.max(1, Math.ceil((analysis?.total || 0) / (analysis?.page_size || 25)));

  async function handleConnect(event) {
    event.preventDefault();
    setError("");
    setNotice("");
    const connectionForm = {
      ...form,
      host: form.host.trim(),
      database: form.database.trim(),
      username: form.username.trim(),
    };
    setForm((current) => ({
      ...current,
      host: connectionForm.host,
      database: connectionForm.database,
      username: connectionForm.username,
    }));
    if (!connectionForm.host || !connectionForm.database || !connectionForm.username) {
      setError("Host, database, and username cannot be blank.");
      return;
    }
    setConnecting(true);
    try {
      const result = await request("/api/connect", {
        method: "POST",
        body: JSON.stringify({ ...connectionForm, port: Number(connectionForm.port) }),
      });
      setSessionId(result.session_id);
      setDatabaseName(result.database);
      setSchemas(result.schemas);
      setSchema(result.schemas.includes("public") ? "public" : result.schemas[0] || "");
      setWorkspace(null);
      setAnalysis(null);
      setLastTables([]);
      setFilters({});
      setRelationshipChoices({});
      setView("table");
      setNotice(result.schemas.length ? "Connection ready. Your schema is being explored." : "Connected, but no accessible schemas were found.");
      setForm((current) => ({ ...current, password: "" }));
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setConnecting(false);
    }
  }

  async function handleDisconnect() {
    if (sessionId) {
      try {
        await request("/api/disconnect", {
          method: "POST",
          body: JSON.stringify({ session_id: sessionId, schema }),
        });
      } catch (requestError) {
        setError(requestError.message);
      }
    }
    setSessionId("");
    setDatabaseName("");
    setSchemas([]);
    setSchema("");
    setWorkspace(null);
    setAnalysis(null);
    setLastTables([]);
    setFilters({});
    setNotice("Database disconnected.");
  }

  useEffect(() => {
    if (!sessionId || !schema) return;
    let active = true;
    setLoading(true);
    setError("");
    setWorkspace(null);
    setAnalysis(null);
    request("/api/schema", {
      method: "POST",
      body: JSON.stringify({ session_id: sessionId, schema }),
    })
      .then((result) => {
        if (!active) return;
        setWorkspace(result);
        const bestRelationship = rankRelationships(result.relationships, result.tables)[0];
        const rankedTables = rankTables(result.tables, result.relationships);
        const relatedCandidates = bestRelationship
          ? result.relationships.filter(
            (relationship) =>
              relationshipPairKey(relationship) === relationshipPairKey(bestRelationship),
          )
          : [];
        setSelectedTable(bestRelationship?.foreign_table || rankedTables[0]?.name || "");
        setSelectedTables(bestRelationship
          ? [bestRelationship.foreign_table, bestRelationship.primary_table]
          : []);
        setRelationshipChoices(
          bestRelationship && relatedCandidates.length > 1
            ? { [relationshipPairKey(bestRelationship)]: relationshipColumnValue(bestRelationship) }
            : {},
        );
        setJoinTableSearch("");
        setChart({ type: "auto", visualization: "auto", aggregation: "sum" });
        setView(bestRelationship ? "joined" : "table");
        setFilters({});
        setPage(1);
        setAnalysis(null);
        setLastTables([]);
      })
      .catch((requestError) => active && setError(requestError.message))
      .finally(() => active && setLoading(false));
    return () => { active = false; };
  }, [sessionId, schema, schemaRefresh]);

  useEffect(() => {
    if (!sessionId || !schema || !workspace || !currentTables.length
      || (view === "joined" && selectedTables.length < 2)
      || view === "export" || view === "relationships") return;
    let active = true;
    const timer = window.setTimeout(() => {
      setLoading(true);
      setError("");
      request("/api/analyze", {
        method: "POST",
        body: JSON.stringify({
          session_id: sessionId,
          schema,
          tables: currentTables,
          filters,
          relationship_choices: relationshipChoices,
          page,
          page_size: 25,
          chart: effectiveChart,
        }),
      })
        .then((result) => {
          if (!active) return;
          setAnalysis(result);
          setLastTables(currentTables);
        })
        .catch((requestError) => active && setError(requestError.message))
        .finally(() => active && setLoading(false));
    }, 140);
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [sessionId, schema, workspace, view, currentTables.join("|"), filters, relationshipChoices, page, effectiveChartKey]);

  async function prepareFilter() {
    if (!filterColumn || !workspace) return;
    const field = filterableColumns.find((column) => column.name === filterColumn);
    if (!field) return;
    setError("");
    setFilterOptions(null);
    setFilterValueSearch("");
    setFilterDraft({ values: [], minimum: "", maximum: "" });
    try {
      const result = await request("/api/options", {
        method: "POST",
        body: JSON.stringify({
          session_id: sessionId,
          schema,
          table: field.table,
          column: field.column,
        }),
      });
      setFilterOptions(result);
      if (result.type === "range") {
        setFilterDraft({
          values: [],
          minimum: result.minimum == null ? "" : String(result.minimum),
          maximum: result.maximum == null ? "" : String(result.maximum),
        });
      }
    } catch (requestError) {
      setError(requestError.message);
    }
  }

  function applyFilter() {
    if (!filterColumn || !filterOptions) return;
    const filter = filterOptions.type === "list"
      ? { type: "list", values: filterDraft.values }
      : { type: "range", minimum: filterDraft.minimum, maximum: filterDraft.maximum };
    setFilters((current) => ({ ...current, [filterColumn]: filter }));
    setPage(1);
    setFilterColumn("");
    setFilterOptions(null);
    setShowFilterForm(false);
  }

  function toggleFilterValue(value, checked) {
    setFilterDraft((current) => {
      const alreadySelected = current.values.some(
        (selected) => String(selected) === String(value),
      );
      if (checked && !alreadySelected) {
        return { ...current, values: [...current.values, value] };
      }
      if (!checked) {
        return {
          ...current,
          values: current.values.filter((selected) => String(selected) !== String(value)),
        };
      }
      return current;
    });
  }

  async function exportData(format = "csv") {
    if (!sessionId || !exportTables.length) return;
    setError("");
    try {
      const response = await fetch("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: sessionId,
          schema,
          tables: exportTables,
          filters,
          relationship_choices: relationshipChoices,
          format,
          page,
          page_size: 25,
          chart: effectiveChart,
        }),
      });
      if (!response.ok) {
        const payload = await response.json().catch(() => ({}));
        const detail = payload.detail;
        const message = Array.isArray(detail)
          ? detail.map((issue) => issue.msg).join("; ")
          : detail || "Export could not be created.";
        throw new Error(message);
      }
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = `${schema.replace(/[^A-Za-z0-9._-]+/g, "-")}-analysis.${format}`;
      anchor.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (requestError) {
      setError(requestError.message);
    }
  }

  function setChartValue(key, value) {
    setChart((current) => key === "visualization" && value === "auto"
      ? {
        ...current,
        type: "auto",
        visualization: "auto",
        category: undefined,
        measure: undefined,
        x: undefined,
        y: undefined,
        date_column: undefined,
        aggregation: "sum",
      }
      : { ...current, [key]: value });
  }

  function resetChartFields() {
    setChart((current) => ({
      ...current,
      category: undefined,
      measure: undefined,
      x: undefined,
      y: undefined,
      date_column: undefined,
      aggregation: "sum",
    }));
  }

  function updateJoinTableSelection(tableName, checked) {
    setSelectedTables((current) => {
      if (checked) {
        if (current.includes(tableName)) return current;
        if (current.length && !joinReachableTables.has(tableName)) return current;
        return [...current, tableName];
      }
      const next = current.filter((table) => table !== tableName);
      if (next.length > 1) {
        const reachable = connectedTableNames([next[0]], workspace?.relationships || []);
        if (next.some((table) => !reachable.has(table))) return current;
      }
      return next;
    });
    setFilters({});
    setAnalysis(null);
    resetChartFields();
    setPage(1);
  }

  function renderJoinTablePicker() {
    return (
      <div className="join-table-picker">
        <div className="join-picker-heading">
          <strong>{selectedTables.length} selected</strong>
          {selectedTables.length > 0 && (
            <button className="text-button" type="button" onClick={() => {
              setSelectedTables([]);
              setFilters({});
              setAnalysis(null);
              resetChartFields();
              setPage(1);
            }}>Clear</button>
          )}
        </div>
        <label className="join-picker-search">
          <Search size={14} />
          <input
            aria-label="Search tables to join"
            placeholder="Search tables"
            value={joinTableSearch}
            onChange={(event) => setJoinTableSearch(event.target.value)}
          />
        </label>
        <div className="join-table-options" role="group" aria-label="Tables for joined analysis">
          {orderedTables
            .filter((table) => table.name.toLowerCase().includes(joinTableSearch.toLowerCase()))
            .map((table) => {
              const selected = selectedTables.includes(table.name);
              const reachable = joinReachableTables.has(table.name);
              const status = selected ? "Selected" : selectedTables.length
                ? reachable ? "Connected" : "Unlinked"
                : "Available";
              return (
                <label className={`join-table-option ${selected ? "selected" : ""} ${!reachable ? "unlinked" : ""}`} key={table.name}>
                  <input
                    type="checkbox"
                    checked={selected}
                    disabled={!selected && selectedTables.length > 0 && !reachable}
                    onChange={(event) => updateJoinTableSelection(table.name, event.target.checked)}
                  />
                  <span className="join-option-name">{table.name}</span>
                  <span className="join-option-status">{status}</span>
                </label>
              );
            })}
          {!orderedTables.some((table) => table.name.toLowerCase().includes(joinTableSearch.toLowerCase())) && (
            <span className="join-no-matches">No matching tables.</span>
          )}
        </div>
        <span className="join-hint">
          Select a connected group. Relationship paths through bridge tables are added automatically.
        </span>
      </div>
    );
  }

  function renderChartControls() {
    const controlType = chart.visualization === "auto"
      ? analysis?.chart_type
      : effectiveChart.type;
    const isRecommendedMap = chart.visualization === "auto" && controlType === "map";
    const mapCategory = isRecommendedMap
      ? analysis?.chart_category || groups.countries[0]?.name
      : effectiveChart.category;
    const mapMeasure = isRecommendedMap ? analysis?.chart_measure : effectiveChart.measure;
    const mapAggregation = isRecommendedMap
      ? analysis?.chart_aggregation || "count"
      : effectiveChart.aggregation;
    const mapCategories = groups.countries.length ? groups.countries : groups.categorical;
    const mapMeasures = groups.numeric.filter(
      (field) => !groups.countries.some((country) => country.name === field.name),
    );
    const recommendedField = (name) =>
      columns.find((column) => column.name === name)?.label || name;
    const recommendationText = analysis?.chart_type === "map"
      ? mapAggregation === "count"
        ? `Record density by ${recommendedField(mapCategory)}`
        : `${mapAggregation} of ${recommendedField(mapMeasure)} by ${recommendedField(mapCategory)}`
      : analysis?.chart_type === "trend"
      ? `Trend of ${recommendedField(effectiveChart.measure)} over ${recommendedField(effectiveChart.date_column)}`
      : analysis?.chart_type === "ranking"
        ? `${effectiveChart.aggregation === "count" ? "Row count" : effectiveChart.aggregation} by ${recommendedField(effectiveChart.category)}`
        : analysis?.chart_type === "distribution"
          ? `Category share by ${recommendedField(effectiveChart.category)}`
          : analysis?.chart_type === "scatter"
            ? `${recommendedField(effectiveChart.x)} vs ${recommendedField(effectiveChart.y)}`
            : analysis?.chart_type === "histogram"
              ? `Value spread for ${recommendedField(effectiveChart.measure)}`
              : "";
    return (
      <>
        <div className="chart-switcher">
          {chartOptions.map(({ id, label, icon: Icon }) => (
            <button
              className={`chart-switch ${chart.visualization === id ? "active" : ""}`}
              key={id}
              onClick={() => setChartValue("visualization", id)}
              disabled={id === "map" && !groups.countries.length && !groups.categorical.length}
              type="button"
            >
              <Icon size={15} />
              {label}
            </button>
          ))}
        </div>
        {chart.visualization === "auto" && recommendationText && (
          <div className="smart-chart-note">
            <Sparkles size={14} /><span><strong>Best fit</strong>{recommendationText}</span>
          </div>
        )}
        <div className="chart-fields">
          {(
            ((controlType === "ranking" || controlType === "distribution") && groups.categorical.length > 0)
            || (controlType === "map" && (groups.categorical.length > 0 || groups.countries.length > 0))
          ) && (
            <label>
              {controlType === "map" ? "Country field" : "Category"}
              <select value={controlType === "map" ? mapCategory || "" : effectiveChart.category || ""} onChange={(event) => setChartValue("category", event.target.value)}>
                {(controlType === "map" ? mapCategories : groups.categorical).map((field) => <option key={field.name} value={field.name}>{field.label}</option>)}
              </select>
            </label>
          )}
          {(controlType === "ranking" || controlType === "map") && (
            <>
              <label>
                Calculation
                <select value={controlType === "map" ? mapAggregation : effectiveChart.aggregation} onChange={(event) => setChartValue("aggregation", event.target.value)}>
                  <option value="sum">Sum</option>
                  <option value="average">Average</option>
                  <option value="count">Row count</option>
                </select>
              </label>
              {(controlType === "map" ? mapAggregation : effectiveChart.aggregation) !== "count" && (controlType === "map" ? mapMeasures : groups.numeric).length > 0 && (
                <label>
                  Measure
                  <select value={(controlType === "map" ? mapMeasure : effectiveChart.measure) || ""} onChange={(event) => setChartValue("measure", event.target.value)}>
                    {(controlType === "map" ? mapMeasures : groups.numeric).map((field) => <option key={field.name} value={field.name}>{field.label}</option>)}
                  </select>
                </label>
              )}
            </>
          )}
          {controlType === "trend" && (
            <>
              <label>
                Date field
                <select value={effectiveChart.date_column || ""} onChange={(event) => setChartValue("date_column", event.target.value)}>
                  {groups.dates.map((field) => <option key={field.name} value={field.name}>{field.label}</option>)}
                </select>
              </label>
              <label>
                Measure
                <select value={effectiveChart.measure || ""} onChange={(event) => setChartValue("measure", event.target.value)}>
                  {groups.numeric.map((field) => <option key={field.name} value={field.name}>{field.label}</option>)}
                </select>
              </label>
              <label>
                Interval
                <select value={chart.period || "month"} onChange={(event) => setChartValue("period", event.target.value)}>
                  <option value="day">Daily</option>
                  <option value="month">Monthly</option>
                  <option value="year">Yearly</option>
                </select>
              </label>
            </>
          )}
          {controlType === "scatter" && (
            <>
              <label>
                X axis
                <select value={effectiveChart.x || ""} onChange={(event) => setChartValue("x", event.target.value)}>
                  {groups.numeric.map((field) => <option key={field.name} value={field.name}>{field.label}</option>)}
                </select>
              </label>
              <label>
                Y axis
                <select value={effectiveChart.y || ""} onChange={(event) => setChartValue("y", event.target.value)}>
                  {groups.numeric.map((field) => <option key={field.name} value={field.name}>{field.label}</option>)}
                </select>
              </label>
            </>
          )}
          {controlType === "histogram" && groups.numeric.length > 0 && (
            <label>
              Numeric field
              <select value={effectiveChart.measure || ""} onChange={(event) => setChartValue("measure", event.target.value)}>
                {groups.numeric.map((field) => <option key={field.name} value={field.name}>{field.label}</option>)}
              </select>
            </label>
          )}
        </div>
      </>
    );
  }

  function renderAnalysis() {
    if (!schemas.length) {
      return <div className="empty-state"><Database size={26} /><strong>No accessible schemas</strong><span>Check the database role's schema permissions or connect to a different database.</span></div>;
    }
    if (!workspace?.tables.length) {
      return <div className="empty-state"><Database size={26} /><strong>No tables in this schema</strong><span>Choose another schema or check the database permissions.</span></div>;
    }
    if (view === "joined" && selectedTables.length < 2) {
      return (
        <>
          <section className="toolbar">
            <div className="table-pick joined-table-pick">
              <span className="field-label">JOINED VIEW</span>
              {renderJoinTablePicker()}
            </div>
            <div className="toolbar-note"><GitBranch size={16} /> {workspace.relationships.length} relationship{workspace.relationships.length === 1 ? "" : "s"} discovered</div>
          </section>
          <div className="empty-state join-empty-state">
            <GitBranch size={26} />
            <strong>Select at least two connected tables</strong>
            <span>Use the searchable table list above. Tables must be connected by declared or inferred relationships.</span>
          </div>
        </>
      );
    }
    const showRecommendedMatch = view === "joined"
      && recommendedRelationship
      && selectedTables.includes(recommendedRelationship.foreign_table)
      && selectedTables.includes(recommendedRelationship.primary_table);
    const recommendedForeignColumns = recommendedRelationship?.foreign_columns
      || [recommendedRelationship?.foreign_column];
    const recommendedPrimaryColumns = recommendedRelationship?.primary_columns
      || [recommendedRelationship?.primary_column];
    const chartMeasure = chart.visualization === "auto"
      ? analysis?.chart_measure || effectiveChart.measure
      : effectiveChart.measure;
    const chartMeasureLabel = columns.find((column) => column.name === chartMeasure)?.label
      || chartMeasure;
    return (
      <>
        {showRecommendedMatch && (
          <section className="smart-match-banner">
            <span className="smart-match-icon"><Sparkles size={16} /></span>
            <span className="smart-match-copy">
              <strong>Recommended connected view</strong>
              <small>
                {recommendedRelationship.foreign_table}.{recommendedForeignColumns.join(", ")}
                {" → "}
                {recommendedRelationship.primary_table}.{recommendedPrimaryColumns.join(", ")}
                {" · "}
                {recommendedRelationship.kind === "foreign key" ? "declared database relationship" : "inferred ID match"}
              </small>
            </span>
          </section>
        )}
        <section className="toolbar">
          <div className="table-pick">
            <span className="field-label">{view === "joined" ? "JOINED VIEW" : "TABLE"}</span>
            {view !== "joined" ? (
              <select value={selectedTable} onChange={(event) => { setSelectedTable(event.target.value); setFilters({}); setAnalysis(null); resetChartFields(); setPage(1); }}>
              {orderedTables.map((table, index) => <option key={table.name} value={table.name}>{index === 0 ? `${table.name} · suggested` : table.name}</option>)}
              </select>
            ) : (
              renderJoinTablePicker()
            )}
          </div>
          <div className="toolbar-note"><GitBranch size={16} /> {workspace.relationships.length} relationship{workspace.relationships.length === 1 ? "" : "s"} discovered</div>
          <button className="button button-outline" onClick={() => { setShowFilterForm((value) => !value); setFilterOptions(null); }}>
            <Filter size={16} /> Add filter
          </button>
          <button className="button button-primary" onClick={() => exportData("csv")} disabled={!analysis?.total}>
            <ArrowDownToLine size={16} /> Export CSV
          </button>
        </section>

        {view === "joined" && ambiguousRelationships.length > 0 && (
          <section className="join-choice-panel">
            <div className="join-choice-copy">
              <span className="field-label">AMBIGUOUS LINKS</span>
              <strong>Choose the matching columns</strong>
              <span>Some tables have more than one relationship. Select the intended key pair before joining.</span>
            </div>
            {ambiguousRelationships.map(([key, relationships]) => (
              <label key={key}>
                {relationships[0].foreign_table} → {relationships[0].primary_table}
                <select
                  value={relationshipChoices[key] || ""}
                  onChange={(event) => setRelationshipChoices((current) => ({ ...current, [key]: event.target.value }))}
                >
                  <option value="">Choose a relationship</option>
                  {relationships.map((relationship) => (
                    <option key={relationshipColumnValue(relationship)} value={relationshipColumnValue(relationship)}>
                      {(relationship.foreign_columns || [relationship.foreign_column]).join(", ")}
                      {" → "}
                      {(relationship.primary_columns || [relationship.primary_column]).join(", ")}
                      {" ("}{relationship.kind}{")"}
                    </option>
                  ))}
                </select>
              </label>
            ))}
          </section>
        )}

        {showFilterForm && (
          <section className="filter-builder">
            <div className="filter-builder-heading">
              <div><span className="field-label">FILTER BUILDER</span><strong>Refine your result set</strong></div>
              <button className="icon-button" onClick={() => setShowFilterForm(false)} aria-label="Close filter builder"><X size={18} /></button>
            </div>
            <div className="filter-builder-row">
              <label>
                Column
                <select value={filterColumn} onChange={(event) => { setFilterColumn(event.target.value); setFilterOptions(null); }}>
                  <option value="">Choose a field</option>
                  {filterableColumns.map((field) => <option value={field.name} key={field.name}>{field.label}</option>)}
                </select>
              </label>
              <button className="button button-soft" onClick={prepareFilter} disabled={!filterColumn}>Load values</button>
            </div>
            {filterOptions?.type === "list" && (
              <div className="filter-values">
                <div className="filter-values-heading">
                  <strong>Values</strong>
                  <span>{filterDraft.values.length} selected · showing up to 100</span>
                </div>
                <label className="filter-value-search">
                  <Search size={14} />
                  <input
                    aria-label="Search filter values"
                    placeholder="Search values"
                    value={filterValueSearch}
                    onChange={(event) => setFilterValueSearch(event.target.value)}
                  />
                </label>
                <div className="filter-values-list">
                  {filterOptions.values
                    .filter((value) => String(value).toLowerCase().includes(filterValueSearch.toLowerCase()))
                    .map((value, index) => (
                      <label className="filter-value-option" key={`${value}-${index}`}>
                        <input
                          type="checkbox"
                          checked={filterDraft.values.some((selected) => String(selected) === String(value))}
                          onChange={(event) => toggleFilterValue(value, event.target.checked)}
                        />
                        <span>{String(value)}</span>
                      </label>
                    ))}
                </div>
              </div>
            )}
            {filterOptions?.type === "range" && (
              <div className="filter-builder-row">
                <label>Minimum<input type={filterInputType(filterOptions.data_type)} step="any" value={filterDraft.minimum} onChange={(event) => setFilterDraft((current) => ({ ...current, minimum: event.target.value }))} /></label>
                <label>Maximum<input type={filterInputType(filterOptions.data_type)} step="any" value={filterDraft.maximum} onChange={(event) => setFilterDraft((current) => ({ ...current, maximum: event.target.value }))} /></label>
              </div>
            )}
            {filterOptions && (
              <button
                className="button button-primary"
                onClick={applyFilter}
                disabled={(filterOptions.type === "range" && !filterDraft.minimum && !filterDraft.maximum)
                  || (filterOptions.type === "list" && !filterDraft.values.length)}
              >
                <Check size={16} /> Apply filter
              </button>
            )}
          </section>
        )}

        {Object.keys(filters).length > 0 && (
          <div className="active-filters">
            {Object.entries(filters).map(([field, value]) => (
              <span className="filter-chip" key={field}>
                <Filter size={13} /> {columns.find((column) => column.name === field)?.label || field}
                <button onClick={() => setFilters((current) => {
                  const next = { ...current };
                  delete next[field];
                  return next;
                })} aria-label={`Remove ${field} filter`}><X size={13} /></button>
              </span>
            ))}
            <button className="text-button" onClick={() => setFilters({})}>Clear all</button>
          </div>
        )}

        <section className="metric-grid">
          {(analysis?.kpis || []).map((metric, index) => (
            <article className={`metric-card metric-${index % 4}`} key={metric.label}>
              <span>{metric.label}</span>
              <strong>{formatValue(metric.value)}</strong>
              <i>{index === 0 ? "Rows in this view" : "Filtered aggregate"}</i>
            </article>
          ))}
          {loading && !analysis && <div className="metric-skeleton" />}
        </section>

        <div className="analysis-grid">
          <section className="panel data-panel">
            <div className="panel-heading">
              <div><span className="field-label">RESULTS</span><h2>Data preview</h2></div>
              <span className="row-count">{formatValue(analysis?.total || 0)} rows</span>
            </div>
            {loading && <div className="loading-line"><span /></div>}
            <div className="table-scroll">
              <table>
                <thead><tr>{columns.map((column) => <th key={column.name}>{column.label}</th>)}</tr></thead>
                <tbody>
                  {(analysis?.rows || []).map((row, index) => (
                    <tr key={index}>{columns.map((column) => <td key={column.name}>{row[column.name] === null ? <span className="null-value">NULL</span> : String(row[column.name])}</td>)}</tr>
                  ))}
                  {!analysis?.rows?.length && !loading && (
                    <tr><td className="table-empty" colSpan={Math.max(columns.length, 1)}>No rows match these filters.</td></tr>
                  )}
                </tbody>
              </table>
            </div>
            <div className="table-footer">
              <span>Page {page} of {totalPages}</span>
              <div className="pager">
                <button onClick={() => setPage((value) => Math.max(1, value - 1))} disabled={page <= 1}>Previous</button>
                <button onClick={() => setPage((value) => Math.min(totalPages, value + 1))} disabled={page >= totalPages}>Next</button>
              </div>
            </div>
          </section>

          <section className="panel chart-panel">
            <div className="panel-heading">
              <div><span className="field-label">VISUAL EXPLORER</span><h2>Shape of your data</h2></div>
              <span className="live-tag"><span /> Live</span>
            </div>
            {renderChartControls()}
            <div className="chart-canvas">
              {loading && !analysis ? <div className="chart-loading"><LoaderCircle className="spin" size={24} /></div> : (
                <Suspense fallback={<div className="chart-loading"><LoaderCircle className="spin" size={24} /></div>}>
                  <ChartView
                    type={chart.visualization === "auto" ? analysis?.chart_type || "ranking" : effectiveChart.type}
                    visualization={chart.visualization === "auto" ? analysis?.chart_visualization || "bar" : chart.visualization}
                    rows={analysis?.chart_data || []}
                    measure={chartMeasureLabel}
                    aggregation={chart.visualization === "auto" ? analysis?.chart_aggregation || effectiveChart.aggregation : effectiveChart.aggregation}
                  />
                </Suspense>
              )}
            </div>
          </section>
        </div>
      </>
    );
  }

  function renderRelationships() {
    const relationships = rankRelationships(
      workspace?.relationships || [],
      workspace?.tables || [],
    );
    return (
      <section className="panel relationship-panel">
        <div className="panel-heading">
          <div><span className="field-label">SCHEMA MAP</span><h2>How your tables connect</h2></div>
          <span className="relationship-count"><GitBranch size={15} /> {workspace?.relationships.length || 0} links</span>
        </div>
        <p className="panel-description">Foreign keys are read directly from PostgreSQL. Likely links are inferred only when a named ID column matches a table and its primary-key type.</p>
        <div className="relationship-list">
          {relationships.map((relationship, index) => (
            <article className="relationship-card" key={`${relationship.foreign_table}-${relationship.foreign_column}-${index}`}>
              <div className={`relationship-icon ${relationship.kind === "inferred" ? "inferred" : ""}`}>
                {relationship.kind === "inferred" ? <Sparkles size={18} /> : <GitBranch size={18} />}
              </div>
              <div className="relationship-end">
                <strong>{relationship.foreign_table}</strong>
                <span>{(relationship.foreign_columns || [relationship.foreign_column]).join(", ")}</span>
              </div>
              <div className="relationship-line"><span /><ArrowLeftRight size={17} /><span /></div>
              <div className="relationship-end">
                <strong>{relationship.primary_table}</strong>
                <span>{(relationship.primary_columns || [relationship.primary_column]).join(", ")}</span>
              </div>
              <span className={`relationship-kind ${relationship.kind === "inferred" ? "inferred" : ""}`}>{relationship.kind}</span>
            </article>
          ))}
          {!workspace?.relationships.length && (
            <div className="empty-state"><GitBranch size={26} /><strong>No table links found</strong><span>Add PostgreSQL foreign keys or use conventional &lt;table&gt;_id columns.</span></div>
          )}
        </div>
      </section>
    );
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark"><Activity size={21} strokeWidth={2.6} /></div>
          <div><strong>SnapSchema<span>.</span></strong><small>DATA WORKSPACE</small></div>
        </div>

        <div className="connection-card">
          <div className="sidebar-section-heading">
            <span>DATABASE CONNECTION</span>
            {sessionId ? <span className="connection-state"><i /> ONLINE</span> : <span className="connection-state offline"><i /> OFFLINE</span>}
          </div>
          {!sessionId ? (
            <form className="connection-form" onSubmit={handleConnect}>
              <label>Host<input required value={form.host} onChange={(event) => setForm({ ...form, host: event.target.value })} placeholder="localhost" autoComplete="off" /></label>
              <div className="form-pair">
                <label>Port<input required type="number" min="1" max="65535" step="1" inputMode="numeric" value={form.port} onChange={(event) => setForm({ ...form, port: event.target.value })} /></label>
                <label>Database<input required value={form.database} onChange={(event) => setForm({ ...form, database: event.target.value })} placeholder="database name" /></label>
              </div>
              <label>Username<input required value={form.username} onChange={(event) => setForm({ ...form, username: event.target.value })} autoComplete="off" /></label>
              <label>Password<input type="password" value={form.password} onChange={(event) => setForm({ ...form, password: event.target.value })} autoComplete="new-password" /></label>
              <label>SSL mode
                <select value={form.sslmode} onChange={(event) => setForm({ ...form, sslmode: event.target.value })}>
                  <option value="prefer">Prefer encryption</option>
                  <option value="require">Require encryption</option>
                  <option value="verify-ca">Verify CA</option>
                  <option value="verify-full">Verify server</option>
                  <option value="disable">Disable</option>
                </select>
              </label>
              <button className="button connect-button" type="submit" disabled={connecting}>
                {connecting ? <LoaderCircle className="spin" size={16} /> : <PlugZap size={16} />}
                {connecting ? "Connecting…" : "Connect database"}
              </button>
              <div className="secure-note"><LockKeyhole size={13} /> Credentials stay in memory for this session.</div>
            </form>
          ) : (
            <div className="connected-panel">
              <div className="connected-database"><div className="db-icon"><Database size={17} /></div><div><strong>{databaseName}</strong><span>PostgreSQL connection</span></div></div>
              <label>Active schema
                <span className="select-wrap">
                  <select value={schema} onChange={(event) => setSchema(event.target.value)}>
                    {!schemas.length && <option value="">No accessible schemas</option>}
                    {schemas.map((name) => <option value={name} key={name}>{name}</option>)}
                  </select>
                  <ChevronDown size={14} />
                </span>
              </label>
              {!schemas.length && <span className="sidebar-empty">No accessible schemas were returned.</span>}
              <button className="disconnect-button" onClick={handleDisconnect}><Unplug size={15} /> Disconnect</button>
            </div>
          )}
        </div>

        {sessionId && workspace && (
          <div className="table-navigation">
            <div className="sidebar-section-heading"><span>TABLES IN {schema.toUpperCase()}</span><span className="table-total">{workspace.tables.length}</span></div>
            <div className="table-search">
              <Search size={15} />
              <input placeholder="Find a table" value={tableSearch} onChange={(event) => setTableSearch(event.target.value)} />
            </div>
            <div className="schema-table-list">
              {orderedTables.map((table, index) => (
                <button
                  className={`schema-table-item ${selectedTable === table.name ? "selected" : ""}`}
                  data-name={table.name.toLowerCase()}
                  key={table.name}
                  title={index === 0 ? "Suggested starting point based on schema relationships and available fields" : table.name}
                  hidden={!table.name.toLowerCase().includes(tableSearch.toLowerCase())}
                  onClick={() => { setSelectedTable(table.name); setFilters({}); setAnalysis(null); resetChartFields(); setView("table"); setPage(1); }}
                >
                  <Table2 size={15} /><span>{table.name}</span><small>{table.estimated_rows === null ? "—" : `~${formatValue(table.estimated_rows)}`}</small>
                </button>
              ))}
            </div>
          </div>
        )}

        <div className="sidebar-footer">
          <div className="api-status"><ShieldCheck size={15} /><span>Read-only analytics</span><CircleHelp size={14} /></div>
          <span>SNAPSCHEMA <b>·</b> LOCAL</span>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumbs">Workspace <span>/</span> {schema || "Connect a database"}</div>
          <div className="topbar-actions">
            {sessionId && <span className="secure-badge"><LockKeyhole size={13} /> Secure session</span>}
            <button className="icon-button" title="Refresh schema" onClick={() => sessionId && setSchemaRefresh((value) => value + 1)} disabled={!sessionId}><RefreshCw size={17} /></button>
            <div className="avatar">D</div>
          </div>
        </header>

        <div className="main-inner">
          <section className="hero">
            <div className="hero-orbit orbit-one" />
            <div className="hero-orbit orbit-two" />
            <div className="hero-copy">
              <span className="hero-kicker"><span /> POSTGRESQL ANALYTICS STUDIO</span>
              <h1>Make your data<br /><em>make sense.</em></h1>
              <p>Explore relationships, spot patterns, and build a clearer picture of your data.</p>
              {sessionId && <div className="hero-context"><Database size={14} /> {databaseName} <span>·</span> {schema} <span>·</span> {workspace?.tables.length || "…"} tables</div>}
            </div>
            <div className="hero-art" aria-hidden="true">
              <div className="art-ring ring-a" /><div className="art-ring ring-b" />
              <div className="art-core"><BarChart3 size={38} /></div>
              <span className="art-dot dot-a" /><span className="art-dot dot-b" /><span className="art-dot dot-c" />
            </div>
            <div className="hero-stats">
              <div><span>SCHEMA</span><strong>{schema || "—"}</strong></div>
              <i />
              <div><span>TABLES</span><strong>{workspace?.tables.length ?? "—"}</strong></div>
              <i />
              <div><span>RELATIONSHIPS</span><strong>{workspace?.relationships.length ?? "—"}</strong></div>
            </div>
          </section>

          {error && <div className="alert alert-error"><X size={17} /><span>{error}</span><button onClick={() => setError("")}><X size={16} /></button></div>}
          {notice && <div className="alert alert-notice"><Check size={17} /><span>{notice}</span><button onClick={() => setNotice("")}><X size={16} /></button></div>}

          {!sessionId ? (
            <section className="welcome-grid">
              <div className="welcome-copy">
                <span className="field-label">YOUR DATA, IN CONTEXT</span>
                <h2>A better way to explore PostgreSQL.</h2>
                <p>Connect to any PostgreSQL database using the fields in the sidebar. SnapSchema discovers accessible schemas, reads declared foreign keys, and suggests conventional ID relationships.</p>
                <div className="welcome-features">
                  <div><span className="feature-icon feature-teal"><GitBranch size={17} /></span><span><strong>Relationship-aware</strong><small>Connect related tables without guessing.</small></span></div>
                  <div><span className="feature-icon feature-amber"><BarChart3 size={17} /></span><span><strong>Useful at a glance</strong><small>Filters, summaries, and interactive charts.</small></span></div>
                  <div><span className="feature-icon feature-purple"><ShieldCheck size={17} /></span><span><strong>Your credentials stay private</strong><small>Kept in server memory, never saved to browser storage.</small></span></div>
                </div>
              </div>
              <div className="welcome-visual">
                <div className="visual-top"><span>DATA OVERVIEW</span><span className="visual-window"><i /><i /><i /></span></div>
                <div className="visual-bars">{[42, 68, 51, 84, 61, 93, 72, 100, 79, 88, 59, 76].map((height, index) => <i key={index} style={{ height: `${height}%`, animationDelay: `${index * 45}ms` }} />)}</div>
                <div className="visual-footer"><span>Connect your database to begin</span><span className="visual-pulse" /></div>
              </div>
            </section>
          ) : (
            <>
              <nav className="view-tabs">
                <button className={view === "table" ? "active" : ""} onClick={() => { setView("table"); resetChartFields(); setPage(1); }}><Table2 size={16} /> Explore data</button>
                <button className={view === "joined" ? "active" : ""} onClick={() => { setView("joined"); resetChartFields(); setPage(1); }}><ArrowLeftRight size={16} /> Joined analysis</button>
                <button className={view === "relationships" ? "active" : ""} onClick={() => { setView("relationships"); setPage(1); }}><GitBranch size={16} /> Relationships <span>{workspace?.relationships.length || 0}</span></button>
                <button className={view === "export" ? "active" : ""} onClick={() => { setLastTables(currentTables); setView("export"); }}><ArrowDownToLine size={16} /> Export</button>
              </nav>
              {loading && !workspace ? (
                <div className="loading-workspace"><LoaderCircle className="spin" size={22} /> Reading schema metadata…</div>
              ) : view === "relationships" ? renderRelationships() : view === "export" ? (
                <section className="panel export-panel">
                  <div className="export-illustration"><ArrowDownToLine size={26} /></div>
                  <span className="field-label">TAKE IT WITH YOU</span>
                  <h2>Export the current view.</h2>
                  <p>Your export uses the active table selection and filters. CSV output streams directly from PostgreSQL.</p>
                  <div className="export-summary"><span><Database size={15} /> {exportTables.length ? exportTables.join(" + ") : "Choose a table to export"}</span><span><Filter size={15} /> {Object.keys(filters).length} active filters</span></div>
                  <div className="export-actions">
                    <button className="button button-primary" onClick={() => exportData("csv")} disabled={!exportTables.length}><ArrowDownToLine size={16} /> Download CSV</button>
                    <button className="button button-outline" onClick={() => exportData("xlsx")} disabled={!exportTables.length}><ArrowDownToLine size={16} /> Download Excel</button>
                  </div>
                </section>
              ) : renderAnalysis()}
            </>
          )}
        </div>
      </main>
    </div>
  );
}

export default App;
