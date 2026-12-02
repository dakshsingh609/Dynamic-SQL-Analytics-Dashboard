import { lazy, Suspense } from "react";
import { BarChart3 } from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const WorldMap = lazy(() => import("./WorldMap.jsx"));

const chartColors = ["#5b5ed3", "#8a78df", "#4f9ad1", "#e1a36f", "#be718e", "#8f9bd4"];

function formatValue(value) {
  if (value === null || value === undefined) return "—";
  const number = Number(value);
  if (!Number.isFinite(number)) return String(value);
  return new Intl.NumberFormat(undefined, {
    maximumFractionDigits: Number.isInteger(number) ? 0 : 2,
  }).format(number);
}

function makeHistogram(rows) {
  const values = rows.map((row) => Number(row.value)).filter(Number.isFinite);
  if (!values.length) return [];
  const minimum = Math.min(...values);
  const maximum = Math.max(...values);
  const count = 10;
  const width = maximum === minimum ? 1 : (maximum - minimum) / count;
  const bins = Array.from({ length: count }, (_, index) => {
    const start = minimum + index * width;
    return { label: `${formatValue(start)} – ${formatValue(start + width)}`, value: 0 };
  });
  for (const value of values) {
    const index = Math.min(count - 1, Math.floor((value - minimum) / width));
    bins[index].value += 1;
  }
  return bins;
}

function ChartView({ type, visualization, rows, measure, aggregation }) {
  const data = type === "histogram" ? makeHistogram(rows) : rows;
  const style = visualization || "bar";
  if (type === "map" || style === "map") {
    return (
      <Suspense fallback={<div className="chart-loading">Preparing world map…</div>}>
        <WorldMap rows={rows || []} measure={measure} aggregation={aggregation} />
      </Suspense>
    );
  }
  if (!data?.length) {
    return (
      <div className="chart-empty">
        <div className="empty-chart-icon"><BarChart3 size={22} /></div>
        <strong>Nothing to chart yet</strong>
        <span>Try a different chart or choose columns with usable values.</span>
      </div>
    );
  }

  const commonMargin = { top: 12, right: 12, bottom: 8, left: 8 };
  if (style === "pie" || style === "donut") {
    return (
      <ResponsiveContainer width="100%" height={320}>
        <PieChart>
          <Pie
            data={data}
            dataKey="value"
            nameKey="label"
            innerRadius={style === "donut" ? 76 : 0}
            outerRadius={116}
            paddingAngle={3}
          >
            {data.map((_, index) => <Cell key={index} fill={chartColors[index % chartColors.length]} />)}
          </Pie>
          <Tooltip formatter={(value) => formatValue(value)} />
          <Legend verticalAlign="bottom" height={30} wrapperStyle={{ fontSize: 10 }} />
        </PieChart>
      </ResponsiveContainer>
    );
  }
  if (style === "line") {
    return (
      <ResponsiveContainer width="100%" height={320}>
        <LineChart data={data} margin={commonMargin}>
          <CartesianGrid stroke="#e8eaf2" vertical={false} />
          <XAxis dataKey="label" tickLine={false} axisLine={false} minTickGap={24} />
          <YAxis tickLine={false} axisLine={false} width={66} />
          <Tooltip formatter={(value) => formatValue(value)} />
          <Line
            type="monotone"
            dataKey="value"
            name={measure || "Value"}
            stroke="#5b5ed3"
            strokeWidth={3}
            dot={{ r: 3, fill: "#5b5ed3" }}
            activeDot={{ r: 6 }}
          />
        </LineChart>
      </ResponsiveContainer>
    );
  }
  if (style === "area") {
    return (
      <ResponsiveContainer width="100%" height={320}>
        <AreaChart data={data} margin={commonMargin}>
          <defs>
            <linearGradient id="trendFill" x1="0" x2="0" y1="0" y2="1">
              <stop offset="0%" stopColor="#6868d8" stopOpacity={0.28} />
              <stop offset="95%" stopColor="#6868d8" stopOpacity={0.01} />
            </linearGradient>
          </defs>
          <CartesianGrid stroke="#e8eaf2" vertical={false} />
          <XAxis dataKey="label" tickLine={false} axisLine={false} minTickGap={24} />
          <YAxis tickLine={false} axisLine={false} width={66} />
          <Tooltip formatter={(value) => formatValue(value)} />
          <Area type="monotone" dataKey="value" name={measure || "Value"} stroke="#5b5ed3" strokeWidth={3} fill="url(#trendFill)" />
        </AreaChart>
      </ResponsiveContainer>
    );
  }
  if (style === "scatter") {
    return (
      <ResponsiveContainer width="100%" height={320}>
        <ScatterChart margin={commonMargin}>
          <CartesianGrid stroke="#e8eaf2" />
          <XAxis type="number" dataKey="x" name="X" tickLine={false} axisLine={false} />
          <YAxis type="number" dataKey="y" name="Y" tickLine={false} axisLine={false} />
          <Tooltip cursor={{ strokeDasharray: "4 4" }} />
          <Scatter data={data} fill="#5b5ed3" fillOpacity={0.58} />
        </ScatterChart>
      </ResponsiveContainer>
    );
  }

  const horizontal = style === "bar";
  return (
    <ResponsiveContainer width="100%" height={320}>
      <BarChart data={data} layout={horizontal ? "vertical" : "horizontal"} margin={commonMargin}>
        <CartesianGrid stroke="#e8eaf2" vertical={false} />
        {horizontal ? (
          <>
            <XAxis type="number" tickLine={false} axisLine={false} />
            <YAxis type="category" dataKey="label" width={118} tickLine={false} axisLine={false} />
          </>
        ) : (
          <>
            <XAxis dataKey="label" tickLine={false} axisLine={false} minTickGap={16} />
            <YAxis tickLine={false} axisLine={false} width={58} />
          </>
        )}
        <Tooltip />
        <Bar dataKey="value" name={measure || "Rows"} radius={horizontal ? [0, 7, 7, 0] : [7, 7, 0, 0]}>
          {data.map((_, index) => <Cell key={index} fill={chartColors[index % chartColors.length]} />)}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

export default ChartView;
