import { useMemo, useState } from "react";
import isoCountries from "i18n-iso-countries";
import enLocale from "i18n-iso-countries/langs/en.json";
import { Globe2 } from "lucide-react";
import { ComposableMap, Geography, Geographies } from "react-simple-maps";
import worldGeography from "world-atlas/countries-110m.json";

isoCountries.registerLocale(enLocale);

const mapColors = ["#eff0ff", "#d4d4fa", "#aaa7ef", "#7772dc", "#4543a8"];

function countryNumericCode(label) {
  const value = String(label ?? "").trim();
  if (/^\d{1,3}$/.test(value)) return value.padStart(3, "0");

  const normalized = value.normalize("NFKD").replace(/\p{Diacritic}/gu, "");
  const alpha3 = [value, normalized]
    .map((candidate) => {
      const upper = candidate.toUpperCase();
      if (candidate.length === 2) {
        return isoCountries.alpha2ToAlpha3(upper)
          || isoCountries.getAlpha3Code(candidate, "en");
      }
      if (/^[A-Z]{3}$/.test(upper) && isoCountries.alpha3ToNumeric(upper)) {
        return upper;
      }
      return isoCountries.getAlpha3Code(candidate, "en");
    })
    .find(Boolean);
  const numeric = alpha3 && isoCountries.alpha3ToNumeric(alpha3);
  return numeric ? String(numeric).padStart(3, "0") : null;
}

function colorForValue(value, minimum, maximum) {
  const ratio = maximum === minimum ? 1 : (value - minimum) / (maximum - minimum);
  const index = Math.min(mapColors.length - 1, Math.floor(ratio * mapColors.length));
  return mapColors[index];
}

function WorldMap({ rows, measure, aggregation = "count" }) {
  const [hoveredCountry, setHoveredCountry] = useState(null);
  const { values, minimum, maximum, unmatched } = useMemo(() => {
    const countryValues = new Map();
    let unmatchedRows = 0;
    for (const row of rows) {
      const code = countryNumericCode(row.label);
      const value = Number(row.value);
      if (!code || !Number.isFinite(value)) {
        unmatchedRows += 1;
        continue;
      }
      countryValues.set(code, (countryValues.get(code) || 0) + value);
    }
    const allValues = [...countryValues.values()];
    return {
      values: countryValues,
      minimum: allValues.length ? Math.min(...allValues) : 0,
      maximum: allValues.length ? Math.max(...allValues) : 0,
      unmatched: unmatchedRows,
    };
  }, [rows]);

  if (!values.size) {
    return (
      <div className="chart-empty">
        <div className="empty-chart-icon"><Globe2 size={22} /></div>
        <strong>No countries matched</strong>
        <span>Choose a country field containing country names, ISO-2, ISO-3, or numeric ISO codes.</span>
      </div>
    );
  }

  const metricLabel = aggregation === "count"
    ? "Records"
    : `${aggregation} ${measure || "value"}`;

  return (
    <div className="world-map-view">
      <div className="world-map-header">
        <div>
          <strong>{metricLabel} by country</strong>
          <span>{values.size} countries with data</span>
        </div>
        {hoveredCountry && (
          <div className="map-tooltip" role="status">
            <strong>{hoveredCountry.name}</strong>
            <span>{formatCount(hoveredCountry.value)} {metricLabel.toLowerCase()}</span>
          </div>
        )}
      </div>
      <ComposableMap
        aria-label="World map showing data by country"
        className="world-map-svg"
        width={900}
        height={455}
        projection="geoNaturalEarth1"
        projectionConfig={{ scale: 155 }}
      >
        <Geographies geography={worldGeography}>
          {({ geographies }) => geographies.map((geography) => {
            const code = String(geography.id).padStart(3, "0");
            const value = values.get(code);
            const fill = value === undefined
              ? "#e8eaf2"
              : colorForValue(value, minimum, maximum);
            return (
              <Geography
                key={geography.rsmKey}
                geography={geography}
                aria-label={value === undefined
                  ? geography.properties.name
                  : `${geography.properties.name}: ${formatCount(value)} ${metricLabel.toLowerCase()}`}
                fill={fill}
                stroke="#ffffff"
                strokeWidth={0.55}
                style={{
                  default: { outline: "none" },
                  hover: { fill: value === undefined ? "#d4d7e4" : "#f0a77f", outline: "none" },
                  pressed: { outline: "none" },
                }}
                onMouseEnter={() => {
                  if (value !== undefined) {
                    setHoveredCountry({ name: geography.properties.name, value });
                  }
                }}
                onMouseLeave={() => setHoveredCountry(null)}
              />
            );
          })}
        </Geographies>
      </ComposableMap>
      <div className="world-map-legend">
        <span>{formatCount(minimum)}</span>
        <div className="map-legend-gradient" />
        <span>{formatCount(maximum)}</span>
      </div>
      {unmatched > 0 && (
        <p className="world-map-note">
          {unmatched} value{unmatched === 1 ? "" : "s"} could not be matched to a world country.
        </p>
      )}
    </div>
  );
}

function formatCount(value) {
  return new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 }).format(value);
}

export default WorldMap;
