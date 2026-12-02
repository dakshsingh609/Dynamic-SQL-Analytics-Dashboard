# SnapSchema

An interactive React workspace for exploring PostgreSQL databases, schema relationships, filtered data, and visual summaries. A FastAPI service handles connection and query work; the browser never stores database passwords.

## Highlights

- Connect to any accessible PostgreSQL database using its host, port, database, username, password, and SSL mode
- Discover schemas, tables, columns, and row-count estimates
- Rank useful tables and relationships, then open a recommended connected view when a safe match exists
- Read declared foreign keys, including composite keys, and infer conservative snake_case or camelCase ID/key relationships to matching primary keys
- Search and select connected tables without an arbitrary table-count cap; disconnected tables are marked unavailable, and bridge tables are joined automatically
- Automatically choose a chart that fits the available date, category, and numeric fields, or select a bar, column, line, area, pie, donut, histogram, or scatter plot
- Map country-level data as an interactive world choropleth using country names or ISO-2, ISO-3, and numeric codes; choose record count or a numeric aggregation
- Searchable categorical filters, plus numeric and date ranges across the selected tables
- Explore interactive charts, KPIs, and paginated results
- Export the filtered result set as CSV or Excel
- Keep credentials in server memory for the connection session; they expire after inactivity
- Keep the desktop navigation and workspace header fixed while the analysis area scrolls independently

The analytics are schema-adaptive, not universal: they depend on database permissions, recognizable relationships, supported data types, and meaningful field names. The bundled map covers world countries; state, city, and custom-region maps require matching boundary data.

## Run locally

Install the Python dependencies:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
```

Start the API in one terminal:

```powershell
python -m uvicorn api:app --reload --host 127.0.0.1 --port 8000
```

Start the React development server in a second terminal:

```powershell
Set-Location frontend
npm install
npm run dev
```

Open the local URL printed by Vite (normally `http://127.0.0.1:5173`).

For a single-process deployment, build the React app and run the API:

```powershell
Set-Location frontend
npm install
npm run build
Set-Location ..
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

The API serves the built UI from `frontend/dist`.

The older `dashboard4.py` Streamlit entry point is retained for compatibility; the React application is the recommended interface.
