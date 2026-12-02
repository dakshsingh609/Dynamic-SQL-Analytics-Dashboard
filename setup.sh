#!/usr/bin/env bash
set -euo pipefail

python -m pip install -r requirements.txt
npm --prefix frontend install
npm --prefix frontend run build
python -m uvicorn api:app --host 127.0.0.1 --port 8000
