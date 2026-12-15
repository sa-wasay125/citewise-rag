#!/usr/bin/env bash
# Start the API on an internal port and the UI on the public one ($PORT, 7860 on Spaces).
set -e
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 &
exec streamlit run frontend/app.py \
  --server.port "${PORT:-7860}" --server.address 0.0.0.0 \
  --server.headless true --server.enableXsrfProtection false
