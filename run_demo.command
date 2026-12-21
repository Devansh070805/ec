#!/bin/bash
# Double-click to start the Support Desk demo. Uses port 3000, or the next free port if 3000 is taken.
cd "$(dirname "$0")"
if ! command -v python3 >/dev/null; then echo "python3 not found. Install Python 3 from python.org and double-click again."; read -n 1 -s -r -p "Press any key to close"; exit 1; fi
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install -q -r requirements.txt
if ! python -c "import models, joblib; joblib.load('data/models.joblib')" 2>/dev/null; then
  echo "Saved model does not load with this scikit-learn version: rebuilding it (a few minutes)..."
  python generator.py && python models.py
fi
PORT=$(python - <<'PY'
import socket
for p in range(3000, 3100):
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", p)); s.close(); print(p); break
    except OSError:
        s.close()
PY
)
echo "Starting demo on http://localhost:$PORT  (leave this window open; close it to stop the demo)"
(sleep 6; open "http://localhost:$PORT") &
streamlit run app.py --server.port "$PORT" --server.headless true
