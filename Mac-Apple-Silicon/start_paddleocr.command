#!/bin/bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
mkdir -p outputs

say() { printf '\n[PaddleOCR] %s\n' "$*"; }
fail() {
  say "ERROR: $*"
  say "Press Return to close this window."
  read -r _ || true
  exit 1
}

command -v python3.11 >/dev/null 2>&1 || fail "Python 3.11 is required. Install it from your offline installer, then click this file again."

if [[ ! -x .venv/bin/python ]]; then
  say "Creating the app environment (first run only)…"
  python3.11 -m venv .venv || fail "Could not create .venv. Check the Python 3.11 installation."
fi

PY="$ROOT/.venv/bin/python"
PIP="$ROOT/.venv/bin/pip"
# Keep the app and any selected engine helper on the same virtual environment.
source "$ROOT/.venv/bin/activate"
if ! "$PY" -c 'import fastapi, uvicorn, paddle, paddleocr, pypdfium2' >/dev/null 2>&1; then
  if ! compgen -G "$ROOT/packages/*.whl" >/dev/null; then
    fail "Dependencies are not installed and packages/ has no wheels. Copy the complete macOS Apple Silicon wheelhouse into packages/ and click again."
  fi
  say "Installing dependencies offline from packages/…"
  if ! "$PIP" install --no-index --find-links "$ROOT/packages" -r requirements-offline.txt >> outputs/setup.log 2>&1; then
    tail -n 40 outputs/setup.log || true
    fail "Offline dependency installation failed. Check wheel compatibility and outputs/setup.log."
  fi
fi

# Do not require MLX-VLM at app startup: users may select llama-server instead.
# The selected engine is checked and started lazily by server.py when parsing begins.

for model in PP-DocLayoutV3 PP-LCNet_x1_0_doc_ori UVDoc; do
  [[ -f "$ROOT/models/$model/inference.pdiparams" ]] || fail "Missing models/$model/inference.pdiparams. Copy the compatible local model folder into models/."
done

port_is_open() {
  "$PY" - "$1" <<'PYPORT'
import socket,sys
s=socket.socket(); s.settimeout(.25)
try: s.connect(("127.0.0.1",int(sys.argv[1]))); print("yes")
except OSError: print("no")
finally: s.close()
PYPORT
}
[[ "$(port_is_open 7860)" == "no" ]] || fail "Port 7860 is already in use. Close the other app and click this launcher again."

export PADDLEOCR_DEFAULT_DEVICE=cpu
export PADDLEOCR_DEFAULT_ENGINE=original
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

say "Starting the PaddleOCR web app on port 7860…"
"$PY" app.py >> outputs/webapp.log 2>&1 &
APP_PID=$!
cleanup() {
  say "Stopping the local app and its selected inference service…"
  kill "$APP_PID" 2>/dev/null || true
  wait "$APP_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
ready=0
for _ in $(seq 1 60); do
  if ! kill -0 "$APP_PID" 2>/dev/null; then
    tail -n 40 outputs/webapp.log || true
    fail "The web app exited. Check outputs/webapp.log."
  fi
  if "$PY" - <<'PYREADY' >/dev/null 2>&1
import urllib.request
urllib.request.urlopen('http://127.0.0.1:7860/api/config', timeout=1).read()
PYREADY
  then ready=1; break; fi
  sleep 1
done
[[ "$ready" == "1" ]] || { tail -n 40 outputs/webapp.log || true; fail "The web app did not become ready. Check outputs/webapp.log."; }

say "Opening PaddleOCR Local Web in your browser…"
open "http://127.0.0.1:7860"
say "Running. Choose Original (MLX) or llama-server GGUF in Parse settings. The selected VLM starts only when you launch a parse. Leave this Terminal open; Control-C stops the app and its active VLM server."
say "Logs: outputs/webapp.log, outputs/mlx-vlm.log, and outputs/llama-server.log"
wait "$APP_PID"
