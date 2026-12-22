#!/bin/sh
set -eu

PORT="${PORT:-8080}"
HOST="${HOST:-127.0.0.1}"
BACKEND_PORT="${BACKEND_PORT:-8081}"
BACKEND_URL="${BACKEND_URL:-http://127.0.0.1:${BACKEND_PORT}}"
MODEL_PATH="${MODEL_PATH:-/app/models/LFM2.5-350M-QAD-Q4_0.gguf}"
MODEL_ALIAS="${MODEL_ALIAS:-raspie}"
CTX_SIZE="${CTX_SIZE:-1024}"
THREADS="${THREADS:-1}"
PARALLEL="${PARALLEL:-1}"
BATCH_SIZE="${BATCH_SIZE:-64}"
UBATCH_SIZE="${UBATCH_SIZE:-32}"
CACHE_RAM="${CACHE_RAM:-0}"

# Convenience alias: Render blueprints or users may set API_KEY.
if [ -n "${API_KEY:-}" ] && [ -z "${LLAMA_API_KEY:-}" ]; then
  export LLAMA_API_KEY="$API_KEY"
fi

if [ -z "${LLAMA_API_KEY:-}" ]; then
  echo "WARNING: LLAMA_API_KEY/API_KEY is not set. The API will be unauthenticated." >&2
fi

# Start llama-server on internal port (model loaded once, reused for all requests).
llama-server \
  --model "$MODEL_PATH" \
  --alias "$MODEL_ALIAS" \
  --host "$HOST" \
  --port "$BACKEND_PORT" \
  --ctx-size "$CTX_SIZE" \
  --threads "$THREADS" \
  --threads-batch "$THREADS" \
  --parallel "$PARALLEL" \
  --batch-size "$BATCH_SIZE" \
  --ubatch-size "$UBATCH_SIZE" \
  --cache-ram "$CACHE_RAM" \
  --jinja \
  --temp 0.1 \
  --top-k 50 \
  --repeat-penalty 1.05 \
  --metrics \
  ${EXTRA_ARGS:-} &
LLAMA_PID=$!
PROXY_PID=""

term() {
  kill -TERM "$LLAMA_PID" ${PROXY_PID:-} 2>/dev/null || true
}
trap term INT TERM

# Wait for backend health before exposing public port.
i=0
until curl -fsS "http://127.0.0.1:${BACKEND_PORT}/health" >/dev/null 2>&1; do
  i=$((i+1))
  if ! kill -0 "$LLAMA_PID" 2>/dev/null; then
    echo "llama-server exited during startup" >&2
    exit 1
  fi
  if [ "$i" -gt 300 ]; then
    echo "Timed out waiting for llama-server health" >&2
    kill "$LLAMA_PID" 2>/dev/null || true
    exit 1
  fi
  sleep 1
done

export PORT BACKEND_URL MODEL_ALIAS LLAMA_API_KEY
raspie-proxy &
PROXY_PID=$!

# Exit if either process dies; keep container healthy only while both run.
while kill -0 "$LLAMA_PID" 2>/dev/null && kill -0 "$PROXY_PID" 2>/dev/null; do
  sleep 1
done

echo "A process exited; shutting down." >&2
kill "$LLAMA_PID" "$PROXY_PID" 2>/dev/null || true
wait || true
exit 1