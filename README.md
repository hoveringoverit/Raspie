# Raspie Inference API (Render Free)

Minimal, standalone inference service named **Raspie**, powered by **`LiquidAI/LFM2.5-350M-GGUF`** (`LFM2.5-350M-QAD-Q4_0.gguf`, 219 MB, QAD Q4_0) via native **`llama.cpp` `llama-server`** (CPU-only).

No Python, PyTorch, Ollama, or extra middleware. The model is bundled into the Docker image at build time so cold starts do not download weights. The service exposes an OpenAI-compatible API and gives the assistant a default Raspie personality (configurable via `chat_template.jinja`).

## Reviewed sources (before implementation)

- Model card / files: https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF
  - Confirmed file: `LFM2.5-350M-QAD-Q4_0.gguf` (219 MB)
  - Model card recommends LFM2.5 sampling defaults: `temperature 0.1`, `top-k 50`, `repeat-penalty 1.05`.
  - GGUF contains the chat template; server is started with `--jinja`.
- llama.cpp server docs: https://github.com/ggml-org/llama.cpp/tree/master/tools/server
  - OpenAI-compatible endpoints (`/v1/chat/completions`, `/v1/models`, etc.)
  - Native auth via `--api-key` / `LLAMA_API_KEY` / `--api-key-file`
  - Health endpoint: `GET /health`
  - Metrics: `GET /metrics` (Prometheus)

## Design choices (Render Free: 512 MB RAM, 0.1 vCPU)

- **Native server only**: `llama-server` binary runs directly (no wrapper API layer, no Python sidecar).
- **Model loaded once**: process starts once, keeps model mapped/loaded, serves all requests.
- **Memory-mapped weights**: llama.cpp mmap default is used (no `--mlock`, no `--no-mmap`) to minimize RSS.
- **Latency/memory defaults** (tunable via env):
  - `--ctx-size 1024` (`CTX_SIZE`) ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â caps KV cache memory.
  - `--threads 1` / `--threads-batch 1` (`THREADS`) ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â avoids thread contention on 0.1 vCPU.
  - `--parallel 1` (`PARALLEL`) ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â single inference slot = predictable memory/latency.
  - `--batch-size 64 --ubatch-size 32` (`BATCH_SIZE`, `UBATCH_SIZE`) ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â smaller runtime buffers than defaults.
  - `--cache-ram 0` ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â disables prompt cache RAM to reduce footprint.
- **Quality preserved**: uses the model's GGUF chat template (`--jinja`) and LFM2.5-recommended sampling defaults (`temp 0.1`, `top-k 50`, `repeat-penalty 1.05`); clients can override per request.
- **CPU-only portable build**: `GGML_NATIVE=OFF`, no CURL runtime model downloads.
- **Bundled model**: Docker build downloads the GGUF into the image (no cold-start model fetch).
- **Render port binding**: entrypoint reads `PORT` and binds `0.0.0.0:$PORT`.
- **Auth**: set `LLAMA_API_KEY` (or `API_KEY` alias). llama-server enforces it natively.

These are conservative defaults for the 512 MB / 0.1 vCPU limit. Validate with the included benchmark script on the actual Render service before changing them.

## Repository layout

- `Dockerfile` - multi-stage build (build llama.cpp, bundle model, minimal runtime)
- `entrypoint.sh` - maps Render env vars to `llama-server` flags
- `chat_template.jinja` - default Raspie chat template/system personality
- `render.yaml` - Render Blueprint (free plan, health check, API key env var)
- `README.md` - this file

## API surface

- `GET /` - returns `raspie is running`
- `GET /health` - real backend health check (proxied to llama-server `/health`; used by Render)
- `GET /chat=<message>` (or `/chat?message=...`) - simple chat endpoint (returns plain text)
- `POST /v1/chat/completions` - OpenAI-compatible chat completions (streaming and non-streaming)
- `POST /v1/completions` - OpenAI-compatible completions
- `GET /v1/models` - model info
- `GET /metrics` - Prometheus metrics

The public proxy serves `/`, `/health`, and `/chat`; all other paths (including `/v1/*`) are proxied to the native llama-server backend.

Authentication: when `LLAMA_API_KEY` is set, `/chat` and all OpenAI/llama-server endpoints require `Authorization: Bearer <LLAMA_API_KEY>` (or `X-Api-Key`). `/` and `/health` remain public for basic liveness/Render health checks.

## Deploy to Render (Free)

1. Push this repo to GitHub/GitLab.
2. In Render, create a new **Blueprint** (or Web Service from Docker) pointing at the repo.
3. Render will use `render.yaml`. Plan is `free`, health check is `/health`.
4. Set/confirm `LLAMA_API_KEY` (Blueprint generates one). 
5. Deploy. First build is slower because it compiles llama.cpp and downloads the 219 MB model.

Local Docker smoke test (validate build/runtime before Render):

```bash
docker build -t raspie .
docker run --rm -p 8080:8080 -e PORT=8080 -e LLAMA_API_KEY=local-test raspie
# in another shell:
curl -sS http://localhost:8080/
curl -sS http://localhost:8080/health
curl -sS -H "Authorization: Bearer local-test" "http://localhost:8080/chat=Hello"
```

Optional binary dependency check inside the image:

```bash
docker run --rm --entrypoint /bin/sh raspie -lc "ldd /usr/local/bin/llama-server || true"
```

## Usage examples

Replace `$BASE_URL` and `$API_KEY`.

### Home

```bash
curl -sS "$BASE_URL/"
# raspie is running
```

### Health

```bash
curl -sS "$BASE_URL/health"
```

### Simple chat

```bash
curl -sS "$BASE_URL/chat=Hello%20who%20are%20you" \
  -H "Authorization: Bearer $API_KEY"
```

### Non-streaming chat completion

```bash
curl -sS "$BASE_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $API_KEY" \
  -d '{
    "model": "raspie",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "Summarize why small models are useful on edge devices."}
    ],
    "temperature": 0.1,
    "top_k": 50,
    "repeat_penalty": 1.05,
    "max_tokens": 128,
    "stream": false
  }'
```

### Streaming chat completion

```bash
curl -N "$BASE_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $API_KEY" \
  -d '{
    "model": "raspie",
    "messages": [{"role": "user", "content": "Give 3 bullet points on CPU inference."}],
    "temperature": 0.1,
    "max_tokens": 128,
    "stream": true
  }'
```

### Structured JSON output (JSON schema)

```bash
curl -sS "$BASE_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $API_KEY" \
  -d '{
    "model": "raspie",
    "messages": [
      {"role":"user","content":"Extract fields. Text: Alice loved the fast API."}
    ],
    "temperature": 0.1,
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "extraction",
        "schema": {
          "type": "object",
          "properties": {
            "name": {"type": "string"},
            "sentiment": {"type": "string", "enum": ["positive","neutral","negative"]}
          },
          "required": ["name","sentiment"],
          "additionalProperties": false
        }
      }
    }
  }'
```

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `8080` | Render-provided listen port (mapped to `--port`). |
| `HOST` | `0.0.0.0` | Bind address. |
| `LLAMA_API_KEY` | *(empty)* | API key (native llama-server auth). **Set this in production.** |
| `API_KEY` | *(empty)* | Alias for `LLAMA_API_KEY` (entrypoint maps it). |
| `MODEL_PATH` | `/app/models/LFM2.5-350M-QAD-Q4_0.gguf` | Model path inside container. |
| `CHAT_TEMPLATE_FILE` | `/app/chat_template.jinja` | Jinja chat template (injects default Raspie system persona when none is provided). |
| `MODEL_ALIAS` | `raspie` | API model name/alias returned by server. |
| `CTX_SIZE` | `1024` | Context window (`--ctx-size`). Lower to `512` if RAM is tight. |
| `THREADS` | `1` | CPU threads (`--threads`, `--threads-batch`). Keep at `1` on 0.1 vCPU. |
| `PARALLEL` | `1` | Concurrent inference slots (`--parallel`). |
| `BATCH_SIZE` | `64` | Logical batch (`--batch-size`). Benchmark 32/64/128/256. |
| `UBATCH_SIZE` | `32` | Physical batch (`--ubatch-size`). Smaller = lower peak RAM. Benchmark 16/32/64/256. |
| `CACHE_RAM` | `0` | Prompt-cache RAM in MiB (`--cache-ram`). `0` = disabled for deterministic RAM; try small bounded values (e.g. `16`) only after measuring RSS. |
| `MAX_INFLIGHT` | `8` | Max concurrent admitted `/chat` + `/v1/*` requests; excess returns `429`. |
| `MAX_BODY_BYTES` | `1048576` | Max request body size for admitted API requests (bytes). |
| `EXTRA_ARGS` | *(empty)* | Extra `llama-server` flags for tuning (use carefully). |

## Benchmarking & load testing (run on the deployed Render service)

This environment was **not** used to deploy to Render or execute real load tests, so **no Render-side latency/throughput/RAM numbers are claimed here**. Run the checks below against the deployed URL.

### Smoke / latency

```bash
BASE_URL="https://<your-service>.onrender.com"
API_KEY="<your-key>"

curl -sS "$BASE_URL/health"

# Non-streaming (latency + usage/timings)
curl -sS "$BASE_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $API_KEY" \
  -d '{"model":"raspie","messages":[{"role":"system","content":"You are a concise, accurate assistant."},{"role":"user","content":"Summarize in 3 bullet points: Render free instances have 512MB RAM and 0.1 CPU. Small models must be memory efficient and handle cold starts."}],"temperature":0.1,"max_tokens":128,"stream":false}'

# Streaming (observe TTFT = first content chunk)
curl -N "$BASE_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $API_KEY" \
  -d '{"model":"raspie","messages":[{"role":"user","content":"Explain in two sentences what a health check endpoint is used for."}],"temperature":0.1,"max_tokens":96,"stream":true}'
```

### Sustained load (100 / 500 / 1000 consecutive requests)

Run sequentially (matches `PARALLEL=1` and avoids overwhelming 0.1 vCPU). Record P50/P95/P99 latency, errors, and memory over time.

```bash
BASE_URL="https://<your-service>.onrender.com" API_KEY="<your-key>" python3 - <<'PY'
import json, os, time, urllib.request, statistics
base=os.environ['BASE_URL']; key=os.environ['API_KEY']
def call(i):
    body={"model":"raspie","messages":[{"role":"user","content":f"Classify sentiment as positive/neutral/negative: request {i}. I liked the fast response."}],"temperature":0.1,"max_tokens":16,"stream":False}
    req=urllib.request.Request(base+"/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type":"application/json","Authorization":"Bearer "+key})
    t0=time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=300) as r: data=json.loads(r.read())
        dt=time.perf_counter()-t0
        return dt, None, data.get("usage",{}).get("completion_tokens")
    except Exception as e:
        return time.perf_counter()-t0, str(e), None
for n in (100,500,1000):
    lats=[]; errs=0; toks=0; t0=time.perf_counter()
    for i in range(n):
        dt,err,ct=call(i); lats.append(dt); errs+= 1 if err else 0; toks+= ct or 0
    total=time.perf_counter()-t0
    lats_sorted=sorted(lats)
    def pct(p): return lats_sorted[min(int(len(lats_sorted)*p)-1, len(lats_sorted)-1)]
    print(f"n={n} total_s={total:.2f} rps={n/total:.3f} tok_s={toks/total:.3f} err={errs} p50={pct(0.50):.3f}s p95={pct(0.95):.3f}s p99={pct(0.99):.3f}s max={max(lats):.3f}s")
PY
```

Monitor during the run:
- **Peak RAM / memory growth**: Render dashboard memory graph (target < 450 MB, no steady climb).
- **CPU**: Render dashboard CPU.
- **TTFT/token throughput**: from `timings`/`usage` fields (include in a sampled request).
- **Errors/timeouts**: non-2xx responses, connection errors.
- **Latency drift**: compare p50/p95 early vs late in the run (should be flat with fixed config).

### Backpressure / overload behavior

- `PARALLEL=1` means only one inference runs at a time; extra requests queue inside llama-server. This protects memory but increases latency under burst load.
- For Render Free (0.1 vCPU), keep clients bounded (max concurrency 1-2, set client timeouts, cap `max_tokens`).
- If you observe queue buildup or timeouts, reduce load or scale up off free tier. There is no external middleware adding rate limiting; llama-server is the only service process (by design, to minimize overhead).

Suggested benchmark matrix:

| Case | Setting | What to record |
|---|---|---|
| Baseline | `CTX_SIZE=1024 THREADS=1 PARALLEL=1` | latency, TTFT, tok/s, peak RSS |
| CPU check | `THREADS=2` (only if stable) | tok/s delta vs RSS/CPU throttling |
| Context check | `CTX_SIZE=512` / `1024` | RSS and latency impact |

## Sustained-performance guardrails (configured, native llama-server only)

- **Persistent model residency**: single `llama-server` process; GGUF loaded/mmaped once at startup; no per-request reload.
- **Memory bounded**: mmap weights, `--parallel 1` (one slot/KV), fixed `--ctx-size 1024`, `--batch-size 64 --ubatch-size 32`, `--cache-ram 0` (no prompt-cache RAM growth), no mlock.
- **CPU bounded**: `--threads 1 --threads-batch 1` (no oversubscription on 0.1 vCPU). Build is portable (`GGML_NATIVE=OFF`) for Render CPU compatibility.
- **Inference/context reuse**: single-slot server reuses the loaded model/weights; with `--cache-ram 0` cross-slot prompt cache is disabled to keep RAM deterministic (tradeoff: less prefix-cache benefit, safer memory).
- **Queueing/backpressure**: `--parallel 1` bounds active inference to 1 inside llama-server. The proxy adds bounded admission control (`MAX_INFLIGHT`, default 8) for `/chat` and `/v1/*`; excess requests get `429` + `Retry-After` (no unbounded in-process queue). Request bodies are capped (`MAX_BODY_BYTES`, default 1 MiB).
- **Cancellation/timeouts**: streaming responses stop on client disconnect (llama-server behavior); clients should set request timeouts and `max_tokens`.
- **Output reliability**: model chat template (`--jinja`, custom Raspie template), LFM2.5-recommended sampling defaults; JSON-schema constrained decoding supported via `response_format.json_schema`.

**Not implemented (would require extra middleware / not safely supported here):**
- Application-layer response cache / request deduplication (no Redis/middleware by design).
- Explicit HTTP 429 rate-limit gateway (would require proxy/middleware).
- Custom async queue with max-depth config beyond llama-server's single-slot behavior.

## Known limitations / honest notes

- **Not benchmarked on Render in this workspace.** Actual peak RSS, cold-start time, tokens/sec, p50/p95/p99 latency, error rates, and memory growth under 100/500/1000 requests must be measured on the deployed Render service.
- **0.1 vCPU is the main bottleneck.** Sustained throughput will be low; this is a platform limit. The service is configured for stability/minimal RAM, not high concurrency.
- **512 MB RAM is tight.** Defaults target <450 MB but this is not a verified Render measurement. If OOM occurs, reduce `CTX_SIZE` (e.g. 512) and/or `BATCH_SIZE`/`UBATCH_SIZE`.
- **Cold starts**: Render free services sleep. Bundled model avoids download but not process/model startup.
- **Backpressure is minimal by design** (no extra middleware). `PARALLEL=1` bounds inference concurrency; queueing beyond that can increase tail latency. For strict rate limiting, place a gateway in front (adds overhead/memory) or use a larger tier.
- **API key required for real use.** If `LLAMA_API_KEY` is unset, entrypoint warns and starts unauthenticated (local testing only).
- **Model license**: LFM2.5 uses LFM1.0 license (see model card). Review before production use.
