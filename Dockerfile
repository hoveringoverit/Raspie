# syntax=docker/dockerfile:1

# Build llama.cpp (CPU-only) and bundle the model for a self-contained Render deploy.
FROM debian:bookworm-slim AS build
# Pinned to a verified llama.cpp release tag (v1.2.0, 2026-12-16) for reproducibility.
# Override with a commit SHA if you need stricter pinning.
ARG LLAMA_CPP_REF=v1.2.0

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    ca-certificates \
    curl \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /src
RUN git clone --depth 1 --branch "${LLAMA_CPP_REF}" https://github.com/ggml-org/llama.cpp.git .

# CPU-only server build. GGML_NATIVE=OFF avoids host-specific instructions that
# may not match Render's runtime CPU. LLAMA_CURL=OFF removes runtime model-download deps.
# BUILD_SHARED_LIBS=OFF prefers static project libs to avoid missing .so at runtime.
RUN cmake -B build \
      -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_SHARED_LIBS=OFF \
      -DLLAMA_BUILD_SERVER=ON \
      -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_CURL=OFF \
      -DGGML_NATIVE=OFF \
      -DGGML_BACKEND_DL=OFF \
    && cmake --build build --target llama-server -j"$(nproc)" \
    && mkdir -p /out/bin /out/lib \
    && cp /src/build/bin/llama-server /out/bin/llama-server \
    && find /src/build -type f \( -name '*.so' -o -name '*.so.*' \) -exec cp -a {} /out/lib/ \; \
    && touch /out/lib/.keep \
    && echo "== built binaries ==" && ls -la /out/bin \
    && echo "== bundled libs ==" && ls -la /out/lib

# Tiny static proxy for custom endpoints (/ , /health, /chat=...) while preserving /v1/*.
FROM golang:1.22-bookworm AS proxy-build
WORKDIR /proxy
COPY proxy.go .
RUN CGO_ENABLED=0 GOOS=linux go build -ldflags="-s -w" -o /raspie-proxy proxy.go

FROM debian:bookworm-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    libgomp1 \
  && rm -rf /var/lib/apt/lists/* \
  && useradd -r -u 10001 -m appuser

WORKDIR /app
COPY --from=build /out/bin/llama-server /usr/local/bin/llama-server
COPY --from=build /out/lib/ /usr/local/lib/llama/
COPY --from=proxy-build /raspie-proxy /usr/local/bin/raspie-proxy
RUN ldconfig /usr/local/lib/llama 2>/dev/null || true

# Bundle the exact requested model during image build to avoid cold-start downloads.
# Source: https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF (LFM2.5-350M-QAD-Q4_0.gguf, 219 MB)
# Pinned to a specific HF revision and verified by SHA256.
ARG MODEL_REVISION=657e078c94084481950a2d555a941481f715536b
ARG MODEL_SHA256=3d10b6ab8fc91a919534b9558e266255aca0bbc7f6d015963599aa9e74e05b1d
RUN mkdir -p /app/models \
  && curl -fL --retry 5 --retry-delay 5 \
       -o /app/models/LFM2.5-350M-QAD-Q4_0.gguf \
       "https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF/resolve/${MODEL_REVISION}/LFM2.5-350M-QAD-Q4_0.gguf" \
  && echo "${MODEL_SHA256}  /app/models/LFM2.5-350M-QAD-Q4_0.gguf" | sha256sum -c - \
  && chown -R appuser:appuser /app

COPY --chown=appuser:appuser entrypoint.sh /app/entrypoint.sh
RUN sed -i 's/\r$//' /app/entrypoint.sh && chmod +x /app/entrypoint.sh

USER appuser

# Render sets PORT at runtime. LLAMA_API_KEY is read natively by llama-server.
ENV HOST=127.0.0.1 \
    PORT=8080 \
    BACKEND_PORT=8081 \
    BACKEND_URL=http://127.0.0.1:8081 \
    MODEL_PATH=/app/models/LFM2.5-350M-QAD-Q4_0.gguf \
    MODEL_ALIAS=raspie \
    CTX_SIZE=1024 \
    THREADS=1 \
    PARALLEL=1 \
    BATCH_SIZE=64 \
    UBATCH_SIZE=32 \
    CACHE_RAM=0 \
    MAX_INFLIGHT=8 \
    MAX_BODY_BYTES=1048576 \
    MAX_TOKENS_DEFAULT=256 \
    MAX_TOKENS_HARD=512 \
    LD_LIBRARY_PATH=/usr/local/lib/llama

EXPOSE 8080

# /health is provided by llama-server and does not require model inference.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${PORT}/health" || exit 1

ENTRYPOINT ["/app/entrypoint.sh"]
