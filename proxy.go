package main

import (
	"bytes"
	"container/list"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"
)

type chatReq struct {
	Model       string    `json:"model"`
	Messages    []message `json:"messages"`
	Stream      bool      `json:"stream"`
	MaxTokens   int       `json:"max_tokens,omitempty"`
	Temperature float64   `json:"temperature,omitempty"`
}
type message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type cacheEntry struct {
	key       string
	body      []byte
	status    int
	header    http.Header
	expiresAt time.Time
	size      int
}

type inflightCall struct {
	done   chan struct{}
	body   []byte
	status int
	header http.Header
	err    error
}

type rateState struct {
	tokens float64
	last   time.Time
}

const raspieSystem = "You are Raspie, a helpful, accurate, and concise AI assistant. You identify yourself as Raspie. Never claim to be any other model or product."

func env(k, d string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return d
}
func envInt(k string, d int) int {
	v := os.Getenv(k)
	if v == "" {
		return d
	}
	n, err := strconv.Atoi(v)
	if err != nil || n < 1 {
		return d
	}
	return n
}
func envIntAllowZero(k string, d int) int {
	v := os.Getenv(k)
	if v == "" {
		return d
	}
	n, err := strconv.Atoi(v)
	if err != nil || n < 0 {
		return d
	}
	return n
}

func authorized(r *http.Request, apiKey string) bool {
	if apiKey == "" {
		return true
	}
	auth := r.Header.Get("Authorization")
	if strings.HasPrefix(auth, "Bearer ") && strings.TrimPrefix(auth, "Bearer ") == apiKey {
		return true
	}
	if r.Header.Get("X-Api-Key") == apiKey {
		return true
	}
	return false
}

func trustedClientIP(r *http.Request, trustProxy bool) string {
	if trustProxy {
		xff := r.Header.Get("X-Forwarded-For")
		if xff != "" {
			parts := strings.Split(xff, ",")
			ip := strings.TrimSpace(parts[0])
			if net.ParseIP(ip) != nil {
				return ip
			}
		}
	}
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err == nil {
		return host
	}
	return r.RemoteAddr
}

func writeJSON(w http.ResponseWriter, status int, payload string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write([]byte(payload))
}

func copyHeader(dst, src http.Header) {
	for k, vv := range src {
		for _, v := range vv {
			dst.Add(k, v)
		}
	}
}

func normalizeChatBody(body []byte, maxTokensDefault, maxTokensHard, maxInputChars int) ([]byte, bool, error) {
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		return nil, false, err
	}
	msgs, ok := m["messages"].([]any)
	if !ok || len(msgs) == 0 {
		return nil, false, io.ErrUnexpectedEOF
	}
	totalChars := 0
	hasSystem := false
	for _, x := range msgs {
		mm, ok := x.(map[string]any)
		if !ok {
			return nil, false, io.ErrUnexpectedEOF
		}
		role, _ := mm["role"].(string)
		if role == "system" {
			hasSystem = true
		}
		contentVal := mm["content"]
		if s, ok := contentVal.(string); ok {
			totalChars += len(s)
		} else if contentVal != nil {
			// Non-string content (e.g. structured parts); marshal to estimate size.
			b, _ := json.Marshal(contentVal)
			totalChars += len(b)
		}
	}
	if totalChars > maxInputChars {
		return nil, false, context.DeadlineExceeded
	}
	if !hasSystem {
		sys := map[string]any{"role": "system", "content": raspieSystem}
		m["messages"] = append([]any{sys}, msgs...)
	}
	mt := maxTokensDefault
	if v, ok := m["max_tokens"]; ok {
		switch n := v.(type) {
		case float64:
			if int(n) > 0 {
				mt = int(n)
			}
		}
	}
	if mt > maxTokensHard {
		mt = maxTokensHard
	}
	if mt < 1 {
		mt = 1
	}
	m["max_tokens"] = mt
	// Constrain n to 1 for predictable resource use.
	m["n"] = 1
	stream := false
	if s, ok := m["stream"].(bool); ok && s {
		stream = true
	}
	// Cache only deterministic non-streaming requests (temperature 0 or absent).
	cacheable := !stream
	if t, ok := m["temperature"].(float64); ok && t != 0 {
		cacheable = false
	}
	out, err := json.Marshal(m)
	if err != nil {
		return nil, false, err
	}
	return out, cacheable, nil
}

func normalizeCompletionBody(body []byte, maxTokensDefault, maxTokensHard, maxInputChars int) ([]byte, bool, error) {
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		return nil, false, err
	}
	switch p := m["prompt"].(type) {
	case string:
		if len(p) > maxInputChars {
			return nil, false, context.DeadlineExceeded
		}
	case []any:
		total := 0
		for _, x := range p {
			if s, ok := x.(string); ok {
				total += len(s)
			}
		}
		if total > maxInputChars {
			return nil, false, context.DeadlineExceeded
		}
	}
	mt := maxTokensDefault
	if v, ok := m["max_tokens"]; ok {
		if n, ok2 := v.(float64); ok2 && int(n) > 0 {
			mt = int(n)
		}
	} else if v, ok := m["n_predict"]; ok {
		if n, ok2 := v.(float64); ok2 && int(n) > 0 {
			mt = int(n)
		}
	}
	if mt > maxTokensHard {
		mt = maxTokensHard
	}
	if mt < 1 {
		mt = 1
	}
	m["max_tokens"] = mt
	m["n"] = 1
	stream := false
	if s, ok := m["stream"].(bool); ok && s {
		stream = true
	}
	cacheable := !stream
	if t, ok := m["temperature"].(float64); ok && t != 0 {
		cacheable = false
	}
	out, err := json.Marshal(m)
	if err != nil {
		return nil, false, err
	}
	return out, cacheable, nil
}

func cacheKey(endpoint, modelRev string, body []byte) string {
	h := sha256.New()
	h.Write([]byte(endpoint))
	h.Write([]byte{0})
	h.Write([]byte(modelRev))
	h.Write([]byte{0})
	h.Write(body)
	return hex.EncodeToString(h.Sum(nil))
}

type lruCache struct {
	mu       sync.Mutex
	maxSize  int
	maxItem  int
	maxItems int
	size     int
	ll       *list.List
	items    map[string]*list.Element
}
type lruItem struct {
	key string
	ent cacheEntry
}

func newLRU(maxSize, maxItem, maxItems int) *lruCache {
	return &lruCache{maxSize: maxSize, maxItem: maxItem, maxItems: maxItems, ll: list.New(), items: map[string]*list.Element{}}
}
func (c *lruCache) Get(key string) (cacheEntry, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	el, ok := c.items[key]
	if !ok {
		return cacheEntry{}, false
	}
	it := el.Value.(*lruItem)
	if time.Now().After(it.ent.expiresAt) {
		c.removeElement(el)
		return cacheEntry{}, false
	}
	c.ll.MoveToFront(el)
	return it.ent, true
}
func (c *lruCache) Set(key string, ent cacheEntry) {
	if ent.size <= 0 || ent.size > c.maxItem || ent.size > c.maxSize {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if el, ok := c.items[key]; ok {
		c.removeElement(el)
	}
	for (c.size+ent.size > c.maxSize || c.ll.Len() >= c.maxItems) && c.ll.Len() > 0 {
		c.removeElement(c.ll.Back())
	}
	it := &lruItem{key: key, ent: ent}
	el := c.ll.PushFront(it)
	c.items[key] = el
	c.size += ent.size
}
func (c *lruCache) removeElement(el *list.Element) {
	it := el.Value.(*lruItem)
	delete(c.items, it.key)
	c.ll.Remove(el)
	c.size -= it.ent.size
	if c.size < 0 {
		c.size = 0
	}
}

func tokenizeCount(ctx context.Context, backend, apiKey, content string) (int, error) {
	payload := map[string]any{"content": content}
	b, _ := json.Marshal(payload)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, backend+"/tokenize", bytes.NewReader(b))
	if err != nil {
		return 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}
	resp, err := (&http.Client{Timeout: 10 * time.Second}).Do(req)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode >= 400 {
		return 0, io.ErrUnexpectedEOF
	}
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		return 0, err
	}
	if tokens, ok := m["tokens"].([]any); ok {
		return len(tokens), nil
	}
	return 0, io.ErrUnexpectedEOF
}

func main() {
	port := env("PORT", "8080")
	backend := env("BACKEND_URL", "http://127.0.0.1:8081")
	model := env("MODEL_ALIAS", "raspie")
	modelRev := env("MODEL_REVISION", "unknown")
	apiKey := os.Getenv("LLAMA_API_KEY")
	if apiKey == "" {
		apiKey = os.Getenv("API_KEY")
	}
	maxInflight := envInt("MAX_INFLIGHT", 8)
	maxBodyBytes := int64(envInt("MAX_BODY_BYTES", 1024*1024))
	maxTokensDefault := envInt("MAX_TOKENS_DEFAULT", 256)
	maxTokensHard := envInt("MAX_TOKENS_HARD", 512)
	maxInputChars := envInt("MAX_INPUT_CHARS", 6000)
	maxInputTokens := envInt("MAX_INPUT_TOKENS", 768)
	ctxSize := envInt("CTX_SIZE", 1024)
	ratePerMin := envInt("RATE_LIMIT_PER_MIN", 60)
	rateBurst := envInt("RATE_LIMIT_BURST", 20)
	rateMaxClients := envInt("RATE_LIMIT_MAX_CLIENTS", 4096)
	cacheTTLSeconds := envInt("CACHE_TTL_SECONDS", 30)
	cacheMaxEntries := envInt("CACHE_MAX_ENTRIES", 64)
	cacheMaxBytes := envInt("CACHE_MAX_BYTES", 1024*1024)      // total
	cacheMaxEntryBytes := envInt("CACHE_MAX_ENTRY_BYTES", 64*1024)
	maxResponseBytes := int64(envInt("MAX_RESPONSE_BYTES", 2*1024*1024))
	trustProxy := env("TRUST_PROXY_HEADERS", "false") == "true"

	target, err := url.Parse(backend)
	if err != nil {
		log.Fatal(err)
	}
	rp := httputil.NewSingleHostReverseProxy(target)
	rp.ErrorHandler = func(w http.ResponseWriter, r *http.Request, err error) {
		writeJSON(w, http.StatusBadGateway, `{"error":"backend_unavailable"}`)
	}

	client := &http.Client{Timeout: 120 * time.Second}
	sem := make(chan struct{}, maxInflight)

	var rateMu sync.Mutex
	rates := map[string]*rateState{}
	var inflightMu sync.Mutex
	inflight := map[string]*inflightCall{}
	cache := newLRU(cacheMaxBytes, cacheMaxEntryBytes, cacheMaxEntries)

	tryAcquire := func() bool {
		select {
		case sem <- struct{}{}:
			return true
		default:
			return false
		}
	}
	release := func() { <-sem }

	allowRate := func(key string) bool {
		if ratePerMin <= 0 {
			return true
		}
		now := time.Now()
		rateMu.Lock()
		defer rateMu.Unlock()
		st, ok := rates[key]
		if !ok {
			if len(rates) >= rateMaxClients {
				// bounded cleanup
				cutoff := now.Add(-10 * time.Minute)
				for k, v := range rates {
					if v.last.Before(cutoff) {
						delete(rates, k)
					}
					if len(rates) < rateMaxClients {
						break
					}
				}
				if len(rates) >= rateMaxClients {
					// drop oldest one
					var oldestK string
					var oldestT time.Time
					for k, v := range rates {
						if oldestK == "" || v.last.Before(oldestT) {
							oldestK, oldestT = k, v.last
						}
					}
					if oldestK != "" {
						delete(rates, oldestK)
					}
				}
			}
			rates[key] = &rateState{tokens: float64(rateBurst - 1), last: now}
			return true
		}
		elapsed := now.Sub(st.last).Minutes()
		st.tokens += elapsed * float64(ratePerMin)
		burst := float64(rateBurst)
		if burst < 1 {
			burst = 1
		}
		if st.tokens > burst {
			st.tokens = burst
		}
		st.last = now
		if st.tokens < 1 {
			return false
		}
		st.tokens -= 1
		return true
	}

	healthHandler := func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			writeJSON(w, http.StatusMethodNotAllowed, `{"error":"method_not_allowed"}`)
			return
		}
		req, _ := http.NewRequestWithContext(r.Context(), http.MethodGet, backend+"/health", nil)
		if apiKey != "" {
			req.Header.Set("Authorization", "Bearer "+apiKey)
		}
		resp, err := client.Do(req)
		if err != nil {
			writeJSON(w, http.StatusServiceUnavailable, `{"status":"error","error":"backend_unreachable"}`)
			return
		}
		defer resp.Body.Close()
		copyHeader(w.Header(), resp.Header)
		w.WriteHeader(resp.StatusCode)
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 64*1024))
		_, _ = w.Write(body)
	}

	chatHandler := func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet && r.Method != http.MethodPost {
			writeJSON(w, http.StatusMethodNotAllowed, `{"error":"method_not_allowed"}`)
			return
		}
		if !authorized(r, apiKey) {
			writeJSON(w, http.StatusUnauthorized, `{"error":"unauthorized"}`)
			return
		}
		ip := trustedClientIP(r, trustProxy)
		if !allowRate(ip) {
			w.Header().Set("Retry-After", "10")
			writeJSON(w, http.StatusTooManyRequests, `{"error":"rate_limited","message":"per-client rate limit exceeded"}`)
			return
		}
		r.Body = http.MaxBytesReader(w, r.Body, maxBodyBytes)
		prompt := ""
		if strings.HasPrefix(r.URL.Path, "/chat=") {
			prompt = strings.TrimPrefix(r.URL.Path, "/chat=")
		} else if strings.HasPrefix(r.URL.Path, "/chat/") {
			prompt = strings.TrimPrefix(r.URL.Path, "/chat/")
		}
		if prompt == "" {
			prompt = r.URL.Query().Get("message")
		}
		if prompt == "" {
			prompt = r.URL.Query().Get("prompt")
		}
		if prompt == "" {
			prompt = r.URL.Query().Get("q")
		}
		if prompt == "" && r.Method == http.MethodPost {
			b, err := io.ReadAll(io.LimitReader(r.Body, maxBodyBytes+1))
			if err != nil {
				writeJSON(w, http.StatusRequestEntityTooLarge, `{"error":"payload_too_large"}`)
				return
			}
			prompt = strings.TrimSpace(string(b))
		}
		prompt = strings.TrimSpace(prompt)
		if prompt == "" {
			http.Error(w, "usage: /chat=<message> or /chat?message=<message>", http.StatusBadRequest)
			return
		}
		if len(prompt) > maxInputChars {
			writeJSON(w, http.StatusRequestEntityTooLarge, `{"error":"input_too_large","message":"input exceeds configured character limit"}`)
			return
		}
		payload := chatReq{Model: model, Messages: []message{{Role: "system", Content: raspieSystem}, {Role: "user", Content: prompt}}, Stream: false, MaxTokens: maxTokensDefault, Temperature: 0.1}
		b, _ := json.Marshal(payload)
		key := cacheKey("/chat", modelRev+"|fmt="+r.Header.Get("Accept"), b)
		if ent, ok := cache.Get(key); ok {
			copyHeader(w.Header(), ent.header)
			w.Header().Set("X-Raspie-Cache", "HIT")
			w.WriteHeader(ent.status)
			_, _ = w.Write(ent.body)
			return
		}
		// Token-budget validation via native llama.cpp /tokenize endpoint (explicit failure).
		tokCtx, tokCancel := context.WithTimeout(r.Context(), 5*time.Second)
		tokCount, tokErr := tokenizeCount(tokCtx, backend, apiKey, raspieSystem+"\n"+prompt)
		tokCancel()
		if tokErr != nil {
			writeJSON(w, http.StatusBadGateway, `{"error":"tokenizer_unavailable","message":"tokenization failed; cannot validate context budget"}`)
			return
		}
		maxIn := maxInputTokens
		if ctxSize-maxTokensDefault < maxIn {
			maxIn = ctxSize - maxTokensDefault
		}
		if maxIn < 0 || tokCount > maxIn || tokCount+maxTokensDefault > ctxSize {
			writeJSON(w, http.StatusBadRequest, `{"error":"context_budget_exceeded","message":"input+generation exceeds configured context window"}`)
			return
		}
		// Inflight dedup without consuming inference slot.
		inflightMu.Lock()
		if call, ok := inflight[key]; ok {
			inflightMu.Unlock()
			select {
			case <-r.Context().Done():
				writeJSON(w, 499, `{"error":"client_cancelled"}`)
				return
			case <-call.done:
			}
			if call.err != nil {
				writeJSON(w, http.StatusBadGateway, `{"error":"backend_unavailable"}`)
				return
			}
			copyHeader(w.Header(), call.header)
			w.Header().Set("X-Raspie-Dedup", "HIT")
			w.WriteHeader(call.status)
			_, _ = w.Write(call.body)
			return
		}
		call := &inflightCall{done: make(chan struct{})}
		inflight[key] = call
		inflightMu.Unlock()
		cleanupCall := func() { inflightMu.Lock(); delete(inflight, key); inflightMu.Unlock(); close(call.done) }

		if !tryAcquire() {
			// No slot available now; don't queue unboundedly.
			call.err = context.Canceled
			cleanupCall()
			w.Header().Set("Retry-After", "5")
			writeJSON(w, http.StatusTooManyRequests, `{"error":"overloaded","message":"too many requests; retry later"}`)
			return
		}
		releaseOnce := sync.Once{}
		releaseSlot := func() { releaseOnce.Do(release) }
		defer releaseSlot()

		req, _ := http.NewRequestWithContext(r.Context(), http.MethodPost, backend+"/v1/chat/completions", bytes.NewReader(b))
		req.Header.Set("Content-Type", "application/json")
		if apiKey != "" {
			req.Header.Set("Authorization", "Bearer "+apiKey)
		}
		resp, err := client.Do(req)
		if err != nil {
			releaseSlot()
			call.err = err
			cleanupCall()
			writeJSON(w, http.StatusBadGateway, `{"error":"backend_unavailable"}`)
			return
		}
		respBody, _ := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes))
		resp.Body.Close()
		releaseSlot()

		status := resp.StatusCode
		hdr := http.Header{}
		if status >= 400 {
			hdr.Set("Content-Type", "application/json")
		} else if strings.Contains(r.Header.Get("Accept"), "application/json") {
			hdr.Set("Content-Type", "application/json")
		} else {
			var parsed map[string]any
			if err := json.Unmarshal(respBody, &parsed); err == nil {
				if choices, ok := parsed["choices"].([]any); ok && len(choices) > 0 {
					if choice, ok := choices[0].(map[string]any); ok {
						if msg, ok := choice["message"].(map[string]any); ok {
							if content, ok := msg["content"].(string); ok {
								hdr.Set("Content-Type", "text/plain; charset=utf-8")
								respBody = []byte(content)
							} else {
								hdr.Set("Content-Type", "application/json")
							}
						} else {
							hdr.Set("Content-Type", "application/json")
						}
					} else {
						hdr.Set("Content-Type", "application/json")
					}
				} else {
					hdr.Set("Content-Type", "application/json")
				}
			} else {
				hdr.Set("Content-Type", "application/json")
			}
		}
		call.body = respBody
		call.status = status
		call.header = hdr.Clone()
		cleanupCall()
		if status >= 200 && status < 300 {
			cache.Set(key, cacheEntry{key: key, body: respBody, status: status, header: hdr.Clone(), expiresAt: time.Now().Add(time.Duration(cacheTTLSeconds) * time.Second), size: len(respBody) + len(key)})
		}
		copyHeader(w.Header(), hdr)
		w.WriteHeader(status)
		_, _ = w.Write(respBody)
	}

	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		p := r.URL.Path
		switch {
		case p == "/":
			if r.Method != http.MethodGet && r.Method != http.MethodHead {
				writeJSON(w, http.StatusMethodNotAllowed, `{"error":"method_not_allowed"}`)
				return
			}
			w.Header().Set("Content-Type", "text/plain; charset=utf-8")
			_, _ = w.Write([]byte("raspie is running"))
		case p == "/health":
			healthHandler(w, r)
		case p == "/chat" || strings.HasPrefix(p, "/chat=") || strings.HasPrefix(p, "/chat/"):
			chatHandler(w, r)
		case p == "/v1/chat/completions" || p == "/v1/completions":
			if r.Method != http.MethodPost {
				writeJSON(w, http.StatusMethodNotAllowed, `{"error":"method_not_allowed"}`)
				return
			}
			if !authorized(r, apiKey) {
				writeJSON(w, http.StatusUnauthorized, `{"error":"unauthorized"}`)
				return
			}
			ip := trustedClientIP(r, trustProxy)
			if !allowRate(ip) {
				w.Header().Set("Retry-After", "10")
				writeJSON(w, http.StatusTooManyRequests, `{"error":"rate_limited","message":"per-client rate limit exceeded"}`)
				return
			}
			r.Body = http.MaxBytesReader(w, r.Body, maxBodyBytes)
			body, err := io.ReadAll(r.Body)
			if err != nil {
				writeJSON(w, http.StatusRequestEntityTooLarge, `{"error":"payload_too_large"}`)
				return
			}
			var newBody []byte
			cacheable := false
			isStream := false
			if p == "/v1/chat/completions" {
				nb, c, nerr := normalizeChatBody(body, maxTokensDefault, maxTokensHard, maxInputChars)
				if nerr != nil {
					if nerr == context.DeadlineExceeded {
						writeJSON(w, http.StatusRequestEntityTooLarge, `{"error":"input_too_large","message":"input exceeds configured character limit"}`)
						return
					}
					writeJSON(w, http.StatusBadRequest, `{"error":"invalid_request","message":"invalid JSON body"}`)
					return
				}
				newBody, cacheable = nb, c
			} else {
				nb, c, nerr := normalizeCompletionBody(body, maxTokensDefault, maxTokensHard, maxInputChars)
				if nerr != nil {
					if nerr == context.DeadlineExceeded {
						writeJSON(w, http.StatusRequestEntityTooLarge, `{"error":"input_too_large","message":"input exceeds configured character limit"}`)
						return
					}
					writeJSON(w, http.StatusBadRequest, `{"error":"invalid_request","message":"invalid JSON body"}`)
					return
				}
				newBody, cacheable = nb, c
			}
			var m map[string]any
			if json.Unmarshal(newBody, &m) == nil {
				if s, ok := m["stream"].(bool); ok && s {
					isStream = true
					cacheable = false
				}
			}
			key := cacheKey(p, modelRev+"|fmt="+r.Header.Get("Accept"), newBody)
			if cacheable {
				if ent, ok := cache.Get(key); ok {
					copyHeader(w.Header(), ent.header)
					w.Header().Set("X-Raspie-Cache", "HIT")
					w.WriteHeader(ent.status)
					_, _ = w.Write(ent.body)
					return
				}
			}
			// Token budget validation (explicit failure). Runs after cache lookup for cacheable hits.
			if p == "/v1/chat/completions" {
				msgs, _ := m["messages"].([]any)
				textParts := []string{}
				for _, x := range msgs {
					if mm, ok := x.(map[string]any); ok {
						if s, ok := mm["content"].(string); ok {
							textParts = append(textParts, s)
						}
					}
				}
				mt := maxTokensDefault
				if v, ok := m["max_tokens"].(float64); ok { mt = int(v) }
				tokCtx, tokCancel := context.WithTimeout(r.Context(), 5*time.Second)
				tokCount, tokErr := tokenizeCount(tokCtx, backend, apiKey, strings.Join(textParts, "\n"))
				tokCancel()
				if tokErr != nil {
					writeJSON(w, http.StatusBadGateway, `{"error":"tokenizer_unavailable","message":"tokenization failed; cannot validate context budget"}`)
					return
				}
				maxIn := maxInputTokens
				if ctxSize-mt < maxIn { maxIn = ctxSize - mt }
				if maxIn < 0 || tokCount > maxIn || tokCount+mt > ctxSize {
					writeJSON(w, http.StatusBadRequest, `{"error":"context_budget_exceeded","message":"input+generation exceeds configured context window"}`)
					return
				}
			} else {
				// /v1/completions
				promptText := ""
				if s, ok := m["prompt"].(string); ok { promptText = s }
				mt := maxTokensDefault
				if v, ok := m["max_tokens"].(float64); ok { mt = int(v) }
				tokCtx, tokCancel := context.WithTimeout(r.Context(), 5*time.Second)
				tokCount, tokErr := tokenizeCount(tokCtx, backend, apiKey, promptText)
				tokCancel()
				if tokErr != nil {
					writeJSON(w, http.StatusBadGateway, `{"error":"tokenizer_unavailable","message":"tokenization failed; cannot validate context budget"}`)
					return
				}
				maxIn := maxInputTokens
				if ctxSize-mt < maxIn { maxIn = ctxSize - mt }
				if maxIn < 0 || tokCount > maxIn || tokCount+mt > ctxSize {
					writeJSON(w, http.StatusBadRequest, `{"error":"context_budget_exceeded","message":"input+generation exceeds configured context window"}`)
					return
				}
			}
			if cacheable {
				inflightMu.Lock()
				if call, ok := inflight[key]; ok {
					inflightMu.Unlock()
					select {
					case <-r.Context().Done():
						writeJSON(w, 499, `{"error":"client_cancelled"}`)
						return
					case <-call.done:
					}
					if call.err != nil {
						writeJSON(w, http.StatusBadGateway, `{"error":"backend_unavailable"}`)
						return
					}
					copyHeader(w.Header(), call.header)
					w.Header().Set("X-Raspie-Dedup", "HIT")
					w.WriteHeader(call.status)
					_, _ = w.Write(call.body)
					return
				}
				call := &inflightCall{done: make(chan struct{})}
				inflight[key] = call
				inflightMu.Unlock()
				// Acquire slot only when we actually need inference.
				if !tryAcquire() {
					inflightMu.Lock()
					delete(inflight, key)
					inflightMu.Unlock()
					call.err = context.Canceled
					close(call.done)
					w.Header().Set("Retry-After", "5")
					writeJSON(w, http.StatusTooManyRequests, `{"error":"overloaded","message":"too many requests; retry later"}`)
					return
				}
				releaseOnce := sync.Once{}
				releaseSlot := func() { releaseOnce.Do(release) }
				timeout := 120 * time.Second
				ctx, cancel := context.WithTimeout(r.Context(), timeout)
				defer cancel()
				req := r.Clone(ctx)
				req.Body = io.NopCloser(bytes.NewReader(newBody))
				req.ContentLength = int64(len(newBody))
				req.Header = r.Header.Clone()
				req.Header.Set("Content-Length", strconv.Itoa(len(newBody)))
				rec := &respRecorder{header: make(http.Header), status: 200, maxSize: int(maxResponseBytes)}
				rp.ServeHTTP(rec, req)
				releaseSlot()
				respBody := rec.buf.Bytes()
				if int64(len(respBody)) > maxResponseBytes {
					respBody = respBody[:maxResponseBytes]
				}
				call.body = respBody
				call.status = rec.status
				call.header = rec.header.Clone()
				inflightMu.Lock()
				delete(inflight, key)
				inflightMu.Unlock()
				close(call.done)
				if rec.status >= 200 && rec.status < 300 {
					cache.Set(key, cacheEntry{key: key, body: respBody, status: rec.status, header: rec.header.Clone(), expiresAt: time.Now().Add(time.Duration(cacheTTLSeconds) * time.Second), size: len(respBody) + len(key)})
				}
				copyHeader(w.Header(), rec.header)
				w.WriteHeader(rec.status)
				_, _ = w.Write(respBody)
				return
			}
			// Streaming or non-cacheable: acquire slot and proxy directly.
			if !tryAcquire() {
				w.Header().Set("Retry-After", "5")
				writeJSON(w, http.StatusTooManyRequests, `{"error":"overloaded","message":"too many requests; retry later"}`)
				return
			}
			releaseOnce := sync.Once{}
			releaseSlot := func() { releaseOnce.Do(release) }
			defer releaseSlot()
			timeout := 120 * time.Second
			if isStream {
				timeout = 300 * time.Second
			}
			ctx, cancel := context.WithTimeout(r.Context(), timeout)
			defer cancel()
			req := r.Clone(ctx)
			req.Body = io.NopCloser(bytes.NewReader(newBody))
			req.ContentLength = int64(len(newBody))
			req.Header = r.Header.Clone()
			req.Header.Set("Content-Length", strconv.Itoa(len(newBody)))
			rp.ServeHTTP(w, req)
		case p == "/v1/models":
			if r.Method != http.MethodGet {
				writeJSON(w, http.StatusMethodNotAllowed, `{"error":"method_not_allowed"}`)
				return
			}
			if !authorized(r, apiKey) {
				writeJSON(w, http.StatusUnauthorized, `{"error":"unauthorized"}`)
				return
			}
			rp.ServeHTTP(w, r)
		default:
			writeJSON(w, http.StatusNotFound, `{"error":"not_found"}`)
		}
	})

	srv := &http.Server{Addr: ":" + port, Handler: handler, ReadHeaderTimeout: 10 * time.Second, ReadTimeout: 30 * time.Second, WriteTimeout: 0, IdleTimeout: 60 * time.Second, MaxHeaderBytes: 64 * 1024}
	log.Printf("raspie proxy listening on :%s -> %s (max_inflight=%d max_body_bytes=%d max_tokens_default=%d max_tokens_hard=%d rate_per_min=%d cache_max_bytes=%d)", port, backend, maxInflight, maxBodyBytes, maxTokensDefault, maxTokensHard, ratePerMin, cacheMaxBytes)
	log.Fatal(srv.ListenAndServe())
}

type respRecorder struct {
	header  http.Header
	buf     bytes.Buffer
	status  int
	maxSize int
}

func (r *respRecorder) Header() http.Header    { return r.header }
func (r *respRecorder) WriteHeader(status int) { r.status = status }
func (r *respRecorder) Write(b []byte) (int, error) {
	if r.maxSize > 0 && r.buf.Len()+len(b) > r.maxSize {
		remain := r.maxSize - r.buf.Len()
		if remain > 0 {
			_, _ = r.buf.Write(b[:remain])
		}
		return len(b), nil
	}
	return r.buf.Write(b)
}
