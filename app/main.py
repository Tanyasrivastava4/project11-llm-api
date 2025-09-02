# app/main.py
import os
import time
import threading
from typing import Optional

import httpx
from fastapi import FastAPI, Request, Form, HTTPException
from fastapi.responses import PlainTextResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from prometheus_client import Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST

# ---- Require env vars ----
VLLM_URL = os.environ.get("VLLM_COMPLETIONS_URL")
VLLM_API_KEY = os.environ.get("VLLM_API_KEY")  # Salad API key if needed

if not VLLM_URL:
    raise RuntimeError("VLLM_COMPLETIONS_URL environment variable must be set (no dummy fallback).")

# ---- App & templates ----
app = FastAPI(title="Mistral-7B Proxy + Metrics")
templates = Jinja2Templates(directory="templates")

# ---- Prometheus metrics ----
REQ_COUNTER = Counter("api_requests_total", "Total API requests", ["endpoint"])
ERROR_COUNTER = Counter("api_errors_total", "Total API errors", ["endpoint"])
LATENCY = Histogram("api_latency_seconds", "API latency in seconds", ["endpoint"])
TOKENS_GEN = Counter("tokens_generated_total", "Total generated tokens")
TOKENS_PER_SEC = Gauge("tokens_per_second", "Tokens per second during generation")
VRAM_USED = Gauge("gpu_vram_used_bytes", "GPU VRAM currently used (bytes)")
VRAM_TOTAL = Gauge("gpu_vram_total_bytes", "GPU VRAM total (bytes)")

# ---- VRAM sampling background thread (optional, requires pynvml on GPU host) ----
def sample_vram_loop():
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        while True:
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            VRAM_USED.set(mem.used)
            VRAM_TOTAL.set(mem.total)
            time.sleep(5)
    except Exception:
        # if no NVML / no GPU, set zeros
        VRAM_USED.set(0)
        VRAM_TOTAL.set(0)

threading.Thread(target=sample_vram_loop, daemon=True).start()

# ---- Request/response models ----
class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 100
    temperature: Optional[float] = 0.7

class GenerateResponse(BaseModel):
    text: str
    latency_ms: float

# ---- Helper calling vLLM ----
async def call_vllm(body: dict, timeout: int = 30) -> dict:
    headers = {"Content-Type": "application/json"}
    if VLLM_API_KEY:
        headers["Authorization"] = f"Bearer {VLLM_API_KEY}"
    async with httpx.AsyncClient(timeout=timeout) as client:
        r = await client.post(VLLM_URL, json=body, headers=headers)
        r.raise_for_status()
        return r.json()

# ---- Endpoints ----
@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest):
    endpoint = "/generate"
    REQ_COUNTER.labels(endpoint=endpoint).inc()
    start = time.time()

    body = {
        "model": "mistralai/Mistral-7B-Instruct-v0.2",
        "prompt": req.prompt,
        "max_tokens": req.max_tokens,
        "temperature": req.temperature
    }

    try:
        v = await call_vllm(body)
        # vLLM OpenAI-compatible often returns {"choices": [{"text":"..."}]}
        text = ""
        if isinstance(v, dict):
            if "choices" in v and len(v["choices"]) > 0:
                choice = v["choices"][0]
                # support both simple and chat-like responses
                if isinstance(choice, dict) and "text" in choice:
                    text = choice.get("text", "")
                elif isinstance(choice, dict) and "message" in choice and "content" in choice["message"]:
                    text = choice["message"]["content"]
            elif "completions" in v and len(v["completions"]) > 0:
                text = v["completions"][0].get("text", "")
            else:
                text = str(v)
        else:
            text = str(v)
    except Exception as e:
        ERROR_COUNTER.labels(endpoint=endpoint).inc()
        raise HTTPException(status_code=502, detail=f"Model server error: {e}")

    latency_s = time.time() - start
    latency_ms = latency_s * 1000.0

    prompt_tokens = len(req.prompt.split())
    completion_tokens = len(text.split())

    TOKENS_GEN.inc(completion_tokens)
    tps = completion_tokens / latency_s if latency_s > 0 else float(completion_tokens)
    TOKENS_PER_SEC.set(tps)
    LATENCY.labels(endpoint=endpoint).observe(latency_s)

    return {"text": text, "latency_ms": round(latency_ms, 2)}

@app.get("/health")
async def health():
    # Check reachability of vLLM
    try:
        headers = {}
        if VLLM_API_KEY:
            headers["Authorization"] = f"Bearer {VLLM_API_KEY}"
        r = httpx.get(VLLM_URL.replace("/v1/completions", "/health"), headers=headers, timeout=2.0)
        vllm_ok = r.status_code == 200
    except Exception:
        vllm_ok = False
    return {"service": "ok", "vllm_reachable": vllm_ok}

@app.get("/metrics")
async def metrics():
    return PlainTextResponse(generate_latest().decode("utf-8"), media_type=CONTENT_TYPE_LATEST)

# ---- Simple HTML test form (Swagger available at /docs) ----
@app.get("/", include_in_schema=False, response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})
