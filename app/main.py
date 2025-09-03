# app/main.py
import time
from typing import Optional
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from prometheus_client import Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST

# ---- Local vLLM endpoint ----
VLLM_URL = "http://localhost:8000/v1/completions"  # Local vLLM API

# ---- App & templates ----
app = FastAPI(title="Local vLLM Proxy + Metrics")
templates = Jinja2Templates(directory="templates")

# ---- Prometheus metrics ----
REQ_COUNTER = Counter("api_requests_total", "Total API requests", ["endpoint"])
ERROR_COUNTER = Counter("api_errors_total", "Total API errors", ["endpoint"])
LATENCY = Histogram("api_latency_seconds", "API latency in seconds", ["endpoint"])
TOKENS_GEN = Counter("tokens_generated_total", "Total generated tokens")
TOKENS_PER_SEC = Gauge("tokens_per_second", "Tokens per second during generation")

# ---- Request/response models ----
class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 100
    temperature: Optional[float] = 0.7

class GenerateResponse(BaseModel):
    text: str
    latency_ms: float

# ---- Helper calling local vLLM ----
async def call_vllm(prompt: str, max_tokens: int, temperature: float, timeout: int = 60) -> str:
    body = {
        "model": "mistralai/Mistral-7B-Instruct-v0.2",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature
    }
    async with httpx.AsyncClient(timeout=timeout) as client:
        r = await client.post(VLLM_URL, json=body)
        if r.status_code != 200:
            raise HTTPException(status_code=502, detail=f"vLLM error: {r.text}")
        resp_json = r.json()
        return resp_json.get("completion", "")

# ---- Endpoints ----
@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest):
    endpoint = "/generate"
    REQ_COUNTER.labels(endpoint=endpoint).inc()
    start = time.time()

    try:
        text = await call_vllm(req.prompt, req.max_tokens, req.temperature)
    except Exception as e:
        ERROR_COUNTER.labels(endpoint=endpoint).inc()
        raise HTTPException(status_code=502, detail=str(e))

    latency_s = time.time() - start
    latency_ms = latency_s * 1000.0
    completion_tokens = len(text.split())

    TOKENS_GEN.inc(completion_tokens)
    TOKENS_PER_SEC.set(completion_tokens / latency_s if latency_s > 0 else float(completion_tokens))
    LATENCY.labels(endpoint=endpoint).observe(latency_s)

    return {"text": text, "latency_ms": round(latency_ms, 2)}

@app.get("/health")
async def health():
    # Check if local vLLM API is reachable
    try:
        r = httpx.get(VLLM_URL, timeout=2.0)
        ok = r.status_code == 200
    except Exception:
        ok = False
    return {"service": "ok", "vllm_reachable": ok}

@app.get("/metrics")
async def metrics():
    return PlainTextResponse(generate_latest().decode("utf-8"), media_type=CONTENT_TYPE_LATEST)

@app.get("/", include_in_schema=False, response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})
