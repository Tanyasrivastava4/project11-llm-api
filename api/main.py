# app/main.py
#from fastapi import FastAPI
#from pydantic import BaseModel
#import requests
#import time
#import os

# FastAPI app
#app = FastAPI(title="Mistral-7B LLM API")

# Pydantic model for request
#class GenerateRequest(BaseModel):
 #   prompt: str
  #  max_tokens: int

# Environment variable for vLLM API
#VLLM_API_URL = os.environ.get("VLLM_API_URL", "http://localhost:8000/v1/completions")

# POST endpoint to generate text
#@app.post("/generate")
#def generate_text(request: GenerateRequest):
 #   start_time = time.time()
    
    # Send request to vLLM API
  #  response = requests.post(
   #     VLLM_API_URL,
    #    json={
     #       "model": "mistralai/Mistral-7B-Instruct-v0.2",
      #      "prompt": request.prompt,
       #     "max_tokens": request.max_tokens
        #}
    #).json()

    #latency_ms = (time.time() - start_time) * 1000

    #return {
     #   "text": response.get("completions", [{}])[0].get("text", ""),
      #  "latency_ms": latency_ms
    #}

# GET endpoint for health check
#@app.get("/health")
#def health_check():
 #   return {"status": "healthy"}






# api/main.py
import os
import time
import math
import subprocess
import threading
from typing import Optional, List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prometheus_client import Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST
from vllm import LLM, SamplingParams

# Config
MODEL_NAME = os.environ.get("MODEL_NAME", "mistralai/Mistral-7B-Instruct-v0.2")
TENSOR_PARALLEL_SIZE = int(os.environ.get("TENSOR_PARALLEL_SIZE", "1"))
PORT = int(os.environ.get("PORT", "8001"))

app = FastAPI(title="Project11 - in-process vLLM API")

# Prometheus metrics
REQUEST_COUNTER = Counter("llm_requests_total", "Total number of /generate requests")
ERROR_COUNTER = Counter("llm_errors_total", "Total number of errors")
TOKENS_PROCESSED = Counter("llm_tokens_total", "Total tokens generated (approx)")
TOKENS_PER_SEC = Gauge("llm_tokens_per_second", "Recent tokens/sec (approx)")
VRAM_USAGE_BYTES = Gauge("llm_vram_usage_bytes", "GPU VRAM usage in bytes (heuristic from nvidia-smi)")
LATENCY_MS = Histogram("llm_latency_ms", "Request latency in ms")

# For simple tokens-per-second windowing
_last_tokens_time = time.time()

# Pydantic schemas
class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: Optional[int] = 128
    temperature: Optional[float] = 0.2

class GenerateResponse(BaseModel):
    text: str
    latency_ms: float

# Global LLM handle (initialized on startup)
llm: Optional[LLM] = None

def update_vram_metric():
    """
    Try to read VRAM usage via nvidia-smi. Returns bytes or NaN.
    Called periodically in background thread.
    """
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=3.0,
        )
        lines = proc.stdout.strip().splitlines()
        total_mb = 0.0
        for ln in lines:
            try:
                total_mb += float(ln.strip())
            except:
                continue
        VRAM_USAGE_BYTES.set(total_mb * 1024 * 1024)
    except Exception:
        VRAM_USAGE_BYTES.set(float("nan"))

@app.on_event("startup")
def startup_event():
    global llm
    # Initialize vLLM LLM instance; model weights will be loaded into GPU memory.
    # This may take some time on first load.
    llm = LLM(model=MODEL_NAME, tensor_parallel_size=TENSOR_PARALLEL_SIZE)

    # Start VRAM updater background thread
    def vram_loop():
        while True:
            update_vram_metric()
            time.sleep(5)
    t = threading.Thread(target=vram_loop, daemon=True)
    t.start()

@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    """
    Generate text using vLLM in-process (no OpenAI API).
    """
    REQUEST_COUNTER.inc()
    start_time = time.time()
    try:
        global llm
        if llm is None:
            raise RuntimeError("LLM not initialized")

        # Build sampling parameters
        sampling_params = SamplingParams(
            temperature=req.temperature,
            max_tokens=req.max_tokens,
        )

        # vLLM .generate expects a list of prompts (batched). We'll pass a single-item list.
        # The outputs iterator yields 'output' objects with .outputs attribute where .text is available.
        outputs = llm.generate([req.prompt], sampling_params=sampling_params)

        # Collect generated text(s)
        generated_text = ""
        for out in outputs:
            # out.outputs is a list of generation results (n outputs). We pick first.
            if not out.outputs:
                continue
            # out.outputs[0].text contains the generated text for this prompt.
            generated_text += out.outputs[0].text

        latency = (time.time() - start_time) * 1000.0
        LATENCY_MS.observe(latency)

        # simple token heuristic
        tokens = len(generated_text.split())
        TOKENS_PROCESSED.inc(tokens)

        # update simple tokens/sec gauge
        global _last_tokens_time
        now = time.time()
        dt = now - _last_tokens_time if now > _last_tokens_time else 1.0
        TOKENS_PER_SEC.set(tokens / dt)
        _last_tokens_time = now

        return GenerateResponse(text=generated_text, latency_ms=latency)
    except Exception as e:
        ERROR_COUNTER.inc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME}

@app.get("/metrics")
def metrics():
    data = generate_latest()
    return generate_latest()
