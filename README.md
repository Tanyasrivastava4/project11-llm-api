# Project 11: Production-Ready LLM API

This project deploys a **low-latency Large Language Model (LLM) API** using **Mistral-7B** with **vLLM**, **FastAPI**, and GPU acceleration.  
It includes **monitoring** with Prometheus and dashboards with Grafana.

---

## Features

- `/generate` endpoint: Generates text given a prompt (POST request)
- `/health` endpoint: Checks API status
- `/metrics` endpoint: Exposes Prometheus metrics
- Real-time monitoring of:
  - Tokens/sec
  - Latency (ms)
  - GPU VRAM usage
  - Error rate
- GPU-accelerated LLM inference (<500ms latency for small prompts)

---

## Tech Stack

- Python 3.10
- FastAPI
- vLLM (Mistral-7B Instruct)
- Docker & Docker Compose
- Prometheus
- Grafana
- Salad.com (for GPU deployment)

---

## Project Structure

Project11/
├─ api/
│ ├─ main.py # FastAPI endpoints & LLM integration
│ ├─ Dockerfile # Dockerfile for API container
│ ├─ requirements.txt
├─ vllm/
│ └─ Dockerfile # Optional: vLLM container
├─ prometheus.yml # Prometheus configuration
├─ docker-compose.yml # Docker Compose orchestration
├─ grafana/ # Optional Grafana dashboards
├─ .env # Optional environment variables
└─ README.md