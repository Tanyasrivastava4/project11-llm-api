# vllm/Dockerfile
#FROM python:3.10-slim

# Install system deps for vLLM (may need build tools and NVIDIA libs in runtime environment)
#RUN apt-get update && apt-get install -y --no-install-recommends \
 #   build-essential git curl ca-certificates libsndfile1 ffmpeg \
  #  && rm -rf /var/lib/apt/lists/*

# Install a pinned vllm version
#RUN pip install --no-cache-dir "vllm==0.3.2" "transformers>=4.34.0"

# Expose port used by vLLM OpenAI API server
#EXPOSE 8000

# The entrypoint runs the OpenAI-compatible API server
#CMD ["python", "-m", "vllm.entrypoints.openai.api_server", \
 #    "--model", "mistralai/Mistral-7B-Instruct-v0.2", \
  #   "--tensor-parallel-size", "1", \
   #  "--port", "8000", \
    # "--host", "0.0.0.0"]


FROM python:3.10-slim

WORKDIR /app

# Install dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install vLLM
RUN pip install --no-cache-dir vllm==0.3.2 transformers accelerate

# Expose port
EXPOSE 8000

# Run vLLM server
CMD ["python", "-m", "vllm.entrypoints.api_server", \
     "--model", "mistralai/Mistral-7B-Instruct-v0.2", \
     "--tensor-parallel-size", "1", \
     "--port", "8000"]
