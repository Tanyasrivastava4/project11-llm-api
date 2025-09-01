# api/Dockerfile
#FROM python:3.10-slim

#WORKDIR /app

# System deps (nvidia tools not strictly required inside container but helpful)
#RUN apt-get update && apt-get install -y --no-install-recommends \
 #   build-essential git curl ca-certificates ffmpeg libsndfile1 \
  #  && rm -rf /var/lib/apt/lists/*

#COPY requirements.txt /app/requirements.txt
#RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy app
#COPY . /app

#EXPOSE 8001

# Run uvicorn
#CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]


FROM python:3.10-slim

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git curl ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY . /app

EXPOSE 8001

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]
