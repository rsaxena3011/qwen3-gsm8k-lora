# CUDA base image so GPU eval works with --gpus all. The
# python:3.11-slim base has no CUDA runtime, so GPU eval
# through it is unproven.
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
# python3.11-venv is what provides `python3.11 -m pip`.
# python3-pip alone targets the system Python 3.10.
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-venv python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN python3.11 -m pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY configs/ configs/
COPY data/split_manifest.json data/
COPY data/test.jsonl data/
COPY data/tune.jsonl data/
COPY data/eval_sample_32.jsonl data/

# Eval only. Full training needs a GPU session and does not
# belong in this image. Default command is the 32-example
# quick check on the picked adapter (under 30 minutes).
# It needs runs/picked_adapter mounted; without it, it fails
# with a clear "adapter not found" error from evaluate.py.
ENTRYPOINT ["python3.11", "src/evaluate.py"]
CMD ["--mode", "adapter", "--adapter", "runs/picked_adapter", \
     "--eval-file", "data/eval_sample_32.jsonl", \
     "--output-dir", "outputs/eval_sample_32"]
