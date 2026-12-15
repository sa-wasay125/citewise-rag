# Citewise: API (FastAPI) + UI (Streamlit) in one container.
# Runs anywhere Docker does (Render, Railway, Fly.io, a VM, Hugging Face paid Docker Spaces):
#   docker build -t citewise .
#   docker run -p 7860:7860 -e GROQ_API_KEY=... citewise
FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/user/.cache/huggingface \
    CITEWISE_API_URL=http://127.0.0.1:8000

# Run as an unprivileged user (uid 1000, as most container hosts expect)
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

# CPU-only PyTorch keeps the image ~2 GB smaller than the default CUDA build
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 \
 && pip install -r requirements.txt

COPY --chown=user . .
USER user

# Bake the embedding model into the image so cold starts don't download it
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-base-en-v1.5')"

EXPOSE 7860
CMD ["bash", "deploy/start.sh"]
