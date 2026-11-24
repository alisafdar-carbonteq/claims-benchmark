FROM vllm/vllm-openai:cu129-nightly

ENTRYPOINT []

WORKDIR /app

RUN python3 -m pip install --no-cache-dir \
    "runpod>=1.7.9" \
    "httpx>=0.27"

COPY handler.py /app/handler.py

ENV HF_HOME=/workspace/.cache/huggingface \
    TORCHINDUCTOR_CACHE_DIR=/workspace/.cache/torchinductor \
    TOKENIZERS_PARALLELISM=false \
    VLLM_INTERNAL_PORT=9080 \
    VLLM_API_KEY=EMPTY \
    RUNPOD_HANDLER_CONCURRENCY=3 \
    MAX_MODEL_LEN=8192 \
    MAX_NUM_SEQS=3 \
    MAX_NUM_BATCHED_TOKENS=8192

CMD ["python3", "-u", "/app/handler.py"]
