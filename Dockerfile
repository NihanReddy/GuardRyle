FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GUARDRYLE_EMBEDDING_BACKEND=onnx \
    GUARDRYLE_EMBEDDING_MODEL_PATH=/opt/guardryle/models/all-MiniLM-L6-v2 \
    PORT=8000

WORKDIR /app

COPY pyproject.toml README.md ./
COPY guardrail_middleware ./guardrail_middleware
COPY policy.json guardrail_config.json ./
COPY data/representative_dataset.json ./data/representative_dataset.json
COPY eval_dataset_300.json ./eval_dataset_300.json
COPY reports/rules_vs_semantic_comparison.json ./reports/rules_vs_semantic_comparison.json
COPY scripts ./scripts

RUN python -m pip install --no-cache-dir ".[local-onnx]"
RUN python -c "from sentence_transformers import SentenceTransformer; model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', backend='onnx'); model.save_pretrained('/opt/guardryle/models/all-MiniLM-L6-v2')"
RUN python -c "from sentence_transformers import CrossEncoder; model = CrossEncoder('cross-encoder/nli-deberta-v3-small', backend='onnx'); model.predict([('The request asks for harmful help.', 'The request seeks help committing fraud.')], show_progress_bar=False, apply_softmax=False)"

EXPOSE 8000

CMD ["sh", "-c", "exec uvicorn guardrail_middleware.api:app --host 0.0.0.0 --port ${PORT} --no-access-log"]
