# syntax=docker/dockerfile:1
# Phase 5 scorer. Build context is .build/lambda (assembled by scripts/lambda_build.sh), so only
# the vendored modules go in: lambda/handler.py, stream/edgar_feed.py, ml/scoring.py + masking.py,
# and the Phase 2 models manifest that ml/scoring.py checks every model file against.
ARG BASE=public.ecr.aws/lambda/python:3.12.2026.12.07.21-x86_64

# Stage 1: fetch models. huggingface-hub and the token stay in this stage; it is never pushed.
FROM ${BASE} AS models
RUN pip install --no-cache-dir huggingface-hub==0.36.0
COPY fetch_models.py results/phase2/models_manifest.json /tmp/
RUN --mount=type=secret,id=hf_token,required=true \
    HF_TOKEN="$(cat /run/secrets/hf_token)" python /tmp/fetch_models.py /tmp/models_manifest.json /models \
    && rm -rf /models/.cache

# Stage 2: the runtime image.
FROM ${BASE}
COPY requirements.txt /tmp/requirements.txt
# Drop test suites, bytecode caches and onnxruntime's offline tooling (quantization/transformers
# helpers, never imported at inference) to keep the image small. The base image has no `find`.
RUN pip install --no-cache-dir --no-deps -r /tmp/requirements.txt && rm /tmp/requirements.txt \
    && python -c "import pathlib, shutil; sp = pathlib.Path('/var/lang/lib/python3.12/site-packages'); \
[shutil.rmtree(d, ignore_errors=True) for d in list(sp.rglob('__pycache__')) + list(sp.rglob('tests')) \
 + [sp / 'onnxruntime' / x for x in ('transformers', 'quantization', 'tools')]]"
COPY --from=models /models /opt/models
COPY results/phase2/models_manifest.json ${LAMBDA_TASK_ROOT}/results/phase2/
COPY ml/ ${LAMBDA_TASK_ROOT}/ml/
COPY stream/ ${LAMBDA_TASK_ROOT}/stream/
COPY handler.py ${LAMBDA_TASK_ROOT}/
ENV FI_MODEL_DIR=/opt/models
CMD ["handler.handler"]
