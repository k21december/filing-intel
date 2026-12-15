# Stand-in image so the Lambda can exist before Phase 5 ships the real scorer.
FROM public.ecr.aws/lambda/python:3.12.2026.12.07.21-x86_64
COPY app.py ${LAMBDA_TASK_ROOT}/
CMD ["app.handler"]
