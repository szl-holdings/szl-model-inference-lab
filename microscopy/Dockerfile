FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/data/.cache/huggingface
WORKDIR /app
COPY microscopy/requirements.txt /app/microscopy/requirements.txt
RUN pip install --no-cache-dir -r /app/microscopy/requirements.txt uvicorn fastapi
COPY microscopy /app/microscopy
EXPOSE 7860
CMD ["uvicorn", "microscopy.service:app", "--host", "0.0.0.0", "--port", "7860"]
