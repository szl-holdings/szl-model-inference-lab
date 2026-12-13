FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/data/.cache/huggingface DINO_DEVICE=auto
WORKDIR /app
COPY microscopy/requirements.txt /app/microscopy/requirements.txt
RUN pip install --no-cache-dir -r /app/microscopy/requirements.txt fastapi uvicorn
COPY microscopy /app/microscopy
EXPOSE 7860
CMD ["uvicorn", "microscopy.service:app", "--host", "0.0.0.0", "--port", "7860"]
