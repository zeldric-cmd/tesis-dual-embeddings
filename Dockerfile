# ============================================================
# Dockerfile para reproducibilidad del entorno
# Sistema de Recomendacion Dual (BPE + FastText + CNN-1D)
#
# NOTA: Esta imagen documenta el entorno de dependencias.
# NO incluye soporte GPU. El entrenamiento con GPU se realiza
# fuera del contenedor sobre la GPU RTX 5070 Ti (Blackwell).
# ============================================================

FROM python:3.11-slim

LABEL description="Entorno de reproducibilidad - Tesis sistema de recomendacion dual"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

RUN pip install --upgrade pip && \
    pip install torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install -r requirements.txt

COPY src/ ./src/
COPY notebooks/ ./notebooks/
COPY README.md .

CMD ["python", "src/verificar_entorno.py"]
