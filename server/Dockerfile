FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Копируем локальные файлы и зависимости
COPY wheels /app/wheels
COPY requirements.txt .

# Ставим PyTorch и библиотеки NVIDIA из локальной папки (без интернета)
RUN pip3 install /app/wheels/*.whl

# Ставим остальные библиотеки (faster-whisper, NeMo и т.д.)
RUN pip3 install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python3", "main.py"]
