import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from faster_whisper import WhisperModel
from pyannote.audio import Pipeline
import soundfile as sf
import numpy as np
import os
import torch

app = FastAPI()

print("Загрузка Whisper (CPU)...")
model_path = os.path.expanduser("~/whisper_base")
whisper_model = WhisperModel(model_path, device="cpu", compute_type="int8")

print("Загрузка Pyannote (CPU)...")
pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-3.1", 
    token=os.environ.get("HF_TOKEN")
)
pipeline.to(torch.device("cpu"))

@app.get("/")
async def get():
    with open("index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()

    # Читаем файл и берем 1-й канал
    audio, sr = sf.read("data/test_4ch.wav", dtype="float32")
    if len(audio.shape) > 1:
        audio = audio[:, 0]

    audio_tensor = torch.from_numpy(audio).unsqueeze(0)

    print("Запуск диаризации (Pyannote)...")
    diarize_output = pipeline({"waveform": audio_tensor, "sample_rate": sr})

    print("Запуск транскрипции (Whisper)...")
    # Отключаем VAD, чтобы он не склеивал всё в один кусок без пауз
    segments, _ = whisper_model.transcribe(audio, beam_size=5, language="ru", vad_filter=False)

    try:
        for segment in segments:
            text = segment.text.strip()
            if not text:
                continue

            # Умный поиск спикера по максимальному пересечению времени
            best_speaker = "Спикер 1"
            max_overlap = 0
            
            for turn, _, speaker_label in diarize_output.speaker_diarization.itertracks(yield_label=True):
                overlap = max(0, min(segment.end, turn.end) - max(segment.start, turn.start))
                if overlap > max_overlap:
                    max_overlap = overlap
                    best_speaker = speaker_label

            time_str = f"[{segment.start:.1f}s - {segment.end:.1f}s]"
            await websocket.send_json({"text": text, "speaker": best_speaker, "time": time_str})
            await asyncio.sleep(1.5)

        # Отправляем сигнал о завершении
        await websocket.send_json({"text": "=== ТРАНСКРИПЦИЯ ЗАВЕРШЕНА ===", "speaker": "System", "time": ""})
        
    except WebSocketDisconnect:
        print("Клиент отключился (браузер закрыт).")
    except Exception as e:
        print(f"Ошибка: {e}")
