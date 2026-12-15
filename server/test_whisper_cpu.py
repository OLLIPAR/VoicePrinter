from faster_whisper import WhisperModel
import soundfile as sf
import numpy as np
import time
import os

# Путь к модели в Linux
model_path = os.path.expanduser("~/whisper_base")
print("Загрузка модели на CPU...")

model = WhisperModel(model_path, device="cpu", compute_type="int8")

print("Чтение аудио...")
audio, sr = sf.read("data/test_4ch.wav", dtype="float32")
if len(audio.shape) > 1:
    audio = np.mean(audio, axis=1)

print("Транскрипция...")
start_time = time.time()
segments, info = model.transcribe(audio, beam_size=5, language="ru")

print(f"Язык: {info.language}")
print("--- РЕЗУЛЬТАТ ---")

for segment in segments:
    print(f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text}")

print(f"--- ГОТОВО ЗА {time.time() - start_time:.2f} СЕК ---")
