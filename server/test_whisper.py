from faster_whisper import WhisperModel
import soundfile as sf
import numpy as np
import time

model_path = "/mnt/c/Users/dmvch/Downloads/whisper_base"

with open("result.txt", "w", encoding="utf-8") as f:
    f.write("Начинаем...\n")
    f.flush()

    print(f"Загрузка модели на GPU...")
    start_time = time.time()
    
    # ИСПОЛЬЗУЕМ float16 ВМЕСТО int8 (критически важно для GPU)
    model = WhisperModel(model_path, device="cuda", compute_type="float16")
    
    print(f"Модель загружена за {time.time() - start_time:.2f} сек.")
    f.write(f"Модель загружена.\n")
    f.flush()

    print("Чтение аудиофайла...")
    audio, sr = sf.read("data/test_4ch.wav", dtype="float32")
    if len(audio.shape) > 1:
        audio = np.mean(audio, axis=1)

    print("Транскрипция...")
    segments, info = model.transcribe(audio, beam_size=5, language="ru")

    print(f"Язык: {info.language}")
    f.write(f"Язык: {info.language}\n--- РЕЗУЛЬТАТ ---\n")
    f.flush()

    for segment in segments:
        text_line = f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text}\n"
        print(text_line, end="")
        f.write(text_line)
        f.flush()

    print("--- КОНЕЦ ---")
    f.write("--- КОНЕЦ ---\n")
