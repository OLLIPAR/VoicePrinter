import os
import time
import numpy as np
import soundfile as sf
import pyttsx3

def generate_speech(text, filename):
    """Генерирует речь через Windows SAPI и сохраняет в WAV"""
    engine = pyttsx3.init()
    # Настраиваем скорость и громкость
    engine.setProperty('rate', 150)
    engine.setProperty('volume', 1.0)
    
    # Генерируем файл
    engine.save_to_file(text, filename)
    engine.runAndWait()
    
    # Читаем сгенерированный файл
    data, samplerate = sf.read(filename)
    os.remove(filename) # Удаляем временный файл
    return data, samplerate

def main():
    print("Генерация речи...")
    os.makedirs("data", exist_ok=True)
    
    # Текст для двух спикеров
    text_speaker_1 = "Привет, как твои дела? Я рад тебя видеть."
    text_speaker_2 = "Отлично, спасибо! А у тебя как проходит день?"
    
    # Генерируем аудио (в моно)
    audio_1, sr_1 = generate_speech(text_speaker_1, "data/temp_1.wav")
    audio_2, sr_2 = generate_speech(text_speaker_2, "data/temp_2.wav")
    
    # Приводим к одной частоте дискретизации (16000 Гц — стандарт для Whisper/NeMo)
    target_sr = 16000
    if sr_1 != target_sr:
        # Простейший ресемплинг (для теста достаточно)
        audio_1 = np.interp(
            np.linspace(0, len(audio_1), int(len(audio_1) * target_sr / sr_1)),
            np.arange(len(audio_1)), audio_1
        )
    if sr_2 != target_sr:
        audio_2 = np.interp(
            np.linspace(0, len(audio_2), int(len(audio_2) * target_sr / sr_2)),
            np.arange(len(audio_2)), audio_2
        )

    # Создаем 4-канальную матрицу (нули)
    # Длина = аудио 1 + аудио 2 + 1 секунда тишины в конце
    total_length = len(audio_1) + len(audio_2) + target_sr
    multichannel_audio = np.zeros((total_length, 4))
    
    # Спикер 1 говорит с 0-й секунды. Пишем в каналы 1 и 2 (индексы 0, 1)
    # Добавляем немного шума, чтобы каналы отличались (имитация реальных микрофонов)
    multichannel_audio[0:len(audio_1), 0] = audio_1 + np.random.normal(0, 0.001, len(audio_1))
    multichannel_audio[0:len(audio_1), 1] = audio_1 * 0.9 + np.random.normal(0, 0.001, len(audio_1))
    
    # Спикер 2 говорит с задержкой (например, через 2 секунды).
    # Пишем в каналы 3 и 4 (индексы 2, 3). 
    # Сделаем небольшое наложение (перекрытие) на 0.5 секунды.
    start_idx = target_sr * 2 
    end_idx = start_idx + len(audio_2)
    multichannel_audio[start_idx:end_idx, 2] = audio_2 + np.random.normal(0, 0.001, len(audio_2))
    multichannel_audio[start_idx:end_idx, 3] = audio_2 * 0.95 + np.random.normal(0, 0.001, len(audio_2))
    
    # Сохраняем итоговый файл
    output_path = "data/test_4ch.wav"
    sf.write(output_path, multichannel_audio, target_sr, subtype='PCM_16')
    
    print(f"✅ Успех! Создан файл: {os.path.abspath(output_path)}")
    print(f"Частота: {target_sr} Гц, Каналов: 4, Длительность: {total_length/target_sr:.2f} сек.")

if __name__ == "__main__":
    main()
