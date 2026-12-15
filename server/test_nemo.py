import os
import json
import soundfile as sf
import numpy as np
from omegaconf import OmegaConf
from nemo.collections.asr.models import ClusteringDiarizer

print("1. Подготовка аудио...")
audio, sr = sf.read("data/test_4ch.wav")
if len(audio.shape) > 1:
    audio = audio[:, 0]
sf.write("data/test_mono.wav", audio, sr)
duration = len(audio) / sr
print(f"Длительность: {duration:.2f} сек.")

print("2. Создание манифеста...")
manifest = {
    "audio_filepath": os.path.abspath("data/test_mono.wav"),
    "offset": 0,
    "duration": duration,
    "label": "infer",
    "text": "-",
    "num_speakers": 2,
    "rttm_filepath": None,
    "uem_filepath": None
}
with open("data/manifest.json", "w") as f:
    json.dump(manifest, f)

print("3. Создание фиктивного VAD-манифеста (весь звук — речь)...")
vad_rttm = f"SPEAKER test_mono 1 0.000 {duration:.3f} <NA> <NA> speech <NA> <NA>\n"
with open("data/vad.rttm", "w") as f:
    f.write(vad_rttm)

print("4. Настройка NeMo Diarizer (CPU, без VAD-модели)...")
config = OmegaConf.create({
    'device': 'cpu',
    'diarizer': {
        'manifest_filepath': os.path.abspath("data/manifest.json"),
        'out_dir': 'nemo_output',
        'oracle_vad': False,
        'collar': 0.25,
        'ignore_overlap': True,
        'vad': {
            'model_path': None,
            'external_vad_manifest': os.path.abspath("data/vad.rttm"),
            'parameters': {}
        },
        'speaker_embeddings': {
            'model_path': 'titanet_large',
            'parameters': {
                'window_length_in_sec': 1.5,
                'shift_length_in_sec': 0.75,
                'multiscale_weights': [1],
                'save_embeddings': False
            }
        },
        'clustering': {
            'parameters': {
                'oracle_num_speakers': False,
                'max_num_speakers': 2
            },
            'method': 'agglomerative'
        },
        'msdd_model_path': None
    }
})

print("5. Создание и запуск диаризатора...")
model = ClusteringDiarizer(cfg=config)
model.diarize()

print("\n=== РЕЗУЛЬТАТ ДИАРИЗАЦИИ (RTTM) ===")
rttm_file = "nemo_output/pred_rttms/test_mono.rttm"
if os.path.exists(rttm_file):
    with open(rttm_file, "r") as f:
        for line in f:
            print(line.strip())
else:
    print("Ошибка: RTTM файл не создан.")
