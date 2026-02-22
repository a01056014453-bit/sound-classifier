import os
import io
import soundfile as sf
from datasets import load_dataset, Audio

output_dir = os.path.expanduser("~/projects/Grit.on-app/data_collection/voice_data_hf")
os.makedirs(output_dir, exist_ok=True)

print("HuggingFace에서 한국어 음성 데이터 다운로드 중...")
ds = load_dataset("kresnik/zeroth_korean", split="train", streaming=True)
ds = ds.cast_column("audio", Audio(decode=False))

count = 0
for sample in ds:
    audio_info = sample["audio"]
    audio_bytes = audio_info.get("bytes")
    if audio_bytes:
        data, sr = sf.read(io.BytesIO(audio_bytes))
        path = os.path.join(output_dir, f"voice_{count:04d}.wav")
        sf.write(path, data, sr)
        count += 1
        if count % 50 == 0:
            print(f"  {count}개 저장 완료...")
        if count >= 500:
            break

print(f"\n완료! 총 {count}개 wav 파일 저장됨 -> {output_dir}")
