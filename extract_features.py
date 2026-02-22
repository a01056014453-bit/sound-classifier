# extract_features.py 라는 이름으로 저장하세요.
import os
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import librosa

# 1. 모델 로드 및 경로 설정
model = hub.load('https://tfhub.dev/google/yamnet/1')
base_path = os.path.expanduser("~/projects/Grit.on-app/data_collection/audioset_data")
classes = ['voice', 'instrument', 'silence']

X, y = [], []

print("--- 특징 추출 시작 (이 과정은 수 분이 소요될 수 있습니다) ---")

for idx, label in enumerate(classes):
    files = [os.path.join(base_path, label, f) for f in os.listdir(os.path.join(base_path, label))]
    for f in files[:500]:
        try:
            wav, _ = librosa.load(f, sr=16000)
            # YAMNet 특징 추출 (임베딩 뽑기)
            scores, embeddings, spectrogram = model(wav)
            # 평균 임베딩 값을 학습 데이터로 사용
            X.append(np.mean(embeddings, axis=0))
            y.append(idx)
        except Exception as e:
            continue
    print(f"{label} 클래스 완료")

# 결과 저장
np.savez('processed_data.npz', X=np.array(X), y=np.array(y))
print("--- 특징 추출 완료! 'processed_data.npz' 파일이 생성되었습니다. ---")
