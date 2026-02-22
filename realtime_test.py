import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import pyaudio
import librosa

# 1. 모델 로드
print("모델 로딩 중...")
yamnet = hub.load('https://tfhub.dev/google/yamnet/1')
classifier = tf.keras.models.load_model('sound_classifier.h5')
labels = ['voice', 'instrument', 'silence']
print("모델 로딩 완료!\n")

# 2. 마이크 설정
RATE = 16000
CHUNK = RATE * 2  # 2초 단위로 분석

pa = pyaudio.PyAudio()
stream = pa.open(format=pyaudio.paFloat32,
                 channels=1,
                 rate=RATE,
                 input=True,
                 frames_per_buffer=CHUNK)

print("=" * 40)
print("  실시간 소리 인식 테스트 시작!")
print("  (Ctrl+C로 종료)")
print("=" * 40)

try:
    while True:
        # 3. 마이크에서 오디오 읽기
        audio_data = stream.read(CHUNK, exception_on_overflow=False)
        wav = np.frombuffer(audio_data, dtype=np.float32)

        # 4. YAMNet 임베딩 추출
        scores, embeddings, spec = yamnet(wav)
        embedding = np.mean(embeddings.numpy(), axis=0).reshape(1, -1)

        # 5. 분류
        pred = classifier.predict(embedding, verbose=0)
        class_idx = np.argmax(pred)
        confidence = pred[0][class_idx] * 100

        # 6. 결과 출력
        bar = "█" * int(confidence / 5)
        print(f"  [{labels[class_idx]:>10}] {confidence:5.1f}% {bar}")

except KeyboardInterrupt:
    print("\n종료합니다.")
finally:
    stream.stop_stream()
    stream.close()
    pa.terminate()
