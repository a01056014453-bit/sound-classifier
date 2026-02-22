import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# 1. 특징 데이터 로드
data = np.load('processed_data.npz')
X = data['X']
y = data['y']

# 2. 데이터 분할 (학습용 80%, 검증용 20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 3. 심층 신경망(DNN) 모델 설계
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(1024,)), # YAMNet 임베딩 크기
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(3, activation='softmax') # 3개 클래스: 0(voice), 1(instrument), 2(silence)
])

# 4. 컴파일
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 5. 모델 학습 시작
print("--- 모델 학습 시작 ---")
history = model.fit(
    X_train, y_train,
    epochs=30,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# 6. 모델 저장 (추후 실시간 인식에 사용)
model.save('sound_classifier.h5')
print("\n--- 모델 저장 완료: sound_classifier.h5 ---")
