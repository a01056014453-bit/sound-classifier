import os, shutil, glob

base_path = os.path.expanduser("~/projects/Grit.on-app/data_collection")
target_root = os.path.join(base_path, "audioset_data")

# 1. 집결지 폴더 생성
for cat in ['voice', 'instrument', 'silence']:
    os.makedirs(os.path.join(target_root, cat), exist_ok=True)

# 2. 데이터 복사 함수
def copy_data(src_pattern, target_cat, prefix):
    files = glob.glob(os.path.join(base_path, src_pattern), recursive=True)
    for i, f in enumerate(files[:500]):
        shutil.copy(f, os.path.join(target_root, target_cat, f"{prefix}_{i:04d}.wav"))
    print(f"{target_cat} 복사 완료: {len(files[:500])}개")

# 3. 각 소스별 복사 실행
print("--- 데이터 최종 정리 시작 ---")
copy_data("ESC-50-master/audio/*.wav", "silence", "silence")
copy_data("nsynth-test/audio/*.wav", "instrument", "inst")
copy_data("voice_data_hf/*.wav", "voice", "voice")

print(f"\n--- 모든 준비가 끝났습니다! ---")
print(f"최종 데이터 경로: {target_root}")