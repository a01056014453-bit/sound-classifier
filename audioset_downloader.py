"""
AudioSet 선별 다운로드 스크립트
- 악기 연주 / 사람 목소리 / 무음(배경소음) 클래스만 다운로드
- 클래스당 최대 500개 클립 제한

사전 설치 필요:
    pip install yt-dlp pandas
    brew install ffmpeg  (Mac 기준)

사용법:
    python audioset_downloader.py
"""

import os
import csv
import subprocess
import random
from pathlib import Path

# ─────────────────────────────────────────────
# 설정
# ─────────────────────────────────────────────

OUTPUT_DIR = "./audioset_data"       # 저장 폴더
MAX_PER_CLASS = 500                  # 클래스당 최대 다운로드 수
CLIP_DURATION = 3                    # 클립 길이 (초)
SAMPLE_RATE = 16000                  # YAMNet 입력 규격
RANDOM_SEED = 42

# AudioSet 레이블 ID 정의
# 전체 레이블 목록: http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv
TARGET_LABELS = {
    "instrument": [
        "/m/04rlf",   # Music (general)
        "/m/0l14jd",  # Musical instrument
        "/m/026t6",   # Guitar
        "/m/05r5c",   # Piano
        "/m/0l14_3",  # Violin
        "/m/01kcd",   # Drums
        "/m/03gvt",   # Flute
        "/m/07brj",   # Trumpet
    ],
    "voice": [
        "/m/09x0r",   # Speech
        "/m/05zppz",  # Male speech
        "/m/02zsn",   # Female speech
        "/m/0ytgt",   # Child speech
        "/m/01h8n0",  # Conversation
        "/m/0156q7",  # Narration
    ],
    "silence": [
        "/m/028v0c",  # Silence
        "/m/01jwx6",  # White noise
        "/m/07p6fty",  # Background noise
        "/m/0chx0",   # Crowd noise (원거리, 무음에 가까운 배경)
    ],
}

# AudioSet CSV 파일 URL
AUDIOSET_CSV_URLS = {
    "balanced_train": "http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/balanced_train_segments.csv",
    "eval":           "http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/eval_segments.csv",
}

# ─────────────────────────────────────────────
# 유틸 함수
# ─────────────────────────────────────────────

def download_csv(url: str, save_path: str):
    """AudioSet 세그먼트 CSV 다운로드"""
    print(f"[CSV 다운로드] {url}")
    subprocess.run(["curl", "-L", "-o", save_path, url], check=True)


def parse_audioset_csv(csv_path: str, target_label_ids: list[str], max_count: int) -> list[dict]:
    """CSV에서 target label에 해당하는 행만 파싱"""
    results = []
    target_set = set(target_label_ids)

    with open(csv_path, "r") as f:
        # AudioSet CSV 앞 3줄은 주석
        lines = [l for l in f if not l.startswith("#")]

    reader = csv.reader(lines)
    for row in reader:
        if len(row) < 4:
            continue
        ytid      = row[0].strip()
        start_sec = float(row[1].strip())
        end_sec   = float(row[2].strip())
        labels    = set(l.strip().strip('"') for l in row[3:])

        if labels & target_set:  # 교집합이 있으면 해당 클립
            results.append({
                "ytid": ytid,
                "start": start_sec,
                "end":   end_sec,
            })

        if len(results) >= max_count * 3:  # 여유분 확보 후 중단
            break

    # 랜덤 셔플 후 max_count 개만
    random.seed(RANDOM_SEED)
    random.shuffle(results)
    return results[:max_count]


def download_clip(ytid: str, start: float, duration: float, out_path: str) -> bool:
    """yt-dlp + ffmpeg으로 특정 구간만 다운로드 후 16kHz WAV 변환"""
    url = f"https://www.youtube.com/watch?v={ytid}"
    tmp_path = out_path.replace(".wav", "_tmp.%(ext)s")

    # 1) yt-dlp로 오디오만 다운로드
    dl_cmd = [
        "yt-dlp",
        "-x",                          # 오디오 추출
        "--audio-format", "wav",
        "--postprocessor-args", f"-ss {start} -t {duration}",
        "-o", tmp_path,
        "--quiet",
        "--no-warnings",
        url,
    ]
    result = subprocess.run(dl_cmd, capture_output=True)
    if result.returncode != 0:
        return False

    # 2) ffmpeg으로 16kHz mono WAV 변환
    tmp_wav = tmp_path.replace("%(ext)s", "wav")
    conv_cmd = [
        "ffmpeg", "-y",
        "-i", tmp_wav,
        "-ar", str(SAMPLE_RATE),
        "-ac", "1",                    # mono
        out_path,
    ]
    result = subprocess.run(conv_cmd, capture_output=True)

    # 임시 파일 정리
    Path(tmp_wav).unlink(missing_ok=True)

    return result.returncode == 0


# ─────────────────────────────────────────────
# 메인 실행
# ─────────────────────────────────────────────

def main():
    random.seed(RANDOM_SEED)
    base_dir = Path(OUTPUT_DIR)

    # 클래스별 폴더 생성
    for cls in TARGET_LABELS:
        (base_dir / cls).mkdir(parents=True, exist_ok=True)

    # CSV 다운로드 (없으면)
    csv_dir = base_dir / "_csv"
    csv_dir.mkdir(exist_ok=True)

    csv_paths = []
    for name, url in AUDIOSET_CSV_URLS.items():
        path = str(csv_dir / f"{name}.csv")
        if not Path(path).exists():
            download_csv(url, path)
        csv_paths.append(path)

    # 클래스별 다운로드
    for cls, label_ids in TARGET_LABELS.items():
        print(f"\n{'='*50}")
        print(f"[{cls.upper()}] 클립 수집 시작 (목표: {MAX_PER_CLASS}개)")
        print(f"{'='*50}")

        # 모든 CSV에서 후보 수집
        candidates = []
        for csv_path in csv_paths:
            candidates += parse_audioset_csv(csv_path, label_ids, MAX_PER_CLASS)

        # 중복 제거
        seen = set()
        unique = []
        for c in candidates:
            if c["ytid"] not in seen:
                seen.add(c["ytid"])
                unique.append(c)

        print(f"  후보 클립: {len(unique)}개")

        success = 0
        for i, clip in enumerate(unique):
            if success >= MAX_PER_CLASS:
                break

            out_path = str(base_dir / cls / f"{cls}_{success:04d}.wav")
            if Path(out_path).exists():
                success += 1
                continue

            print(f"  [{i+1}/{len(unique)}] {clip['ytid']} ({clip['start']}s~) ... ", end="", flush=True)
            ok = download_clip(clip["ytid"], clip["start"], CLIP_DURATION, out_path)
            if ok:
                success += 1
                print(f"✓ ({success}/{MAX_PER_CLASS})")
            else:
                print("✗ 실패 (삭제된 영상 또는 오류)")

        print(f"\n[{cls}] 완료: {success}개 저장 → {base_dir / cls}")

    print("\n\n✅ 전체 다운로드 완료!")
    print(f"저장 위치: {base_dir.resolve()}")

    # 최종 현황 출력
    print("\n📊 클래스별 수집 현황:")
    for cls in TARGET_LABELS:
        count = len(list((base_dir / cls).glob("*.wav")))
        bar = "█" * (count // 10) + f" {count}개"
        print(f"  {cls:12s}: {bar}")


if __name__ == "__main__":
    main()
