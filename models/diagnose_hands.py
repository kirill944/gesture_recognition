"""
Диагностика обнаружения рук в видео
"""

import cv2
import mediapipe as mp
from pathlib import Path
from src.config import TRAIN_DIR, TEST_DIR, PROCESSED_DATA_DIR
import numpy as np

mp_holistic = mp.solutions.holistic


def diagnose_video(video_path):
    """Проверяет, обнаруживаются ли руки в видео"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    frame_count = 0
    hands_detected = {'left': 0, 'right': 0, 'total': 0}

    with mp_holistic.Holistic(
            static_image_mode=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
    ) as holistic:

        while cap.isOpened() and frame_count < 30:
            ret, frame = cap.read()
            if not ret:
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(frame_rgb)

            if results.left_hand_landmarks:
                hands_detected['left'] += 1
            if results.right_hand_landmarks:
                hands_detected['right'] += 1

            frame_count += 1

    cap.release()

    return {
        'total_frames': frame_count,
        'left_detected': hands_detected['left'],
        'right_detected': hands_detected['right'],
        'left_ratio': hands_detected['left'] / frame_count if frame_count > 0 else 0,
        'right_ratio': hands_detected['right'] / frame_count if frame_count > 0 else 0
    }


def main():
    print("=" * 60)
    print("ДИАГНОСТИКА ОБНАРУЖЕНИЯ РУК В ВИДЕО")
    print("=" * 60)

    # Загружаем ID видео из processed данных
    train_ids_path = PROCESSED_DATA_DIR / 'train_ids.npy'
    if not train_ids_path.exists():
        print("Сначала запустите run_preprocessing.py")
        return

    train_ids = np.load(train_ids_path, allow_pickle=True)

    print(f"\nПроверка первых 10 видео из {len(train_ids)}...")
    print("-" * 60)

    results = []
    for video_id in train_ids[:10]:
        video_path = TRAIN_DIR / f"{video_id}.mp4"
        if video_path.exists():
            result = diagnose_video(video_path)
            if result:
                print(f"\nВидео: {video_id}")
                print(f"  Кадров: {result['total_frames']}")
                print(f"  Левая рука: {result['left_detected']}/{result['total_frames']} ({result['left_ratio']:.1%})")
                print(
                    f"  Правая рука: {result['right_detected']}/{result['total_frames']} ({result['right_ratio']:.1%})")
                results.append(result)

    if results:
        avg_left = np.mean([r['left_ratio'] for r in results])
        avg_right = np.mean([r['right_ratio'] for r in results])
        print("\n" + "=" * 60)
        print(f"СРЕДНЕЕ ПО 10 ВИДЕО:")
        print(f"  Левая рука обнаружена в {avg_left:.1%} кадров")
        print(f"  Правая рука обнаружена в {avg_right:.1%} кадров")

        if avg_left < 0.1 and avg_right < 0.1:
            print("\n⚠️ ПРОБЛЕМА: Руки не обнаруживаются на видео!")
            print("Возможные причины:")
            print("  1. На видео нет рук (нужны видео с жестами рук)")
            print("  2. Качество видео слишком низкое")
            print("  3. Руки находятся вне кадра или слишком маленькие")
            print("  4. Видео нужно предварительно обработать (обрезка, улучшение контраста)")


if __name__ == "__main__":
    main()