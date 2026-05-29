# src/extract_features.py

"""
Извлечение ключевых точек из видео с помощью MediaPipe
Поддерживает аугментацию данных для увеличения датасета
"""

import cv2
import mediapipe as mp
import numpy as np
from tqdm import tqdm
import logging
from pathlib import Path
from src.config import (
    TRAIN_DIR, TEST_DIR, PROCESSED_DATA_DIR,
    SEQUENCE_LENGTH, FEATURES_DIM
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

mp_holistic = mp.solutions.holistic


def extract_video_landmarks(video_path, max_frames=SEQUENCE_LENGTH):
    """
    Извлекает ключевые точки из видео (ДВЕ РУКИ)

    Args:
        video_path: путь к видеофайлу
        max_frames: максимальное количество кадров для извлечения

    Returns:
        numpy array формы (max_frames, FEATURES_DIM) или None при ошибке
        FEATURES_DIM = 126 (2 руки * 21 точка * 3 координаты)
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.warning(f"Не удалось открыть видео: {video_path}")
        return None

    landmarks_sequence = []
    frame_count = 0

    holistic = mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    try:
        while cap.isOpened() and frame_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            # Конвертируем BGR в RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(frame_rgb)

            frame_landmarks = []

            # ЛЕВАЯ РУКА (21 точка × 3 = 63)
            if results.left_hand_landmarks:
                for lm in results.left_hand_landmarks.landmark:
                    frame_landmarks.extend([lm.x, lm.y, lm.z])
            else:
                frame_landmarks.extend([0.0] * 63)

            # ПРАВАЯ РУКА (21 точка × 3 = 63)
            if results.right_hand_landmarks:
                for lm in results.right_hand_landmarks.landmark:
                    frame_landmarks.extend([lm.x, lm.y, lm.z])
            else:
                frame_landmarks.extend([0.0] * 63)

            # Проверка размера (должно быть ровно 126)
            if len(frame_landmarks) != FEATURES_DIM:
                if len(frame_landmarks) < FEATURES_DIM:
                    frame_landmarks.extend([0.0] * (FEATURES_DIM - len(frame_landmarks)))
                else:
                    frame_landmarks = frame_landmarks[:FEATURES_DIM]

            landmarks_sequence.append(frame_landmarks)
            frame_count += 1

    finally:
        holistic.close()
        cap.release()

    if len(landmarks_sequence) == 0:
        return None

    # Приводим все видео к одинаковой длине
    if len(landmarks_sequence) < max_frames:
        # Дополняем нулями
        padding = [[0.0] * FEATURES_DIM for _ in range(max_frames - len(landmarks_sequence))]
        landmarks_sequence.extend(padding)
    else:
        # Обрезаем до max_frames
        landmarks_sequence = landmarks_sequence[:max_frames]

    return np.array(landmarks_sequence, dtype=np.float32)


def augment_landmarks(landmarks_sequence):
    """
    Аугментация данных для увеличения размера датасета

    Создает несколько вариаций исходной последовательности:
    1. Оригинал
    2. Добавление случайного шума (±2%)
    3. Добавление небольшого шума (±1%)
    4. Ускорение (берем каждый 2-й кадр)
    5. Замедление (повторяем каждый кадр 2 раза)
    6. Сдвиг по времени (смещение на 3 кадра)
    7. Зеркальное отражение (для правой руки)

    Args:
        landmarks_sequence: исходная последовательность (time, features)

    Returns:
        list: список аугментированных последовательностей
    """
    augmented = []

    # 1. Оригинал
    augmented.append(landmarks_sequence)

    # 2. Шум ±2%
    noise_strong = np.random.normal(0, 0.02, landmarks_sequence.shape)
    augmented.append(landmarks_sequence + noise_strong)

    # 3. Шум ±1%
    noise_weak = np.random.normal(0, 0.01, landmarks_sequence.shape)
    augmented.append(landmarks_sequence + noise_weak)

    # 4. Ускорение (берем каждый 2-й кадр)
    if len(landmarks_sequence) > 15:
        speed_up = landmarks_sequence[::2]
        # Дополняем до нужной длины повторением последнего кадра
        while len(speed_up) < len(landmarks_sequence):
            speed_up = np.vstack([speed_up, speed_up[-1:]])
        augmented.append(speed_up[:len(landmarks_sequence)])

    # 5. Замедление (повторяем каждый кадр)
    slow_down = np.repeat(landmarks_sequence, 2, axis=0)
    augmented.append(slow_down[:len(landmarks_sequence)])

    # 6. Сдвиг по времени (смещение на 3 кадра)
    if len(landmarks_sequence) > 6:
        shift = np.random.randint(3, min(6, len(landmarks_sequence) // 3))
        shifted = landmarks_sequence[shift:]
        while len(shifted) < len(landmarks_sequence):
            shifted = np.vstack([shifted, shifted[-1:]])
        augmented.append(shifted[:len(landmarks_sequence)])

    # 7. Зеркальное отражение (отражаем X координаты для всех точек)
    flipped = landmarks_sequence.copy()
    # Проходим по каждому кадру и каждой точке
    for t in range(flipped.shape[0]):
        for point_idx in range(0, FEATURES_DIM, 3):
            # Отражаем X координату (первая в тройке x,y,z)
            if point_idx < FEATURES_DIM:
                flipped[t, point_idx] = 1.0 - flipped[t, point_idx]
    augmented.append(flipped)

    # 8. Масштабирование (небольшое изменение размера)
    scale_factor = np.random.uniform(0.9, 1.1)
    scaled = landmarks_sequence * scale_factor
    augmented.append(scaled)

    # 9. Обратный порядок кадров (инверсия времени)
    reversed_seq = landmarks_sequence[::-1]
    augmented.append(reversed_seq)

    # 10. Случайное удаление кадров (dropout)
    dropout_mask = np.random.random(landmarks_sequence.shape[0]) > 0.1
    dropped = landmarks_sequence[dropout_mask]
    while len(dropped) < len(landmarks_sequence):
        dropped = np.vstack([dropped, dropped[-1:]])
    augmented.append(dropped[:len(landmarks_sequence)])

    # 11. Интерполяция между кадрами
    interpolated = []
    for i in range(len(landmarks_sequence) - 1):
        interpolated.append(landmarks_sequence[i])
        # Добавляем промежуточный кадр
        mid = (landmarks_sequence[i] + landmarks_sequence[i + 1]) / 2
        interpolated.append(mid)
    interpolated.append(landmarks_sequence[-1])
    interpolated = np.array(interpolated)
    while len(interpolated) < len(landmarks_sequence):
        interpolated = np.vstack([interpolated, interpolated[-1:]])
    augmented.append(interpolated[:len(landmarks_sequence)])

    return augmented


def augment_landmarks_light(landmarks_sequence):
    """
    Легкая аугментация (используется для validation/test)
    """
    augmented = []
    augmented.append(landmarks_sequence)

    # Только небольшой шум
    noise = np.random.normal(0, 0.005, landmarks_sequence.shape)
    augmented.append(landmarks_sequence + noise)

    return augmented


def extract_features_for_split(video_ids, split_name, video_dir, use_augmentation=True):
    """
    Извлекает признаки для всех видео в сплите

    Args:
        video_ids: список ID видео
        split_name: название сплита ('train', 'test')
        video_dir: директория с видео
        use_augmentation: использовать ли аугментацию (только для train)

    Returns:
        features_array: массив признаков
        valid_ids_array: массив соответствующих ID
    """
    features = []
    valid_ids = []

    logger.info(f"Извлечение признаков для {split_name} ({len(video_ids)} видео)")

    for video_id in tqdm(video_ids, desc=f"Processing {split_name}"):
        video_path = video_dir / f"{video_id}.mp4"
        if not video_path.exists():
            logger.warning(f"Видео не найдено: {video_path}")
            continue

        landmarks = extract_video_landmarks(video_path)
        if landmarks is not None:
            # Для тренировочных данных добавляем аугментацию
            if use_augmentation and split_name == 'train':
                augmented_sequences = augment_landmarks(landmarks)
                for aug_seq in augmented_sequences:
                    features.append(aug_seq)
                    valid_ids.append(video_id)
            else:
                features.append(landmarks)
                valid_ids.append(video_id)

    if not features:
        logger.error(f"Не удалось извлечь признаки для {split_name}")
        return np.array([]), np.array([])

    features_array = np.array(features, dtype=np.float32)
    valid_ids_array = np.array(valid_ids)

    logger.info(f"Извлечено признаков для {split_name}: {len(features_array)} из {len(video_ids)} видео")
    logger.info(f"Форма признаков: {features_array.shape}")
    if use_augmentation and split_name == 'train':
        logger.info(f"Аугментация увеличила датасет в {len(features_array) / len(video_ids):.1f} раз")

    # Сохраняем
    np.save(PROCESSED_DATA_DIR / f'{split_name}_features.npy', features_array, allow_pickle=True)
    np.save(PROCESSED_DATA_DIR / f'{split_name}_processed_ids.npy', valid_ids_array, allow_pickle=True)

    return features_array, valid_ids_array


def main():
    """Основная функция извлечения признаков"""
    logger.info("=" * 50)
    logger.info("ИЗВЛЕЧЕНИЕ ПРИЗНАКОВ - ДВЕ РУКИ")
    logger.info("=" * 50)

    # Загружаем train и test ID
    train_ids_path = PROCESSED_DATA_DIR / 'train_ids.npy'
    test_ids_path = PROCESSED_DATA_DIR / 'test_ids.npy'

    if not train_ids_path.exists() or not test_ids_path.exists():
        logger.error("Файлы с ID не найдены. Сначала запустите data_preprocessing.py")
        return

    train_ids = np.load(train_ids_path, allow_pickle=True)
    test_ids = np.load(test_ids_path, allow_pickle=True)

    logger.info(f"Загружено train IDs: {len(train_ids)}")
    logger.info(f"Загружено test IDs: {len(test_ids)}")

    # Извлекаем признаки (для train используем аугментацию)
    train_features, train_valid_ids = extract_features_for_split(
        train_ids, 'train', TRAIN_DIR, use_augmentation=True
    )
    test_features, test_valid_ids = extract_features_for_split(
        test_ids, 'test', TEST_DIR, use_augmentation=False
    )

    # Сохраняем соответствующие метки
    train_labels_path = PROCESSED_DATA_DIR / 'train_labels.npy'
    test_labels_path = PROCESSED_DATA_DIR / 'test_labels.npy'

    if train_labels_path.exists() and len(train_valid_ids) > 0:
        all_train_labels = np.load(train_labels_path, allow_pickle=True)
        # Создаем словарь ID -> label
        id_to_label = {vid: label for vid, label in zip(train_ids, all_train_labels)}
        # Для аугментированных данных метки повторяются
        train_valid_labels = np.array([id_to_label[vid] for vid in train_valid_ids])
        np.save(PROCESSED_DATA_DIR / 'train_processed_labels.npy', train_valid_labels)
        logger.info(f"Сохранено train меток: {len(train_valid_labels)}")

    if test_labels_path.exists() and len(test_valid_ids) > 0:
        all_test_labels = np.load(test_labels_path, allow_pickle=True)
        id_to_label = {vid: label for vid, label in zip(test_ids, all_test_labels)}
        test_valid_labels = np.array([id_to_label[vid] for vid in test_valid_ids])
        np.save(PROCESSED_DATA_DIR / 'test_processed_labels.npy', test_valid_labels)
        logger.info(f"Сохранено test меток: {len(test_valid_labels)}")

    # Выводим итоговую статистику
    logger.info("=" * 50)
    logger.info("ИТОГОВАЯ СТАТИСТИКА:")
    logger.info(f"  Train: {len(train_valid_ids)} видео -> {len(train_features)} после аугментации")
    logger.info(f"  Test: {len(test_valid_ids)} видео")
    logger.info("=" * 50)
    logger.info("ИЗВЛЕЧЕНИЕ ПРИЗНАКОВ ЗАВЕРШЕНО")
    logger.info("=" * 50)


if __name__ == "__main__":
    main()