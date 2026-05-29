# src/data_preprocessing.py

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from collections import Counter
import logging
from src.config import (
    ANNOTATIONS_FILE, TARGET_GESTURES, MIN_SAMPLES_PER_GESTURE,
    TRAIN_DIR, TEST_DIR, PROCESSED_DATA_DIR
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def check_video_exists(attachment_id, split='train'):
    """Проверяет существование видео в папке train или test"""
    if split == 'train':
        video_path = TRAIN_DIR / f"{attachment_id}.mp4"
    else:
        video_path = TEST_DIR / f"{attachment_id}.mp4"
    return video_path.exists()


def load_and_clean_data():
    """Загружает и очищает данные - только буквы, с проверкой существования видео"""
    logger.info("Загрузка аннотаций из %s", ANNOTATIONS_FILE)
    df = pd.read_csv(ANNOTATIONS_FILE, sep='\t')

    logger.info("Исходное количество записей: %d", len(df))

    # Фильтруем только буквы
    df_filtered = df[df['text'].isin(TARGET_GESTURES)].copy()
    logger.info("После фильтрации по буквам: %d записей", len(df_filtered))
    logger.info("Уникальных букв: %d", df_filtered['text'].nunique())

    # Определяем split по наличию видео в папках
    def get_split(attachment_id):
        if check_video_exists(attachment_id, 'train'):
            return 'train'
        elif check_video_exists(attachment_id, 'test'):
            return 'test'
        else:
            return 'unknown'

    df_filtered['split'] = df_filtered['attachment_id'].apply(get_split)

    # Статистика по split'ам
    train_count = len(df_filtered[df_filtered['split'] == 'train'])
    test_count = len(df_filtered[df_filtered['split'] == 'test'])
    unknown_count = len(df_filtered[df_filtered['split'] == 'unknown'])

    logger.info("Распределение по папкам:")
    logger.info("  Train: %d видео", train_count)
    logger.info("  Test: %d видео", test_count)
    logger.info("  Unknown (не найдены): %d видео", unknown_count)

    # Удаляем неизвестные
    df_filtered = df_filtered[df_filtered['split'] != 'unknown']

    # Статистика по буквам
    letter_counts = df_filtered['text'].value_counts()
    logger.info("Статистика по буквам (топ-10):")
    for letter, count in list(letter_counts.items())[:10]:
        logger.info(f"  {letter}: {count} примеров")

    # Фильтруем буквы с недостаточным количеством примеров
    valid_letters = letter_counts[letter_counts >= MIN_SAMPLES_PER_GESTURE].index.tolist()
    df_filtered = df_filtered[df_filtered['text'].isin(valid_letters)]
    logger.info("После фильтрации по мин. примерам: %d записей, %d букв",
                len(df_filtered), len(valid_letters))

    # Удаляем дубликаты
    df_filtered = df_filtered.drop_duplicates(subset=['attachment_id'])
    logger.info("После удаления дубликатов: %d записей", len(df_filtered))

    return df_filtered


def prepare_labels(df):
    """Подготавливает метки для обучения"""
    label_encoder = LabelEncoder()
    labels = label_encoder.fit_transform(df['text'])

    logger.info("Уникальных классов (букв): %d", len(label_encoder.classes_))
    logger.info("Буквы: %s", list(label_encoder.classes_))

    return labels, label_encoder


def save_processed_data(df, label_encoder):
    """Сохраняет подготовленные данные раздельно для train и test"""
    import joblib

    # Разделяем по split
    train_df = df[df['split'] == 'train']
    test_df = df[df['split'] == 'test']

    # Train
    np.save(PROCESSED_DATA_DIR / 'train_ids.npy', train_df['attachment_id'].values)
    np.save(PROCESSED_DATA_DIR / 'train_labels.npy', label_encoder.transform(train_df['text']))

    # Test
    np.save(PROCESSED_DATA_DIR / 'test_ids.npy', test_df['attachment_id'].values)
    np.save(PROCESSED_DATA_DIR / 'test_labels.npy', label_encoder.transform(test_df['text']))

    # Сохраняем энкодер
    joblib.dump(label_encoder, PROCESSED_DATA_DIR / 'label_encoder.pkl')

    logger.info("Сохранено:")
    logger.info("  Train: %d видео", len(train_df))
    logger.info("  Test: %d видео", len(test_df))
    logger.info("Данные сохранены в %s", PROCESSED_DATA_DIR)

    return train_df, test_df


def main():
    """Основная функция preprocessing"""
    logger.info("=" * 50)
    logger.info("НАЧАЛО ПРЕДОБРАБОТКИ (ТОЛЬКО БУКВЫ)")
    logger.info("=" * 50)

    df = load_and_clean_data()
    labels, label_encoder = prepare_labels(df)
    train_df, test_df = save_processed_data(df, label_encoder)

    logger.info("=" * 50)
    logger.info("ПРЕДОБРАБОТКА ЗАВЕРШЕНА")
    logger.info("=" * 50)

    return df, label_encoder


if __name__ == "__main__":
    main()