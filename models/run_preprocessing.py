#!/usr/bin/env python3
"""
Запуск полного пайплайна предобработки данных
"""

import sys
import subprocess
import logging
from pathlib import Path

# Добавляем src в путь
sys.path.insert(0, str(Path(__file__).parent))

from src.config import TRAIN_DIR, TEST_DIR

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def check_videos_exist():
    """Проверяет наличие видеофайлов в папках train и test"""
    from src.data_preprocessing import load_and_clean_data

    logger.info("Проверка наличия видеофайлов...")

    # Проверяем train папку
    train_videos = list(TRAIN_DIR.glob("*.mp4"))
    test_videos = list(TEST_DIR.glob("*.mp4"))

    logger.info(f"Найдено видео в train: {len(train_videos)}")
    logger.info(f"Найдено видео в test: {len(test_videos)}")

    if len(train_videos) == 0 and len(test_videos) == 0:
        logger.error("Нет видеофайлов в папках data/train/ и data/test/")
        logger.info("Пожалуйста, скопируйте видеофайлы в соответствующие папки")
        return False

    return True


def main():
    logger.info("=" * 60)
    logger.info("ЗАПУСК ПАЙПЛАЙНА ПРЕДОБРАБОТКИ ДАННЫХ")
    logger.info("=" * 60)

    # 1. Проверяем наличие видео
    if not check_videos_exist():
        return

    # 2. Предобработка аннотаций
    logger.info("\n" + "=" * 40)
    logger.info("ШАГ 1: Предобработка аннотаций")
    logger.info("=" * 40)

    from src.data_preprocessing import main as preprocess_main
    try:
        preprocess_main()
    except Exception as e:
        logger.error(f"Ошибка при предобработке: {e}")
        return

    # 3. Извлечение признаков
    logger.info("\n" + "=" * 40)
    logger.info("ШАГ 2: Извлечение признаков с MediaPipe")
    logger.info("=" * 40)

    from src.extract_features import main as extract_main
    try:
        extract_main()
    except Exception as e:
        logger.error(f"Ошибка при извлечении признаков: {e}")
        return

    logger.info("\n" + "=" * 60)
    logger.info("ПРЕДОБРАБОТКА УСПЕШНО ЗАВЕРШЕНА!")
    logger.info("Теперь можно запустить обучение: python run_train.py")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()