#!/usr/bin/env python3
"""
Запуск обучения модели
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import logging
from src.train_model import main as train_main

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    logger.info("=" * 60)
    logger.info("ЗАПУСК ОБУЧЕНИЯ МОДЕЛИ")
    logger.info("=" * 60)

    try:
        train_main()
    except FileNotFoundError as e:
        logger.error(f"Файлы не найдены. Сначала запустите run_preprocessing.py: {e}")
    except Exception as e:
        logger.error(f"Ошибка при обучении: {e}", exc_info=True)


if __name__ == "__main__":
    main()