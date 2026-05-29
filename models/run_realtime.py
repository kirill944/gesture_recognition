#!/usr/bin/env python3
"""
Запуск real-time распознавания жестов
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import logging
from src.realtime_inference import main as realtime_main

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    logger.info("=" * 60)
    logger.info("ЗАПУСК REAL-TIME РАСПОЗНАВАНИЯ ЖЕСТОВ")
    logger.info("=" * 60)

    try:
        realtime_main()
    except FileNotFoundError as e:
        logger.error(f"Модель не найдена. Сначала запустите run_train.py: {e}")
    except Exception as e:
        logger.error(f"Ошибка: {e}", exc_info=True)


if __name__ == "__main__":
    main()