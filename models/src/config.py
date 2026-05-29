# src/config.py

"""
Конфигурация для распознавания жестов - ДВЕ РУКИ
"""

import os
from pathlib import Path

# Базовые пути
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'data'
TRAIN_DIR = DATA_DIR / 'train'
TEST_DIR = DATA_DIR / 'test'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
MODELS_DIR = BASE_DIR / 'models'

# Создаем директории
for dir_path in [TRAIN_DIR, TEST_DIR, PROCESSED_DATA_DIR, MODELS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Файлы данных
ANNOTATIONS_FILE = DATA_DIR / 'annotations.csv'

# Параметры MediaPipe
MP_MODEL_COMPLEXITY = 1
MP_MIN_DETECTION_CONFIDENCE = 0.5
MP_MIN_TRACKING_CONFIDENCE = 0.5

# Параметры модели - ДВЕ РУКИ
SEQUENCE_LENGTH = 30              # 30 кадров (1 секунда при 30 fps)
FEATURES_DIM = 126               # 2 руки * 21 точка * 3 координаты = 126

# Параметры обучения
BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 0.001

# Параметры инференса
CONFIDENCE_THRESHOLD = 0.7
PREDICTION_BUFFER_SIZE = 5
CAMERA_INDEX = 0

# Раскомментируйте для быстрого теста:
# TARGET_GESTURES = ['А', 'Б', 'В', 'Г', 'Д', 'Е', 'Ж', 'З', 'И', 'К', 'Л', 'М', 'Н', 'О']

# Все буквы (но нужно много данных)
TARGET_GESTURES = [
    'А', 'Б', 'В', 'Г', 'Д', 'Е', 'Ж', 'З', 'И', 'К', 'Л', 'М', 'Н', 'О',
    'П', 'Р', 'С', 'Т', 'У', 'Ф', 'Х', 'Ц', 'Ч', 'Ш', 'Щ', 'Ъ', 'Ы', 'Ь', 'Э', 'Ю', 'Я'
]

MIN_SAMPLES_PER_GESTURE = 5      # Минимум примеров на букву