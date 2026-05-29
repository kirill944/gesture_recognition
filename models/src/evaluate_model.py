"""
Детальная оценка модели на различных метриках
"""

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import logging
from collections import defaultdict

from src.config import MODELS_DIR, PROCESSED_DATA_DIR

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_model_and_data():
    """Загружает обученную модель и тестовые данные"""
    model = tf.keras.models.load_model(MODELS_DIR / 'gesture_model.h5')
    label_encoder = joblib.load(MODELS_DIR / 'label_encoder.pkl')

    X_test = np.load(PROCESSED_DATA_DIR / 'test_features.npy')
    y_test = np.load(PROCESSED_DATA_DIR / 'test_processed_labels.npy')

    return model, label_encoder, X_test, y_test


def evaluate_by_user():
    """Оценивает модель для каждого пользователя отдельно"""
    # Здесь нужна информация о пользователях
    # В текущем датасете user_id доступен в аннотациях
    logger.info("Оценка по пользователям...")
    # Реализация требует загрузки user_id для тестовых видео
    pass


def evaluate_by_gesture_difficulty(model, X_test, y_test, label_encoder):
    """Анализирует, какие жесты распознаются лучше/хуже"""
    y_pred_proba = model.predict(X_test)
    y_pred = np.argmax(y_pred_proba, axis=1)

    # Метрики для каждого класса
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, average=None, zero_division=0
    )

    # Сортируем по F1-score
    results = []
    for i, class_name in enumerate(label_encoder.classes_):
        results.append({
            'gesture': class_name,
            'precision': precision[i],
            'recall': recall[i],
            'f1': f1[i],
            'support': support[i]
        })

    results.sort(key=lambda x: x['f1'])

    # Выводим лучшие и худшие жесты
    print("\n" + "=" * 50)
    print("ТОП-5 ЛУЧШИХ ЖЕСТОВ (по F1-score):")
    print("=" * 50)
    for res in results[-5:][::-1]:
        print(
            f"{res['gesture']:3s} - F1: {res['f1']:.3f}, Precision: {res['precision']:.3f}, Recall: {res['recall']:.3f}, Samples: {res['support']}")

    print("\n" + "=" * 50)
    print("ТОП-5 ХУДШИХ ЖЕСТОВ (по F1-score):")
    print("=" * 50)
    for res in results[:5]:
        print(
            f"{res['gesture']:3s} - F1: {res['f1']:.3f}, Precision: {res['precision']:.3f}, Recall: {res['recall']:.3f}, Samples: {res['support']}")

    return results


def plot_confidence_distribution(model, X_test, y_test, label_encoder):
    """Анализирует распределение уверенности модели"""
    y_pred_proba = model.predict(X_test)
    y_pred = np.argmax(y_pred_proba, axis=1)
    confidence = np.max(y_pred_proba, axis=1)

    plt.figure(figsize=(12, 5))

    # Распределение уверенности
    plt.subplot(1, 2, 1)
    plt.hist(confidence, bins=50, alpha=0.7, edgecolor='black')
    plt.axvline(x=0.7, color='r', linestyle='--', label='Threshold 0.7')
    plt.xlabel('Confidence')
    plt.ylabel('Count')
    plt.title('Distribution of Model Confidence')
    plt.legend()

    # Уверенность для правильных и неправильных предсказаний
    plt.subplot(1, 2, 2)
    correct_mask = (y_pred == y_test)
    wrong_mask = ~correct_mask

    plt.hist(confidence[correct_mask], bins=30, alpha=0.5, label='Correct', color='green')
    plt.hist(confidence[wrong_mask], bins=30, alpha=0.5, label='Wrong', color='red')
    plt.xlabel('Confidence')
    plt.ylabel('Count')
    plt.title('Confidence: Correct vs Wrong Predictions')
    plt.legend()

    plt.tight_layout()
    plt.savefig(MODELS_DIR / 'confidence_distribution.png')
    plt.show()

    logger.info(f"Средняя уверенность для правильных предсказаний: {confidence[correct_mask].mean():.3f}")
    logger.info(f"Средняя уверенность для неправильных предсказаний: {confidence[wrong_mask].mean():.3f}")


def main():
    logger.info("=" * 50)
    logger.info("ДЕТАЛЬНАЯ ОЦЕНКА МОДЕЛИ")
    logger.info("=" * 50)

    model, label_encoder, X_test, y_test = load_model_and_data()

    # Оценка по жестам
    results = evaluate_by_gesture_difficulty(model, X_test, y_test, label_encoder)

    # Анализ уверенности
    plot_confidence_distribution(model, X_test, y_test, label_encoder)

    # Сохраняем результаты
    import json
    with open(MODELS_DIR / 'evaluation_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    logger.info("Оценка завершена. Результаты сохранены.")


if __name__ == "__main__":
    main()