# src/train_model.py

"""
Обучение модели LSTM для распознавания жестов рук
Поддерживает class weights, early stopping, и сохранение лучшей модели
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

from src.config import (
    MODELS_DIR, PROCESSED_DATA_DIR, BATCH_SIZE, EPOCHS, LEARNING_RATE,
    SEQUENCE_LENGTH, FEATURES_DIM
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_data():
    """
    Загружает подготовленные признаки и метки

    Returns:
        X_train, y_train, X_val, y_val, X_test, y_test, label_encoder, num_classes
    """
    logger.info("Загрузка данных...")

    # Загружаем признаки
    X_train = np.load(PROCESSED_DATA_DIR / 'train_features.npy', allow_pickle=True)
    X_test = np.load(PROCESSED_DATA_DIR / 'test_features.npy', allow_pickle=True)

    # Загружаем метки
    y_train = np.load(PROCESSED_DATA_DIR / 'train_processed_labels.npy', allow_pickle=True)
    y_test = np.load(PROCESSED_DATA_DIR / 'test_processed_labels.npy', allow_pickle=True)

    # Конвертируем в float32
    X_train = X_train.astype(np.float32)
    X_test = X_test.astype(np.float32)

    # Разделяем train на train и validation (80/20)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train,
        test_size=0.2,
        random_state=42,
        stratify=y_train
    )

    # Загружаем энкодер меток
    label_encoder = joblib.load(PROCESSED_DATA_DIR / 'label_encoder.pkl')
    num_classes = len(label_encoder.classes_)

    logger.info(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    logger.info(f"Количество классов: {num_classes}")
    logger.info(f"Размер признаков: {FEATURES_DIM} (две руки)")
    logger.info(f"Классы: {list(label_encoder.classes_)}")

    # Выводим распределение классов
    unique_train, counts_train = np.unique(y_train, return_counts=True)
    logger.info("Распределение классов в train:")
    for cls, count in zip(unique_train, counts_train):
        logger.info(f"  {label_encoder.classes_[cls]}: {count}")

    return X_train, y_train, X_val, y_val, X_test, y_test, label_encoder, num_classes


def create_model(input_shape, num_classes):
    """
    Создает модель LSTM для распознавания жестов

    Архитектура:
    - 2 слоя LSTM с Dropout для регуляризации
    - Полносвязные слои для классификации

    Args:
        input_shape: форма входных данных (SEQUENCE_LENGTH, FEATURES_DIM)
        num_classes: количество классов жестов

    Returns:
        модель Keras
    """
    model = keras.Sequential([
        # Первый LSTM слой с возвратом последовательности
        layers.LSTM(128, input_shape=input_shape, return_sequences=True),
        layers.Dropout(0.3),
        layers.BatchNormalization(),

        # Второй LSTM слой
        layers.LSTM(64, return_sequences=False),
        layers.Dropout(0.3),
        layers.BatchNormalization(),

        # Полносвязные слои
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.2),

        # Выходной слой
        layers.Dense(num_classes, activation='softmax')
    ])

    return model


def get_class_weights(y_train):
    """
    Вычисляет веса классов для борьбы с дисбалансом

    Args:
        y_train: метки обучающей выборки

    Returns:
        словарь весов классов
    """
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    class_weight_dict = dict(enumerate(class_weights))

    logger.info("Class weights:")
    for class_id, weight in class_weight_dict.items():
        logger.info(f"  Class {class_id}: {weight:.3f}")

    return class_weight_dict


def train_model(model, X_train, y_train, X_val, y_val, class_weight_dict):
    """
    Обучает модель с коллбэками

    Args:
        model: модель Keras
        X_train, y_train: обучающие данные
        X_val, y_val: валидационные данные
        class_weight_dict: веса классов

    Returns:
        history: история обучения
    """
    # Компиляция модели
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Коллбэки - ВАЖНО: преобразуем WindowsPath в строку
    callbacks_list = [
        callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),
        # Используем .h5 формат вместо .keras
        callbacks.ModelCheckpoint(
            str(MODELS_DIR / 'best_gesture_model.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            save_weights_only=False,  # Явно указываем
            verbose=1
        ),
        callbacks.CSVLogger(
            str(MODELS_DIR / 'training_log.csv'),
            separator=',',
            append=False
        )
    ]

    # Обучение
    logger.info("Начало обучения модели...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weight_dict,
        callbacks=callbacks_list,
        verbose=1
    )

    return history


def evaluate_model(model, X_test, y_test, label_encoder):
    """
    Оценивает модель на тестовых данных

    Args:
        model: обученная модель
        X_test, y_test: тестовые данные
        label_encoder: энкодер меток

    Returns:
        accuracy: точность на тесте
    """
    logger.info("Оценка модели на тестовых данных...")

    # Предсказания
    y_pred_proba = model.predict(X_test)
    y_pred = np.argmax(y_pred_proba, axis=1)

    # Accuracy
    accuracy = np.mean(y_pred == y_test)
    logger.info(f"Test Accuracy: {accuracy:.4f}")

    # Classification report
    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_
    )
    plt.title('Confusion Matrix - Gesture Recognition')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(MODELS_DIR / 'confusion_matrix.png', dpi=150)
    plt.show()

    # Построчная точность по классам
    print("\n" + "=" * 60)
    print("PER-CLASS ACCURACY")
    print("=" * 60)
    for i, class_name in enumerate(label_encoder.classes_):
        class_mask = (y_test == i)
        if np.sum(class_mask) > 0:
            class_acc = np.mean(y_pred[class_mask] == i)
            print(f"  {class_name}: {class_acc:.2%} ({np.sum(class_mask)} samples)")

    return accuracy


def plot_training_history(history):
    """
    Визуализирует процесс обучения

    Args:
        history: история обучения от model.fit()
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(history.history['accuracy'], label='Train', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Validation', linewidth=2)
    axes[0].set_title('Model Accuracy', fontsize=14)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].legend(fontsize=12)
    axes[0].grid(True, alpha=0.3)

    # Находим лучшую точность
    best_val_acc = max(history.history['val_accuracy'])
    best_epoch = np.argmax(history.history['val_accuracy']) + 1
    axes[0].axhline(y=best_val_acc, color='g', linestyle='--', alpha=0.5)
    axes[0].text(0.02, 0.95, f'Best: {best_val_acc:.3f} at epoch {best_epoch}',
                 transform=axes[0].transAxes, fontsize=10, verticalalignment='top')

    # Loss
    axes[1].plot(history.history['loss'], label='Train', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Validation', linewidth=2)
    axes[1].set_title('Model Loss', fontsize=14)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Loss', fontsize=12)
    axes[1].legend(fontsize=12)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(MODELS_DIR / 'training_history.png', dpi=150)
    plt.show()

    # Выводим статистику
    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)
    print(f"Best validation accuracy: {best_val_acc:.4f} at epoch {best_epoch}")
    print(f"Final training accuracy: {history.history['accuracy'][-1]:.4f}")
    print(f"Final validation accuracy: {history.history['val_accuracy'][-1]:.4f}")
    print(f"Final training loss: {history.history['loss'][-1]:.4f}")
    print(f"Final validation loss: {history.history['val_loss'][-1]:.4f}")


def save_model(model, label_encoder):
    """
    Сохраняет модель и энкодер

    Args:
        model: обученная модель Keras
        label_encoder: энкодер меток
    """
    # Преобразуем пути в строки
    model_path_keras = str(MODELS_DIR / 'gesture_model.keras')
    model_path_h5 = str(MODELS_DIR / 'gesture_model.h5')
    encoder_path = str(MODELS_DIR / 'label_encoder.pkl')
    config_path = str(MODELS_DIR / 'model_config.json')

    # Сохраняем модель в формате .keras (рекомендуемый)
    model.save(model_path_keras)

    # Также сохраняем в формате .h5 для совместимости
    model.save(model_path_h5)

    # Сохраняем энкодер меток
    joblib.dump(label_encoder, encoder_path)

    # Сохраняем конфигурацию модели
    config = {
        'sequence_length': SEQUENCE_LENGTH,
        'features_dim': FEATURES_DIM,
        'num_classes': len(label_encoder.classes_),
        'classes': label_encoder.classes_.tolist()
    }
    import json
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    logger.info(f"Модель сохранена в {MODELS_DIR}")
    logger.info(f"  - gesture_model.keras (Keras format)")
    logger.info(f"  - gesture_model.h5 (HDF5 format)")
    logger.info(f"  - label_encoder.pkl")
    logger.info(f"  - model_config.json")


def main():
    """
    Основная функция обучения модели
    """
    logger.info("=" * 60)
    logger.info("ОБУЧЕНИЕ МОДЕЛИ - ДВЕ РУКИ")
    logger.info("=" * 60)

    try:
        # 1. Загружаем данные
        X_train, y_train, X_val, y_val, X_test, y_test, label_encoder, num_classes = load_data()

        # 2. Проверяем, что данные не пустые
        if len(X_train) == 0 or len(X_test) == 0:
            logger.error("Нет данных для обучения! Проверьте preprocessing.")
            return

        # 3. Создаем модель
        input_shape = (X_train.shape[1], X_train.shape[2])
        logger.info(f"Input shape: {input_shape}")
        logger.info(f"  - SEQUENCE_LENGTH: {SEQUENCE_LENGTH} кадров")
        logger.info(f"  - FEATURES_DIM: {FEATURES_DIM} признаков (2 руки)")

        model = create_model(input_shape, num_classes)
        model.summary()

        # 4. Вычисляем веса классов
        class_weight_dict = get_class_weights(y_train)

        # 5. Обучаем модель
        history = train_model(model, X_train, y_train, X_val, y_val, class_weight_dict)

        # 6. Визуализируем результаты
        plot_training_history(history)

        # 7. Оцениваем на тестовых данных
        test_accuracy = evaluate_model(model, X_test, y_test, label_encoder)

        # 8. Сохраняем модель
        save_model(model, label_encoder)

        # 9. Финальная статистика
        logger.info("=" * 60)
        logger.info("ОБУЧЕНИЕ ЗАВЕРШЕНО УСПЕШНО!")
        logger.info(f"  Test Accuracy: {test_accuracy:.4f} ({test_accuracy * 100:.1f}%)")
        logger.info(f"  Classes: {len(label_encoder.classes_)}")
        logger.info(f"  Train samples: {len(X_train)}")
        logger.info(f"  Validation samples: {len(X_val)}")
        logger.info(f"  Test samples: {len(X_test)}")
        logger.info("=" * 60)

    except FileNotFoundError as e:
        logger.error(f"Файл не найден: {e}")
        logger.info("Убедитесь, что сначала запустили run_preprocessing.py и extract_features.py")
    except Exception as e:
        logger.error(f"Ошибка при обучении: {e}", exc_info=True)


if __name__ == "__main__":
    main()