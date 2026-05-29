# src/realtime_inference.py (две руки)

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from collections import deque
import time
import threading
import queue
import joblib
import logging
from dataclasses import dataclass
from typing import Optional, Tuple

from src.config import (
    CAMERA_INDEX, SEQUENCE_LENGTH, FEATURES_DIM, CONFIDENCE_THRESHOLD,
    PREDICTION_BUFFER_SIZE, MODELS_DIR
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils


@dataclass
class PredictionResult:
    gesture: str
    confidence: float
    timestamp: float


class GestureRecognizer:
    """Распознавание жестов - ДВЕ РУКИ"""

    def __init__(self):
        self.model = None
        self.label_encoder = None
        self.load_model()

        self.landmarks_buffer = deque(maxlen=SEQUENCE_LENGTH)
        self.predictions_buffer = deque(maxlen=PREDICTION_BUFFER_SIZE)
        self.last_prediction = None
        self.running = False
        self.inference_queue = queue.Queue(maxsize=2)
        self.result_queue = queue.Queue()
        self.inference_thread = None

        self.holistic = mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.frame_count = 0
        self.fps = 0
        self.last_fps_time = time.time()

    def load_model(self):
        logger.info("Загрузка модели...")
        model_path = MODELS_DIR / 'gesture_model.h5'
        encoder_path = MODELS_DIR / 'label_encoder.pkl'

        if not model_path.exists() or not encoder_path.exists():
            raise FileNotFoundError("Модель не найдена. Сначала запустите train_model.py")

        self.model = tf.keras.models.load_model(model_path)
        self.label_encoder = joblib.load(encoder_path)
        logger.info(f"Модель загружена. Классы: {list(self.label_encoder.classes_)}")

    def extract_landmarks(self, results) -> Optional[np.ndarray]:
        """Извлекает ДВЕ руки (левая + правая) = 126 признаков"""
        landmarks = []

        # Левая рука (63)
        if results.left_hand_landmarks:
            for lm in results.left_hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
        else:
            landmarks.extend([0.0] * 63)

        # Правая рука (63)
        if results.right_hand_landmarks:
            for lm in results.right_hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
        else:
            landmarks.extend([0.0] * 63)

        if len(landmarks) != FEATURES_DIM:
            return None

        return np.array(landmarks, dtype=np.float32)

    def predict(self, sequence: np.ndarray) -> Tuple[str, float]:
        input_batch = sequence.reshape(1, SEQUENCE_LENGTH, FEATURES_DIM)
        predictions = self.model.predict(input_batch, verbose=0)
        confidence = np.max(predictions)
        predicted_class = np.argmax(predictions)
        gesture = self.label_encoder.inverse_transform([predicted_class])[0]
        return gesture, confidence

    def inference_worker(self):
        while self.running:
            try:
                sequence = self.inference_queue.get(timeout=0.1)
                gesture, confidence = self.predict(sequence)
                self.result_queue.put(PredictionResult(gesture, confidence, time.time()))
            except queue.Empty:
                continue

    def start_inference_thread(self):
        self.running = True
        self.inference_thread = threading.Thread(target=self.inference_worker, daemon=True)
        self.inference_thread.start()

    def stop_inference_thread(self):
        self.running = False
        if self.inference_thread:
            self.inference_thread.join(timeout=2)

    def process_frame(self, frame: np.ndarray, draw_landmarks: bool = True) -> Tuple[np.ndarray, Optional[str]]:
        self.frame_count += 1
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.holistic.process(frame_rgb)

        # Рисуем обе руки
        if draw_landmarks:
            if results.left_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=2)
                )
            if results.right_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)
                )

        landmarks = self.extract_landmarks(results)
        if landmarks is not None:
            self.landmarks_buffer.append(landmarks)

        current_gesture = None
        if len(self.landmarks_buffer) == SEQUENCE_LENGTH:
            sequence = np.array(self.landmarks_buffer)
            if self.running and self.inference_queue.qsize() < 2:
                try:
                    self.inference_queue.put_nowait(sequence)
                except queue.Full:
                    pass

            try:
                result = self.result_queue.get_nowait()
                self.predictions_buffer.append(result)

                if len(self.predictions_buffer) == PREDICTION_BUFFER_SIZE:
                    gesture_counts = {}
                    for pred in self.predictions_buffer:
                        gesture_counts[pred.gesture] = gesture_counts.get(pred.gesture, 0) + 1
                    most_common = max(gesture_counts.items(), key=lambda x: x[1])
                    gesture = most_common[0]
                    avg_confidence = np.mean([p.confidence for p in self.predictions_buffer if p.gesture == gesture])
                    if avg_confidence >= CONFIDENCE_THRESHOLD:
                        current_gesture = gesture
            except queue.Empty:
                pass

        # Обновляем FPS
        current_time = time.time()
        if current_time - self.last_fps_time >= 1.0:
            self.fps = self.frame_count / (current_time - self.last_fps_time)
            self.frame_count = 0
            self.last_fps_time = current_time

        return frame, current_gesture

    def cleanup(self):
        self.stop_inference_thread()
        self.holistic.close()


def draw_ui(frame: np.ndarray, gesture: Optional[str], fps: float):
    h, w = frame.shape[:2]

    # FPS
    cv2.rectangle(frame, (0, 0), (w, 60), (0, 0, 0), -1)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, "Two Hands Mode", (w - 150, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    # Результат
    if gesture:
        text = f"Gesture: {gesture}"
        color = (0, 255, 0)
        cv2.rectangle(frame, (0, h - 100), (w, h), (0, 0, 0), -1)
        cv2.putText(frame, text, (w // 2 - 150, h - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    else:
        cv2.rectangle(frame, (0, h - 60), (w, h), (0, 0, 0), -1)
        cv2.putText(frame, "Detecting...", (w // 2 - 80, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    return frame


def main():
    logger.info("=" * 50)
    logger.info("REAL-TIME РАСПОЗНАВАНИЕ - ДВЕ РУКИ")
    logger.info("=" * 50)

    recognizer = GestureRecognizer()
    recognizer.start_inference_thread()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        logger.error("Не удалось открыть камеру")
        return

    logger.info("Камера запущена. Нажмите 'q' для выхода.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            processed_frame, gesture = recognizer.process_frame(frame, draw_landmarks=True)
            final_frame = draw_ui(processed_frame, gesture, recognizer.fps)

            cv2.imshow('Gesture Recognition - Two Hands', final_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except Exception as e:
        logger.error(f"Ошибка: {e}")
    finally:
        recognizer.cleanup()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()