import cv2
import mediapipe as mp
import numpy as np

class HolisticTracker:
    def __init__(self,
                 static_image_mode=False,
                 model_complexity=1,
                 min_detection_confidence=0.5,
                 min_tracking_confidence=0.5):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=2,  # Максимум 2 руки
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        self.mp_drawing = mp.solutions.drawing_utils

    def process_frame(self, frame):
        """
        Возвращает annotated_frame и features (126 чисел):
        - первые 63: правая рука (21 точка × x,y,z)
        - вторые 63: левая рука (21 точка × x,y,z)
        Если рука отсутствует – нули.
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = self.hands.process(rgb_frame)
        rgb_frame.flags.writeable = True

        annotated_frame = frame.copy()
        right_features = np.zeros(63, dtype=np.float32)
        left_features = np.zeros(63, dtype=np.float32)

        if results.multi_hand_landmarks:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks,
                                                  results.multi_handedness):
                # Рисуем все руки
                self.mp_drawing.draw_landmarks(
                    annotated_frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

                # Извлекаем 63 признака (x,y,z для 21 точки)
                hand_vec = np.zeros(63, dtype=np.float32)
                idx = 0
                for lm in hand_landmarks.landmark:
                    hand_vec[idx] = lm.x
                    hand_vec[idx+1] = lm.y
                    hand_vec[idx+2] = lm.z
                    idx += 3

                # Распределяем по типу руки
                label = handedness.classification[0].label
                if label == "Right":
                    right_features = hand_vec
                elif label == "Left":
                    left_features = hand_vec

        # Объединяем: сначала правая, потом левая (порядок может быть важен – проверьте обучение)
        features = np.concatenate([right_features, left_features])
        return annotated_frame, features

    def release(self):
        self.hands.close()