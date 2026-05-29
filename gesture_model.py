import numpy as np
import tensorflow as tf
import pickle
from collections import deque
from tensorflow.keras.layers import LSTM

class CustomLSTM(LSTM):
    def __init__(self, *args, **kwargs):
        kwargs.pop('time_major', None)
        super().__init__(*args, **kwargs)

class GesturePredictor:
    def __init__(self, model_path='models/models/best_gesture_model.h5',
                 label_path='models/models/label_encoder.pkl',
                 sequence_length=30):
        self.model = tf.keras.models.load_model(
            model_path,
            custom_objects={'LSTM': CustomLSTM}
        )
        with open(label_path, 'rb') as f:
            label_data = pickle.load(f)
        from sklearn.preprocessing import LabelEncoder
        if isinstance(label_data, LabelEncoder):
            self.label_encoder = label_data
        else:
            self.label_encoder = LabelEncoder()
            self.label_encoder.fit(label_data)
        self.sequence_length = sequence_length
        self.buffer = deque(maxlen=sequence_length)
        self.current_prediction = "Waiting"
        self.current_confidence = 0.0

        print(f"[INFO] Model expects {self.model.input_shape[-1]} features per frame")
        print(f"[INFO] Loaded {len(self.label_encoder.classes_)} gesture classes")

    def add_frame(self, features):
        # Изменено: ожидаем 126 признаков (обе руки)
        if features is None or len(features) != 126:
            return None
        self.buffer.append(features)

        if len(self.buffer) == self.sequence_length:
            input_seq = np.array(self.buffer, dtype=np.float32)   # (30, 126)
            input_seq = np.expand_dims(input_seq, axis=0)        # (1, 30, 126)
            preds = self.model.predict(input_seq, verbose=0)
            class_id = np.argmax(preds[0])
            confidence = float(preds[0][class_id])
            gesture = self.label_encoder.inverse_transform([class_id])[0]
            self.current_prediction = gesture
            self.current_confidence = confidence
            return gesture, confidence
        return None

    def get_prediction(self):
        return self.current_prediction, self.current_confidence