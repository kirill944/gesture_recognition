from flask import Flask, render_template, Response, jsonify, request, send_from_directory
import cv2
import numpy as np
import os
import time
from threading import Lock
import platform
import subprocess

from holistic_tracker import HolisticTracker
from gesture_model import GesturePredictor

app = Flask(__name__,
            static_folder='static',
            static_url_path='/static')
app.config['SECRET_KEY'] = 'your-secret-key-here'

# Инициализация трекера Holistic
tracker = HolisticTracker(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Инициализация модели жестов
predictor = GesturePredictor(
    model_path='models/models/best_gesture_model.h5',
    label_path='models/models/label_encoder.pkl',
    sequence_length=30
)

# Глобальное состояние
current_prediction = "Waiting"
current_confidence = 0.0
prediction_lock = Lock()

fps_counter = 0
last_fps_time = time.time()
actual_fps = 30

frame_counter = 0
FRAME_SKIP = 0            # можно увеличить для производительности
mirror_enabled = True
current_camera_id = 0

# ========== Функции работы с камерами (скопированы из вашего app.py) ==========
def get_available_cameras():
    available_cameras = []
    backends = []
    if platform.system() == "Windows":
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    elif platform.system() == "Darwin":
        backends = [cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_V4L2, cv2.CAP_ANY]

    for i in range(10):
        for backend in backends:
            try:
                if backend != cv2.CAP_ANY:
                    cap = cv2.VideoCapture(i, backend)
                else:
                    cap = cv2.VideoCapture(i)
                if cap.isOpened():
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    camera_name = get_camera_name(i)
                    available_cameras.append({
                        'id': i,
                        'name': camera_name,
                        'resolution': f"{width}x{height}"
                    })
                    cap.release()
                    break
            except Exception:
                continue
    return available_cameras

def get_camera_name(camera_id):
    if platform.system() == "Windows":
        try:
            result = subprocess.run(
                ['powershell', '-Command',
                 f'Get-PnpDevice -Class Image | Where-Object {{ $_.FriendlyName -like "*camera*" }} | Select-Object -First 1 -ExpandProperty FriendlyName'],
                capture_output=True, text=True, timeout=2
            )
            if result.stdout.strip():
                return result.stdout.strip()
        except:
            pass
    if camera_id == 0:
        return "Built-in Camera"
    elif camera_id == 1:
        return "External Camera / DroidCam"
    else:
        return f"Camera {camera_id}"

def init_camera(camera_id):
    try:
        if platform.system() == "Windows":
            cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(camera_id, cv2.CAP_MSMF)
        else:
            cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        return cap
    except Exception:
        return None

# ========== Генератор видеопотока ==========
frame_generator = None

def generate_frames():
    global current_prediction, current_confidence, fps_counter, last_fps_time, actual_fps, frame_counter, current_camera_id

    cap = None
    while True:
        try:
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                cap = init_camera(current_camera_id)
                if cap is None:
                    black = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.putText(black, f"Camera {current_camera_id} not available", (150, 220),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(black, "Check connection or select another camera", (100, 260),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    ret, buf = cv2.imencode('.jpg', black)
                    yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
                    time.sleep(0.1)
                    continue

            success, frame = cap.read()
            if not success:
                cap.release()
                cap = None
                continue

            if mirror_enabled:
                frame = cv2.flip(frame, 1)

            # Пропуск кадров (для повышения FPS)
            frame_counter += 1
            if frame_counter <= FRAME_SKIP:
                ret, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
                continue
            else:
                frame_counter = 0

            # Обработка через Holistic
            annotated_frame, features = tracker.process_frame(frame)

            # Передаём признаки в модель
            if features is not None:
                result = predictor.add_frame(features)
                if result is not None:
                    gesture, conf = result
                    with prediction_lock:
                        current_prediction = gesture
                        current_confidence = conf

            # Отображение на кадре (только предсказание, уверенность, FPS, ID камеры)
            cv2.putText(annotated_frame, f"Gesture: {current_prediction}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"Confidence: {current_confidence:.2f}", (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            cv2.putText(annotated_frame, f"FPS: {actual_fps}", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.putText(annotated_frame, f"Camera ID: {current_camera_id}", (10, 105),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 1)

            ret, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            frame_bytes = buffer.tobytes()

            # Подсчёт FPS
            fps_counter += 1
            if time.time() - last_fps_time >= 1.0:
                actual_fps = fps_counter
                fps_counter = 0
                last_fps_time = time.time()

            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        except Exception as e:
            print(f"Error in generate_frames: {e}")
            time.sleep(0.1)

def get_frame_generator():
    global frame_generator
    if frame_generator is None:
        frame_generator = generate_frames()
    return frame_generator

# ========== Flask routes ==========
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory('static', filename)

@app.route('/video_feed')
def video_feed():
    return Response(get_frame_generator(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/prediction')
def get_prediction():
    with prediction_lock:
        return jsonify({
            'gesture': current_prediction,
            'confidence': current_confidence,
            'fps': actual_fps
        })

@app.route('/api/cameras')
def get_cameras():
    cameras = get_available_cameras()
    return jsonify({
        'cameras': cameras,
        'current_camera': current_camera_id
    })

@app.route('/api/stats')
def get_stats():
    # Простая заглушка, чтобы интерфейс не падал
    return jsonify({
        'total_records': 0,
        'file_size': 0,
        'current_fps': actual_fps
    })

@app.route('/api/switch_camera', methods=['POST'])
def switch_camera():
    global current_camera_id, frame_generator
    data = request.json
    camera_id = data.get('camera_id', 0)
    if camera_id == current_camera_id:
        return jsonify({'success': True, 'message': 'Already selected'})
    test_cap = init_camera(camera_id)
    if test_cap is None:
        return jsonify({'success': False, 'message': f'Cannot open camera {camera_id}'}), 400
    test_cap.release()
    current_camera_id = camera_id
    frame_generator = None   # принудительно пересоздадим генератор с новой камерой
    return jsonify({'success': True, 'message': f'Switched to camera {camera_id}'})

if __name__ == '__main__':
    os.makedirs('models', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    os.makedirs('templates', exist_ok=True)

    if not os.path.exists('models/best_gesture_model.h5') or not os.path.exists('models/label_encoder.pkl'):
        print("⚠️ ВНИМАНИЕ: файлы модели не найдены в папке models/")
        print("Положите best_gesture_model.h5 и label_encoder.pkl в ./models/")
    else:
        print("✅ Модель и кодировщик загружены.")

    print("Starting server at http://localhost:5000")
    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)