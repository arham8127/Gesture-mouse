import cv2
import pyautogui
import numpy as np
import threading
import time
import math

import mediapipe as mp

pyautogui.FAILSAFE = False
screen_w, screen_h = pyautogui.size()

# ---------------- THREAD CAMERA ---------------- #

class CameraThread:
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
        self.cap.set(cv2.CAP_PROP_FPS, 60)
        self.ret, self.frame = self.cap.read()
        self.running = True
        threading.Thread(target=self.update, daemon=True).start()

    def update(self):
        while self.running:
            self.ret, self.frame = self.cap.read()

    def read(self):
        return self.ret, self.frame

    def release(self):
        self.running = False
        self.cap.release()

# ---------------- MEDIAPIPE HANDS (FAST MODE) ---------------- #

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# ---------------- KALMAN FILTER ---------------- #

kalman = cv2.KalmanFilter(4, 2)
kalman.measurementMatrix = np.array([[1, 0, 0, 0],
                                     [0, 1, 0, 0]], np.float32)

kalman.transitionMatrix = np.array([[1, 0, 1, 0],
                                    [0, 1, 0, 1],
                                    [0, 0, 1, 0],
                                    [0, 0, 0, 1]], np.float32)

kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 0.05

click_cooldown = 0
last_move = 0
frame_count = 0

camera = CameraThread()

# ---------------- MAIN LOOP ---------------- #

while True:
    start_time = time.time()
    frame_count += 1

    ret, frame = camera.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Process only every 2nd frame (FPS boost)
    results = None
    if frame_count % 2 == 0:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

    if results and results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]

        index = hand_landmarks.landmark[8]
        thumb = hand_landmarks.landmark[4]

        index_x = int(index.x * w)
        index_y = int(index.y * h)
        thumb_x = int(thumb.x * w)
        thumb_y = int(thumb.y * h)

        # Map to screen (full range)
        screen_x = np.interp(index_x, (0, w), (0, screen_w))
        screen_y = np.interp(index_y, (0, h), (0, screen_h))

        measurement = np.array([[np.float32(screen_x)],
                                [np.float32(screen_y)]])

        kalman.correct(measurement)
        prediction = kalman.predict()

        smooth_x = int(prediction[0])
        smooth_y = int(prediction[1])

        # Throttle mouse movement (less CPU load)
        if time.time() - last_move > 0.01:
            pyautogui.moveTo(smooth_x, smooth_y)
            last_move = time.time()

        # Pinch click
        distance = math.hypot(thumb_x - index_x, thumb_y - index_y)
        if distance < 28 and time.time() - click_cooldown > 0.6:
            pyautogui.click()
            click_cooldown = time.time()

    # FPS display
    diff = time.time() - start_time
    fps = 1 / diff if diff > 0 else 0

    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 255, 0), 2)

    cv2.imshow("Hand Mouse Control (Ultra Fast)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()