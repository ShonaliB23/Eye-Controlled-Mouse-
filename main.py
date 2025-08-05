import sys
import cv2
import mediapipe as mp
import pyautogui
import time
import datetime
from pynput.mouse import Controller, Button
from PyQt5.QtWidgets import (
    QApplication, QLabel, QVBoxLayout, QHBoxLayout, QWidget,
    QPushButton, QSlider, QGroupBox, QGridLayout)
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QImage, QPixmap, QFont

class EyeControlledMouseApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Eye Controlled Mouse")
        self.setGeometry(200, 100, 880, 700)

        # --- Camera & face mesh ---
        self.camera = cv2.VideoCapture(0)
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True)
        self.screen_w, self.screen_h = pyautogui.size()
        self.mouse = Controller()

        # --- State ---
        self.right_clicked = False
        self.left_clicked = False
        self.screenshot_taken = False
        self.blink_start = None
        self.dwell_time = 0
        self.last_pos = (0, 0)

        # --- Thresholds & Sensitivity ---
        self.LEFT_WINK_THRESHOLD = 0.012
        self.RIGHT_WINK_THRESHOLD = 0.012
        self.BOTH_EYES_CLOSED = 0.008
        self.VIRTUAL_W = 2.0
        self.VIRTUAL_H = 2.0
        self.DWELL_TIME_LIMIT = 30

        # --- UI Widgets ---
        self.video_label = QLabel()
        self.video_label.setFixedSize(700, 520)
        self.video_label.setStyleSheet("border: 2px solid #444; background: #222;")

        self.feedback_label = QLabel("Status: Ready")
        self.feedback_label.setFont(QFont('Arial', 16))
        self.feedback_label.setStyleSheet("color: #228C22; padding: 8px; background: #F3F3F3; border-radius: 6px;")

        # Controls for thresholds
        self.controls_group = QGroupBox("Detection Sensitivity")
        self.left_wink_slider = QSlider(Qt.Horizontal)
        self.left_wink_slider.setMinimum(4)
        self.left_wink_slider.setMaximum(30)
        self.left_wink_slider.setValue(int(self.LEFT_WINK_THRESHOLD * 1000))
        self.left_wink_slider.valueChanged.connect(self.update_thresholds)
        self.right_wink_slider = QSlider(Qt.Horizontal)
        self.right_wink_slider.setMinimum(4)
        self.right_wink_slider.setMaximum(30)
        self.right_wink_slider.setValue(int(self.RIGHT_WINK_THRESHOLD * 1000))
        self.right_wink_slider.valueChanged.connect(self.update_thresholds)
        self.both_eyes_slider = QSlider(Qt.Horizontal)
        self.both_eyes_slider.setMinimum(2)
        self.both_eyes_slider.setMaximum(15)
        self.both_eyes_slider.setValue(int(self.BOTH_EYES_CLOSED * 1000))
        self.both_eyes_slider.valueChanged.connect(self.update_thresholds)

        controls_layout = QGridLayout()
        controls_layout.addWidget(QLabel("Left Wink"), 0, 0)
        controls_layout.addWidget(self.left_wink_slider, 0, 1)
        controls_layout.addWidget(QLabel("Right Wink"), 1, 0)
        controls_layout.addWidget(self.right_wink_slider, 1, 1)
        controls_layout.addWidget(QLabel("Eyes Closed"), 2, 0)
        controls_layout.addWidget(self.both_eyes_slider, 2, 1)
        self.controls_group.setLayout(controls_layout)

        top_layout = QVBoxLayout()
        top_layout.addWidget(self.video_label, alignment=Qt.AlignCenter)
        top_layout.addWidget(self.feedback_label, alignment=Qt.AlignCenter)
        top_layout.addWidget(self.controls_group)
        self.setLayout(top_layout)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.process_frame)
        self.timer.start(30)

    def update_thresholds(self):
        self.LEFT_WINK_THRESHOLD = self.left_wink_slider.value() / 1000
        self.RIGHT_WINK_THRESHOLD = self.right_wink_slider.value() / 1000
        self.BOTH_EYES_CLOSED = self.both_eyes_slider.value() / 1000
        self.feedback_label.setText(
            f"Thresholds: L {self.LEFT_WINK_THRESHOLD:.3f} | R {self.RIGHT_WINK_THRESHOLD:.3f} | C {self.BOTH_EYES_CLOSED:.3f}")

    def process_frame(self):
        ret, frame = self.camera.read()
        if not ret:
            return
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        frame_h, frame_w, _ = frame.shape

        display_status = None

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            # Cursor landmark (right iris)
            eye_landmark = landmarks[475]
            x = int(eye_landmark.x * frame_w)
            y = int(eye_landmark.y * frame_h)
            cv2.circle(frame, (x, y), 6, (0, 255, 220), cv2.FILLED)
            # Virtual screen mapping
            norm_x = eye_landmark.x * self.VIRTUAL_W - (self.VIRTUAL_W - 1) / 2
            norm_y = eye_landmark.y * self.VIRTUAL_H - (self.VIRTUAL_H - 1) / 2
            screen_x = int(min(max(norm_x, 0), 1) * self.screen_w)
            screen_y = int(min(max(norm_y, 0), 1) * self.screen_h)
            pyautogui.moveTo(screen_x, screen_y)
            # Dwell Click
            if abs(screen_x - self.last_pos[0]) < 20 and abs(screen_y - self.last_pos[1]) < 20:
                self.dwell_time += 1
                if self.dwell_time > self.DWELL_TIME_LIMIT:
                    self.mouse.click(Button.left, 1)
                    display_status = "🖱️ Dwell Click"
                    self.dwell_time = 0
            else:
                self.dwell_time = 0
            self.last_pos = (screen_x, screen_y)

            # ----------- Blink Detection -------------
            left_eye = [landmarks[145], landmarks[159]]
            right_eye = [landmarks[374], landmarks[386]]
            left_openness = left_eye[0].y - left_eye[1].y
            right_openness = right_eye[0].y - right_eye[1].y

            # -- Left Wink = Left Click --
            if left_openness < self.LEFT_WINK_THRESHOLD and right_openness > self.RIGHT_WINK_THRESHOLD:
                if not self.left_clicked:
                    self.mouse.click(Button.left, 1)
                    display_status = "👁️ Left Wink = Left Click"
                    self.left_clicked = True
                    time.sleep(0.5)
            else:
                self.left_clicked = False

            # -- Right Wink = Right Click --
            if right_openness < self.RIGHT_WINK_THRESHOLD and left_openness > self.LEFT_WINK_THRESHOLD:
                if not self.right_clicked:
                    self.mouse.click(Button.right, 1)
                    display_status = "👁️ Right Wink = Right Click"
                    self.right_clicked = True
                    time.sleep(0.5)
            else:
                self.right_clicked = False

            # -- Both Eyes Closed = Screenshot --
            if left_openness < self.BOTH_EYES_CLOSED and right_openness < self.BOTH_EYES_CLOSED:
                if self.blink_start is None:
                    self.blink_start = time.time()
                elif time.time() - self.blink_start > 1.2 and not self.screenshot_taken:
                    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
                    filename = f"screenshot_{timestamp}.png"
                    try:
                        pyautogui.screenshot().save(filename)
                        display_status = f"📸 Screenshot saved: {filename}"
                    except:
                        from PIL import ImageGrab
                        ImageGrab.grab().save(filename)
                        display_status = f"📸 Screenshot (fallback): {filename}"
                    self.screenshot_taken = True
                    time.sleep(1)
            else:
                self.blink_start = None
                self.screenshot_taken = False

            # Scroll zones
            scroll_zone = 0.15
            if norm_y < scroll_zone:
                pyautogui.scroll(30)
                display_status = "⬆️ Scrolling Up"
            elif norm_y > (1 - scroll_zone):
                pyautogui.scroll(-30)
                display_status = "⬇️ Scrolling Down"

        # Show frame in QLabel
        rgb_frame_display = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame_display.shape
        bytes_per_line = ch * w
        qt_img = QImage(rgb_frame_display.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(qt_img))
        if display_status:
            self.feedback_label.setText(display_status)

    def closeEvent(self, event):
        self.camera.release()
        super().closeEvent(event)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = EyeControlledMouseApp()
    window.show()
    sys.exit(app.exec_())
