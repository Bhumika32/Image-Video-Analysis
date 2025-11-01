import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PyQt5.QtWidgets import QApplication, QLabel, QPushButton, QVBoxLayout, QWidget, QFileDialog
from PyQt5.QtGui import QPixmap, QFont
from PyQt5.QtCore import Qt
from deepface import DeepFace
from collections import defaultdict

class FaceSenceApp(QWidget):
    def __init__(self):
        super().__init__()
        self.initUI()

    def initUI(self):
        self.setWindowTitle("FaceSence - Emotion Detection")
        self.setGeometry(200, 100, 800, 600)

        layout = QVBoxLayout()

        self.logo_label = QLabel(self)
        self.logo_label.setPixmap(QPixmap("logo.jpg").scaled(300, 300, Qt.KeepAspectRatio))
        self.logo_label.setAlignment(Qt.AlignCenter)
        self.logo_label.mousePressEvent = self.show_options
        layout.addWidget(self.logo_label)

        self.button_layout = QVBoxLayout()

        self.live_button = QPushButton("Live Detection")
        self.live_button.setStyleSheet("background-color: red; color: white; font-size: 16px; padding: 10px;")
        self.live_button.clicked.connect(self.live_detection)

        self.image_button = QPushButton("Image Detection")
        self.image_button.setStyleSheet("background-color: blue; color: white; font-size: 16px; padding: 10px;")
        self.image_button.clicked.connect(self.browse_image)

        self.video_button = QPushButton("Video Detection")
        self.video_button.setStyleSheet("background-color: green; color: white; font-size: 16px; padding: 10px;")
        self.video_button.clicked.connect(self.browse_video)

        self.button_layout.addWidget(self.live_button)
        self.button_layout.addWidget(self.image_button)
        self.button_layout.addWidget(self.video_button)

        self.live_button.hide()
        self.image_button.hide()
        self.video_button.hide()

        layout.addLayout(self.button_layout)

        self.image_label = QLabel(self)
        self.image_label.setFixedSize(400, 400)
        layout.addWidget(self.image_label)

        self.result_label = QLabel("Emotion results will appear here", self)
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setFont(QFont("Arial", 12, QFont.Bold))
        self.result_label.setStyleSheet("color: darkgreen;")
        layout.addWidget(self.result_label)

        self.overall_ratio_label = QLabel("Overall Emotion Ratio:", self)
        self.overall_ratio_label.setAlignment(Qt.AlignCenter)
        self.overall_ratio_label.setFont(QFont("Arial", 12, QFont.Bold))
        self.overall_ratio_label.setStyleSheet("color: darkblue;")
        layout.addWidget(self.overall_ratio_label)

        self.setLayout(layout)

    def show_options(self, event):
        self.live_button.show()
        self.image_button.show()
        self.video_button.show()

    def browse_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select an Image", "", "Image Files (*.png *.jpg *.jpeg)")
        if file_path:
            self.display_image(file_path)
            self.analyze_image(file_path)

    def browse_video(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select a Video", "", "Video Files (*.mp4 *.avi *.mov)")
        if file_path:
            self.analyze_video(file_path)

    def display_image(self, file_path):
        pixmap = QPixmap(file_path).scaled(400, 400, Qt.KeepAspectRatio)
        self.image_label.setPixmap(pixmap)

    def analyze_image(self, file_path):
        try:
            image = cv2.imread(file_path)
            analysis = DeepFace.analyze(image, actions=['emotion'], enforce_detection=False)
            emotion = analysis[0]['dominant_emotion']
            self.result_label.setText(f"Emotion: {emotion}")
        except:
            self.result_label.setText("Error analyzing image.")

    def analyze_video(self, file_path):
        cap = cv2.VideoCapture(file_path)
        emotion_data = []
        emotion_counts = defaultdict(int)
        frame_rate = cap.get(cv2.CAP_PROP_FPS)
        frame_count = 0
        total_frames = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            try:
                timestamp = frame_count / frame_rate
                analysis = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
                emotion = analysis[0]['dominant_emotion']
                emotion_data.append((timestamp, emotion))
                emotion_counts[emotion] += 1
                total_frames += 1
                frame_count += 1
            except:
                pass

        cap.release()

        if emotion_data:
            self.display_emotion_timeline(emotion_data)
            self.display_emotion_ratio(emotion_counts, total_frames)
        else:
            self.result_label.setText("No faces detected in video.")

    def display_emotion_timeline(self, emotion_data):
        timestamps = [data[0] for data in emotion_data]
        emotions = [data[1] for data in emotion_data]

        unique_emotions = list(set(emotions))
        emotion_colors = {e: plt.cm.get_cmap('tab10')(i) for i, e in enumerate(unique_emotions)}

        plt.figure(figsize=(10, 5))
        plt.scatter(timestamps, emotions, c=[emotion_colors[e] for e in emotions], label=unique_emotions, alpha=0.7)
        plt.xlabel("Time (seconds)")
        plt.ylabel("Detected Emotion")
        plt.title("Emotion Changes Over Time")
        plt.xticks(rotation=45)
        plt.grid()
        plt.show()

    def display_emotion_ratio(self, emotion_counts, total_frames):
        if total_frames == 0:
            return

        emotion_percentages = {emotion: (count / total_frames) * 100 for emotion, count in emotion_counts.items()}
        emotion_text = "Overall Emotion Ratio:\n" + "\n".join([f"{emotion}: {round(percent, 2)}%" for emotion, percent in emotion_percentages.items()])
        self.overall_ratio_label.setText(emotion_text)

    def live_detection(self):
        cap = cv2.VideoCapture(0)
        emotion_counts = defaultdict(int)
        total_frames = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            try:
                analysis = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
                emotion = analysis[0]['dominant_emotion']
                emotion_counts[emotion] += 1
                total_frames += 1
                emotion_ratios = {key: round((value / total_frames) * 100, 2) for key, value in emotion_counts.items()}

                height, width, _ = frame.shape
                text_color = (0, 100, 0)

                cv2.putText(frame, f'Emotion: {emotion}', (width - 250, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, text_color, 2, cv2.LINE_AA)

                y_offset = height - 150
                for key, value in emotion_ratios.items():
                    cv2.putText(frame, f'{key}: {value}%', (width - 200, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2, cv2.LINE_AA)
                    y_offset += 30

            except:
                print("No face detected")

            cv2.imshow("FaceSence - Live Emotion Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = FaceSenceApp()
    window.show()
    sys.exit(app.exec_())
