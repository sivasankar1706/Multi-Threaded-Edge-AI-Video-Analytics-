import sys
import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QVBoxLayout, QWidget, QPushButton

# --- BACKGROUND THREAD FOR WEBCAM INGESTION ---
class VideoThread(QThread):
    # This signal will send the processed image frames to the main UI
    change_pixmap_signal = pyqtSignal(np.ndarray)

    def __init__(self):
        super().__init__()
        self._run_flag = True

    def run(self):
        # Initialize webcam (0 is usually the default built-in camera)
        cap = cv2.VideoCapture(0)
        
        while self._run_flag:
            ret, cv_img = cap.read()
            if ret:
                # For now, we just pass the raw frame. 
                # Later, our AI Object Detection inference will happen right here!
                self.change_pixmap_signal.emit(cv_img)
            else:
                print("Failed to grab frame. Is your webcam in use by another app?")
                break
                
        cap.release()

    def stop(self):
        """Sets run flag to False and waits for the thread to finish cleanly."""
        self._run_flag = False
        self.wait()


# --- MAIN DESKTOP WINDOW INTERFACE ---
class App(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Edge-AI Video Analytics Pipeline")
        self.setGeometry(100, 100, 800, 600)
        self.setStyleSheet("background-color: #1e1e1e; color: #ffffff;")

        # UI Setup
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout(self.central_widget)

        # Video Display Label
        self.image_label = QLabel(self)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setText("Click 'Start Camera' to initialize the pipeline.")
        self.image_label.setStyleSheet("border: 2px dashed #555; font-size: 16px;")
        self.layout.addWidget(self.image_label)

        # Control Button
        self.btn = QPushButton("Start Camera", self)
        self.btn.setStyleSheet("background-color: #007acc; padding: 10px; font-weight: bold; font-size: 14px;")
        self.btn.clicked.connect(self.toggle_camera)
        self.layout.addWidget(self.btn)

        # Thread Management
        self.thread = None

    def toggle_camera(self):
        if self.thread is None or not self.thread.isRunning():
            # Start the background pipeline thread
            self.thread = VideoThread()
            self.thread.change_pixmap_signal.connect(self.update_image)
            self.thread.start()
            self.btn.setText("Stop Camera")
            self.btn.setStyleSheet("background-color: #d9534f; padding: 10px; font-weight: bold;")
        else:
            # Stop the pipeline cleanly
            self.thread.stop()
            self.image_label.clear()
            self.image_label.setText("Camera Stopped.")
            self.image_label.setStyleSheet("border: 2px dashed #555; font-size: 16px;")
            self.btn.setText("Start Camera")
            self.btn.setStyleSheet("background-color: #007acc; padding: 10px; font-weight: bold;")

    def update_image(self, cv_img):
        """Updates the image_label with a new opencv image frame."""
        # Convert image from BGR (OpenCV default) to RGB
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        
        # Convert OpenCV image format to PyQt-compatible QImage
        qt_img = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        
        # Scale to fit window while keeping aspect ratio
        scaled_pixmap = QPixmap.fromImage(qt_img).scaled(
            self.image_label.width(), self.image_label.height(), Qt.KeepAspectRatio
        )
        self.image_label.setPixmap(scaled_pixmap)

    def closeEvent(self, event):
        """Ensure threads shut down if the user closes the window."""
        if self.thread and self.thread.isRunning():
            self.thread.stop()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    a = App()
    a.show()
    sys.exit(app.exec_())