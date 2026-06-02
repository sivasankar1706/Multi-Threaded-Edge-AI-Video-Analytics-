import tkinter as tk
from tkinter import ttk
import cv2
from PIL import Image, ImageTk
import threading
import time
import sqlite3
from datetime import datetime
from ultralytics import YOLO

# Import Matplotlib to draw the real-time analytics dashboard chart
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

class VisionEdgeApp:
    def __init__(self, window):
        self.window = window
        self.window.title("VisionEdge: Edge-AI Video Analytics Pipeline")
        self.window.geometry("1100x700") # Made wider to fit analytics split screen
        self.window.configure(bg="#121212")

        self.init_database()
        self.model = YOLO("yolov8n.pt")
        self.is_running = False
        self.cap = None

        # --- UI LAYOUT DESIGN ---
        # 1. Telemetry Top Bar
        self.telemetry_label = tk.Label(
            window, text="Pipeline Telemetry | FPS: 0.00 | Live Objects: 0", 
            font=("Arial", 12, "bold"), bg="#1e1e1e", fg="#00ffcc", anchor="w", padx=10, pady=8
        )
        self.telemetry_label.pack(fill="x", padx=10, pady=5)

        # 2. Main Horizontal Content Splitter
        self.content_frame = tk.Frame(window, bg="#121212")
        self.content_frame.pack(expand=True, fill="both", padx=10, pady=5)

        # Left Column: Video Feed
        self.left_frame = tk.Frame(self.content_frame, bg="#121212")
        self.left_frame.pack(side="left", expand=True, fill="both")
        
        self.video_label = tk.Label(self.left_frame, text="Pipeline Offline.", bg="#1a1a1a", fg="#ffffff", font=("Arial", 14))
        self.video_label.pack(expand=True, fill="both", pady=5)

        # Right Column: Live Analytical Chart Panel
        self.right_frame = tk.Frame(self.content_frame, bg="#1e1e1e", width=400)
        self.right_frame.pack(side="right", fill="both", padx=(10, 0), pady=5)
        
        self.chart_title = tk.Label(self.right_frame, text="Historical Detection Analytics", font=("Arial", 11, "bold"), bg="#1e1e1e", fg="#ffffff")
        self.chart_title.pack(pady=5)

        # Create Matplotlib Figure
        self.fig = Figure(figsize=(4, 4), dpi=100, facecolor="#1e1e1e")
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor("#1e1e1e")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.right_frame)
        self.canvas.get_tk_widget().pack(expand=True, fill="both", padx=5, pady=5)
        
        # Draw initial blank data chart
        self.refresh_analytics_chart()

        # 3. Bottom Control Action Button
        self.btn = tk.Button(
            window, text="Initialize System Pipeline", command=self.toggle_pipeline, 
            font=("Arial", 12, "bold"), bg="#007acc", fg="white", activebackground="#005999", activeforeground="white", bd=0, pady=10
        )
        self.btn.pack(fill="x", padx=10, pady=10)

        self.window.protocol("WM_DELETE_WINDOW", self.on_close)

    def init_database(self):
        conn = sqlite3.connect("analytics.db")
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS detection_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                object_label TEXT NOT NULL,
                confidence REAL NOT NULL
            )
        ''')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_timestamp ON detection_logs(timestamp)')
        conn.commit()
        conn.close()

    def log_detections_to_db(self, detected_items):
        if not detected_items:
            return
        conn = sqlite3.connect("analytics.db")
        cursor = conn.cursor()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entries = [(timestamp, label, float(conf)) for label, conf in detected_items]
        cursor.executemany("INSERT INTO detection_logs (timestamp, object_label, confidence) VALUES (?, ?, ?)", log_entries)
        conn.commit()
        conn.close()

    def refresh_analytics_chart(self):
        """Queries database records, processes the metrics, and re-renders the chart dynamically."""
        try:
            conn = sqlite3.connect("analytics.db")
            cursor = conn.cursor()
            # Fetch the total counts of the top 5 most frequently spotted objects
            cursor.execute("SELECT object_label, COUNT(*) FROM detection_logs GROUP BY object_label ORDER BY COUNT(*) DESC LIMIT 5")
            data = cursor.fetchall()
            conn.close()

            # Separate categories and values
            labels = [row[0] for row in data] if data else ["None"]
            counts = [row[1] for row in data] if data else [0]

            # Re-draw the Matplotlib graph lines safely
            self.ax.clear()
            bars = self.ax.barh(labels, counts, color="#00ffcc")
            self.ax.invert_yaxis()  # Put highest count at the top
            
            # Styling adjustments for Dark Mode UI theme integration
            self.ax.set_facecolor("#1e1e1e")
            self.ax.tick_params(colors="white", labelsize=9)
            self.ax.spines['bottom'].set_color('#555555')
            self.ax.spines['top'].set_visible(False)
            self.ax.spines['right'].set_visible(False)
            self.ax.spines['left'].set_color('#555555')
            
            self.fig.tight_layout()
            self.canvas.draw()
        except Exception as e:
            print(f"Chart Render Error: {e}")

    def toggle_pipeline(self):
        if not self.is_running:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                self.telemetry_label.config(text="Error: Could not link webcam hardware.", fg="#ff3333")
                return

            self.is_running = True
            self.btn.config(text="Terminate Pipeline Loop", bg="#cc3333")
            
            self.thread = threading.Thread(target=self.video_loop, daemon=True)
            self.thread.start()
        else:
            self.stop_pipeline()

    def video_loop(self):
        last_chart_update = time.time()
        
        while self.is_running:
            start_time = time.time()
            ret, frame = self.cap.read()
            
            if ret:
                results = self.model(frame, stream=True, verbose=False)
                object_count = 0
                detected_items = []
                
                for r in results:
                    boxes = r.boxes
                    object_count += len(boxes)
                    frame = r.plot()
                    
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        label = self.model.names[cls_id]
                        confidence = float(box.conf[0])
                        detected_items.append((label, confidence))
                
                if detected_items:
                    self.log_detections_to_db(detected_items)
                
                fps = 1.0 / (time.time() - start_time) if (time.time() - start_time) > 0 else 0.0

                # Refresh the visual graph panel asynchronously every 2 seconds to optimize performance
                if time.time() - last_chart_update > 2.0:
                    self.window.after(0, self.refresh_analytics_chart)
                    last_chart_update = time.time()

                # Conversion to Tkinter photo matrix maps
                cv2_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(cv2_img)
                w = max(self.video_label.winfo_width(), 100)
                h = max(self.video_label.winfo_height(), 100)
                pil_img.thumbnail((w, h), Image.Resampling.LANCZOS)
                
                img_tk = ImageTk.PhotoImage(image=pil_img)
                self.window.after(0, self.update_ui, img_tk, fps, object_count)
            else:
                break
        
        self.cap.release()

    def update_ui(self, img_tk, fps, count):
        if self.is_running:
            self.video_label.config(image=img_tk, text="")
            self.video_label.image = img_tk  
            self.telemetry_label.config(text=f"Pipeline Telemetry | FPS: {fps:.2f} | Live Objects Tracked: {count}", fg="#00ffcc")

    def stop_pipeline(self):
        self.is_running = False
        if self.cap:
            self.cap.release()
        self.video_label.config(image="", text="Pipeline Offline.")
        self.telemetry_label.config(text="Pipeline Telemetry | FPS: 0.00 | Objects: 0", fg="#00ffcc")
        self.btn.config(text="Initialize System Pipeline", bg="#007acc")
        # Ensure graph shows a final accurate tally upon loop termination
        self.refresh_analytics_chart()

    def on_close(self):
        self.stop_pipeline()
        self.window.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = VisionEdgeApp(root)
    root.mainloop()