"""
Project-GUI.py — Tkinter GUI with TWO VIDEO WINDOWS side-by-side

LEFT  = traffic light live feed
RIGHT = traffic (vehicles + helmet + plate + pedestrians)

Red-light → crossing ROI = violation
"""

import os
import time
import platform
import subprocess
import threading
from tkinter import *
from tkinter import filedialog, ttk, messagebox
from PIL import Image, ImageTk
import cv2
import object_detection as od
import numpy as np
import pandas as pd

# optional sound
try:
    import simpleaudio as sa
    def beep():
        fs = 44100
        t = np.linspace(0, 0.12, int(44100 * 0.12), False)
        tone = np.sin(2 * np.pi * 880 * t) * 0.3
        audio = (tone * (2**15 - 1)).astype(np.int16)
        sa.play_buffer(audio, 1, 2, 44100)
except:
    def beep():
        pass

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "output")
DETECT_DIR = os.path.join(BASE, "Detected")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(DETECT_DIR, exist_ok=True)

EXCEL_LOG = os.path.join(OUT_DIR, "violations.xlsx")

class TrafficGUI:
    def __init__(self, root):
        self.root = root
        # apply modern style settings
        try:
            self.setup_style()
        except Exception:
            pass
        self.root.title("Traffic Violation Detection")
        self.root.geometry("1500x800")
        self.root.resizable(True, True)

        # video states
        self.video_path = None
        self.light_video_path = None
        self.cap = None
        self.light_cap = None
        self.writer = None

        self.running = False
        self.running_light = False
        self.frame_idx = 0
        self.light_frame_idx = 0

        # Threading locks
        self.light_lock = threading.Lock()
        self.traffic_lock = threading.Lock()

        # ROI line (stored in REAL video coordinates)
        self.roi_line = []
        self.drawing_roi = False
        self.violation_side = StringVar(value="below")  # "above" or "below"

        # Vehicle crossing tracking
        self.vehicle_crossing_state = {}  # track_id -> {"safe_seen":bool,"violation_seen":bool,"last_frame":int}

        # FPS
        self.last_time = 0
        self.fps = 0

        # light state from light window
        self.latest_light = {"state":"unknown", "confidence":0.0, "ts":None}

        # Track violations to avoid duplicates
        self.violation_tracker = {}

        # UI settings
        self.auto_save = BooleanVar(value=True)
        self.audio_alert = BooleanVar(value=True)
        self.light_offset = DoubleVar(value=0.0)
        # Helmet tuning controls (defaults read from object_detection)
        try:
            self.helmet_check_interval = IntVar(value=getattr(od, 'HELMET_CHECK_INTERVAL', 5))
            self.no_helmet_frames = IntVar(value=getattr(od, 'NO_HELMET_CONSEC_FRAMES', 2))
        except Exception:
            self.helmet_check_interval = IntVar(value=5)
            self.no_helmet_frames = IntVar(value=2)
        self.aggressive_helmet = BooleanVar(value=False)
        try:
            self.helmet_neg_thresh = DoubleVar(value=float(getattr(od, 'HELMET_NEG_THRESH', 0.4)))
        except Exception:
            self.helmet_neg_thresh = DoubleVar(value=0.4)

        self.log_columns = ["timestamp","frame","type","track_id","label","riders","plate","plate_crop","saved_image"]
        self.log_df = pd.DataFrame(columns=self.log_columns)

        # Real video dims (set on upload/start)
        self.traffic_w = None
        self.traffic_h = None

        self.build_ui()

    # ------------------------------------------------------------------
    def setup_style(self):
        """Configure ttk styles and common UI colors/fonts for a modern look."""
        self.ui_font_family = "Segoe UI" if os.name == 'nt' else "Arial"
        self.header_bg = "#0b3d91"
        self.header_fg = "#ffffff"
        self.header_sub_fg = "#d7e4ff"
        self.root_bg = "#f6f8fb"
        self.text_fg = "#222222"

        try:
            style = ttk.Style()
            # prefer clam for consistent look
            try:
                style.theme_use('clam')
            except Exception:
                pass
            style.configure('TButton', padding=6, font=(self.ui_font_family, 10))
            style.configure('Accent.TButton', background='#1f6feb', foreground='white', font=(self.ui_font_family, 10, 'bold'))
            style.map('Accent.TButton', background=[('active', '#1257c8')])
            style.configure('Danger.TButton', background='#d9534f', foreground='white', font=(self.ui_font_family, 10, 'bold'))
            style.configure('TLabel', font=(self.ui_font_family, 10))
        except Exception:
            pass

    def build_ui(self):

        # TOP BAR --------------------------------------------------------
        top = Frame(self.root, bg="#0b3d91", height=60)
        top.pack(fill=X)

        header = Label(top, text="Traffic Violation Detection",
                   bg=getattr(self, 'header_bg', '#0b3d91'), fg=getattr(self, 'header_fg', 'white'),
                   font=(getattr(self, 'ui_font_family', 'Segoe UI'), 20, "bold"),
                   pady=12)
        header.pack(side=LEFT, padx=12)
        subt = Label(top, text="Real-time helmet & red-light monitoring",
                 bg=getattr(self, 'header_bg', '#0b3d91'), fg=getattr(self, 'header_sub_fg', '#d7e4ff'),
                 font=(getattr(self, 'ui_font_family', 'Segoe UI'), 10))
        subt.pack(side=RIGHT, padx=12)

        # CONTROLS --------------------------------------------------------
        ctrl = Frame(self.root, pady=6)
        ctrl.pack(fill=X)

        ttk.Button(ctrl, text="Upload Traffic Video", command=self.upload_traffic).grid(row=0,column=0,padx=10)
        ttk.Button(ctrl, text="Upload Light Video", command=self.upload_light).grid(row=0,column=1,padx=10)

        self.btn_roi = ttk.Button(ctrl, text="Draw ROI", command=self.toggle_roi)
        self.btn_roi.grid(row=0,column=2,padx=10)

        self.btn_start_traffic = ttk.Button(ctrl, text="Start Traffic", state="disabled", command=self.start_traffic)
        self.btn_start_traffic.grid(row=0,column=3,padx=10)

        self.btn_start_light = ttk.Button(ctrl, text="Start Light", state="disabled", command=self.start_light)
        self.btn_start_light.grid(row=0,column=4,padx=10)

        self.btn_start_both = ttk.Button(ctrl, text="Start Both", state="disabled", command=self.start_both)
        self.btn_start_both.grid(row=0,column=5,padx=10)

        self.btn_stop = ttk.Button(ctrl, text="STOP", command=self.stop_all, state="disabled")
        self.btn_stop.grid(row=0,column=6,padx=10)

        # FPS + frame
        self.lbl_fps = Label(ctrl, text="FPS: 0.00")
        self.lbl_fps.grid(row=0,column=7,padx=10)
        self.lbl_fno = Label(ctrl, text="Frame: 0")
        self.lbl_fno.grid(row=0,column=8,padx=10)

        Checkbutton(ctrl, text="Auto Save", variable=self.auto_save).grid(row=1,column=0,padx=5)
        Checkbutton(ctrl, text="Sound Alert", variable=self.audio_alert).grid(row=1,column=1,padx=5)

        Label(ctrl, text="Light Offset (s):").grid(row=1,column=2,padx=5,sticky="e")
        Entry(ctrl, textvariable=self.light_offset, width=7).grid(row=1,column=3)

        # Violation side selection
        Label(ctrl, text="Violation Side:").grid(row=1,column=4,padx=5,sticky="e")
        side_frame = Frame(ctrl)
        side_frame.grid(row=1,column=5,padx=5)
        Radiobutton(side_frame, text="Above Line", variable=self.violation_side, value="above").pack(side=LEFT)
        Radiobutton(side_frame, text="Below Line", variable=self.violation_side, value="below").pack(side=LEFT)

        # Helmet tuning controls (inline)
        Label(ctrl, text="Helmet Check Interval:").grid(row=0, column=9, padx=6, sticky="e")
        sp1 = Spinbox(ctrl, from_=1, to=30, width=5, textvariable=self.helmet_check_interval, command=self._on_helmet_params_change)
        sp1.grid(row=0, column=10)
        Label(ctrl, text="No-Helmet Frames:").grid(row=1, column=9, padx=6, sticky="e")
        sp2 = Spinbox(ctrl, from_=1, to=5, width=5, textvariable=self.no_helmet_frames, command=self._on_helmet_params_change)
        sp2.grid(row=1, column=10)
        Label(ctrl, text="Helmet Neg Thresh:").grid(row=0, column=12, padx=6, sticky="e")
        st = Spinbox(ctrl, from_=0.1, to=0.9, increment=0.05, width=6, textvariable=self.helmet_neg_thresh, command=self._on_helmet_params_change)
        st.grid(row=0, column=13)
        Checkbutton(ctrl, text="Aggressive Helmet Detection", variable=self.aggressive_helmet, command=self._on_aggressive_toggle).grid(row=0, column=11, rowspan=2, padx=8)

        # MAIN AREA — TWO VIDEO WINDOWS ---------------------------------
        main = Frame(self.root)
        main.pack(fill=BOTH, expand=True, pady=10)

        # LEFT = traffic light (small)
        self.canvas_light = Canvas(main, width=500, height=350, bg="black")
        self.canvas_light.pack(side=LEFT, padx=10)

        # RIGHT = traffic (large)
        self.canvas_traffic = Canvas(main, width=900, height=550, bg="black")
        self.canvas_traffic.pack(side=RIGHT, padx=10)

        self.canvas_traffic.bind("<Button-1>", self.on_roi_click)

        # RIGHT PANEL (logs, status) -------------------------------------
        side = Frame(self.root, width=350)
        side.pack(side=RIGHT, fill=Y, padx=10)

        Label(side, text="Status", font=("Segoe UI",14,"bold")).pack(anchor="w")
        self.status_txt = StringVar(value="Idle")
        Label(side, textvariable=self.status_txt, wraplength=300, justify=LEFT).pack(anchor="w")

        Label(side, text="\nViolations Log", font=("Segoe UI",14,"bold")).pack(anchor="w")

        self.tree = ttk.Treeview(side, columns=self.log_columns, show="headings", height=12)
        for col in self.log_columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=110)
        self.tree.pack(fill=BOTH, expand=True)

        ttk.Button(side, text="Export Excel", command=self.export_log).pack(fill=X,pady=4)
        ttk.Button(side, text="Open Folder", command=self.open_folder).pack(fill=X,pady=4)
        ttk.Button(side, text="Clear Log", command=self.clear_log).pack(fill=X,pady=4)

    # ------------------------------------------------------------------
    # VIDEO UPLOAD
    def upload_traffic(self):
        p = filedialog.askopenfilename(filetypes=[("Video Files","*.mp4 *.avi *.mov")])
        if not p: return
        self.video_path = p
        # read video dims now so ROI mapping is correct
        cap = cv2.VideoCapture(p)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.traffic_w = w
            self.traffic_h = h
        cap.release()

        self.btn_start_traffic.config(state="normal")
        if self.light_video_path:
            self.btn_start_both.config(state="normal")
        self.status_txt.set("Traffic video loaded")
        self._preview(self.canvas_traffic, p, 900, 550)

    def upload_light(self):
        p = filedialog.askopenfilename(filetypes=[("Video Files","*.mp4 *.avi *.mov")])
        if not p: return
        self.light_video_path = p
        self.btn_start_light.config(state="normal")
        if self.video_path:
            self.btn_start_both.config(state="normal")
        self.status_txt.set("Light video loaded")
        self._preview(self.canvas_light, p, 500, 350)

    # ------------------------------------------------------------------
    def _preview(self, canvas, path, w, h):
        cap = cv2.VideoCapture(path)
        ret, frame = cap.read()
        cap.release()
        if ret:
            self._draw_on(canvas, frame, w, h)

    def _on_helmet_params_change(self):
        """Apply helmet tuning parameters to the detection module at runtime."""
        try:
            # ensure integers
            v = int(self.helmet_check_interval.get())
            n = int(self.no_helmet_frames.get())
            od.HELMET_CHECK_INTERVAL = max(1, v)
            od.NO_HELMET_CONSEC_FRAMES = max(1, n)
            # negative threshold
            try:
                neg = float(self.helmet_neg_thresh.get())
                od.HELMET_NEG_THRESH = float(neg)
            except Exception:
                pass
            self.status_txt.set(f"Helmet params: check_int={od.HELMET_CHECK_INTERVAL}, nohelm={od.NO_HELMET_CONSEC_FRAMES}")
        except Exception as e:
            try:
                self.status_txt.set(f"Failed to set helmet params: {e}")
            except Exception:
                pass

    def _on_aggressive_toggle(self):
        """Toggle an aggressive preset: lower confirmation and check interval for faster detection."""
        try:
            if self.aggressive_helmet.get():
                # aggressive: check more frequently and confirm on 1 frame
                self.helmet_check_interval.set(3)
                self.no_helmet_frames.set(1)
            else:
                # restore defaults from module (or sensible defaults)
                self.helmet_check_interval.set(getattr(od, 'HELMET_CHECK_INTERVAL', 5))
                self.no_helmet_frames.set(getattr(od, 'NO_HELMET_CONSEC_FRAMES', 2))
            self._on_helmet_params_change()
        except Exception as e:
            try:
                self.status_txt.set(f"Aggressive toggle failed: {e}")
            except Exception:
                pass

    # ------------------------------------------------------------------
    def toggle_roi(self):
        self.drawing_roi = not self.drawing_roi
        if self.drawing_roi:
            self.roi_line = []
            self.vehicle_crossing_state = {}  # Reset crossing state
            self.status_txt.set("Click two points on TRAFFIC window to draw ROI")
        else:
            self.status_txt.set("ROI disabled")

    # ------------------------------------------------------------------
    def on_roi_click(self, event):
        if not self.drawing_roi:
            return

        # Require real video dims to be set (avoid mismatched coordinate systems)
        if self.traffic_w is None or self.traffic_h is None:
            messagebox.showerror("Error", "Load traffic video first (Upload Traffic Video) before drawing ROI.")
            return

        # Canvas dimensions are fixed for display: 900x550 in UI
        canvas_w, canvas_h = 900, 550

        x_canvas, y_canvas = event.x, event.y

        # clamp click to canvas
        x_canvas = min(max(0, x_canvas), canvas_w - 1)
        y_canvas = min(max(0, y_canvas), canvas_h - 1)

        # convert canvas → real video coords
        real_x = int((x_canvas / canvas_w) * self.traffic_w)
        real_y = int((y_canvas / canvas_h) * self.traffic_h)

        self.roi_line.append((real_x, real_y))

        # draw point on canvas for feedback
        self.canvas_traffic.create_line(event.x - 5, event.y, event.x + 5, event.y, fill="red", width=2)
        self.canvas_traffic.create_line(event.x, event.y - 5, event.x, event.y + 5, fill="red", width=2)

        if len(self.roi_line) == 2:
            # draw ROI line on canvas (scale real coords back to canvas for visualization)
            def scale_x(x): return int((x / self.traffic_w) * canvas_w)
            def scale_y(y): return int((y / self.traffic_h) * canvas_h)

            x1 = scale_x(self.roi_line[0][0])
            y1 = scale_y(self.roi_line[0][1])
            x2 = scale_x(self.roi_line[1][0])
            y2 = scale_y(self.roi_line[1][1])

            self.canvas_traffic.create_line(x1, y1, x2, y2, fill="lime", width=3)

            # Add ROI label with direction
            side_text = "VIOLATION SIDE: " + self.violation_side.get().upper()
            self.canvas_traffic.create_text((x1 + x2) // 2, (y1 + y2) // 2 - 10,
                                           text=side_text, fill="lime", font=("Arial", 12, "bold"))

            self.drawing_roi = False
            self.status_txt.set(f"ROI set - Vehicles crossing to {self.violation_side.get()} side during RED light will be flagged")

    # ------------------------------------------------------------------
    def is_on_violation_side(self, x, y, roi_line):
        """
        Return True if (x,y) is on the selected violation side of the ROI line.
        Works reliably for horizontal, vertical, and tilted ROI lines.
        Coordinates x,y should be in same coordinate space as roi_line (REAL video coords).
        """
        if len(roi_line) != 2:
            return False

        (x1, y1), (x2, y2) = roi_line

        # Horizontal (most common)
        if abs(y2 - y1) < 10:
            roi_y = (y1 + y2) // 2
            if self.violation_side.get() == "above":
                return y < roi_y  # ABOVE the ROI
            else:
                return y > roi_y  # BELOW the ROI

        # Vertical lines
        if abs(x2 - x1) < 10:
            roi_x = (x1 + x2) // 2
            if self.violation_side.get() == "above":
                return x < roi_x
            else:
                return x > roi_x

        # GENERAL CASE: diagonal line → use cross product
        # cross product sign tells which side of the line the point lies on
        cp = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        if self.violation_side.get() == "above":
            return cp > 0
        else:
            return cp < 0

    # ------------------------------------------------------------------
    def check_crossing_detection(self, track_id, center_x, center_y, roi_line):
        """
        Detect if vehicle has crossed the ROI line from non-violation to violation side.
        Kept for compatibility but not used by main loop; retained for utility.
        """
        if len(roi_line) != 2:
            return False

        current_side = "violation" if self.is_on_violation_side(center_x, center_y, roi_line) else "safe"

        if track_id not in self.vehicle_crossing_state:
            # First time seeing this vehicle
            self.vehicle_crossing_state[track_id] = {
                "side": current_side,
                "last_frame": self.frame_idx
            }
            return False

        previous_state = self.vehicle_crossing_state[track_id]
        previous_side = previous_state["side"]

        # Update current state
        self.vehicle_crossing_state[track_id] = {
            "side": current_side,
            "last_frame": self.frame_idx
        }

        # Check if vehicle crossed from safe to violation side
        if previous_side == "safe" and current_side == "violation":
            return True

        return False

    # ------------------------------------------------------------------
    # DRAW TWO WINDOWS
    def _draw_on(self, canvas, frame, w, h):
        disp = cv2.resize(frame, (w, h))
        disp = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        img = ImageTk.PhotoImage(image=Image.fromarray(disp))

        canvas.imgtk = img
        canvas.create_image(0,0,image=img,anchor="nw")

    def draw_light_frame(self, frame):
        self._draw_on(self.canvas_light, frame, 500, 350)

    def draw_traffic_frame(self, frame):
        self._draw_on(self.canvas_traffic, frame, 900, 550)

    # ------------------------------------------------------------------
    # START PROCESSING
    def start_traffic(self):
        if not self.video_path:
            messagebox.showerror("Error", "Please upload a traffic video first.")
            return

        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Unable to open traffic video.")
            return

        # ensure traffic_w/h exist (override if needed)
        self.traffic_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.traffic_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = int(self.cap.get(cv2.CAP_PROP_FPS) or 25)
        out_file = os.path.join(OUT_DIR, f"traffic_{int(time.time())}.mp4")
        self.writer = cv2.VideoWriter(out_file, fourcc, fps, (self.traffic_w, self.traffic_h))

        self.running = True
        self.frame_idx = 0
        self.vehicle_crossing_state = {}  # Reset crossing state
        self.violation_tracker = {}  # Reset violation tracker
        self.btn_stop.config(state="normal")
        self.status_txt.set("Traffic analysis started")

        # Start traffic processing in separate thread
        traffic_thread = threading.Thread(target=self.process_traffic_thread, daemon=True)
        traffic_thread.start()

    def start_light(self):
        if not self.light_video_path:
            messagebox.showerror("Error", "Please upload a light video first.")
            return

        self.light_cap = cv2.VideoCapture(self.light_video_path)
        if not self.light_cap.isOpened():
            messagebox.showerror("Error", "Unable to open light video.")
            return

        self.running_light = True
        self.light_frame_idx = 0
        self.status_txt.set("Light analysis started")

        # Start light processing in separate thread
        light_thread = threading.Thread(target=self.process_light_thread, daemon=True)
        light_thread.start()

    def start_both(self):
        self.start_light()
        self.start_traffic()

    # ------------------------------------------------------------------
    # STOP
    def stop_all(self):
        self.running = False
        self.running_light = False
        if self.cap:
            self.cap.release()
            self.cap = None
        if self.light_cap:
            self.light_cap.release()
            self.light_cap = None
        if self.writer:
            self.writer.release()
            self.writer = None
        self.status_txt.set("Stopped all processing")

    # ------------------------------------------------------------------
    # LIGHT PROCESS LOOP - IN THREAD
    def process_light_thread(self):
        while self.running_light:
            ret, frame = self.light_cap.read()
            if not ret:
                # Loop video or stop
                self.light_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            self.light_frame_idx += 1

            annotated, info = od.analyze_traffic_light(frame, self.light_frame_idx)
            ts = self.light_cap.get(cv2.CAP_PROP_POS_MSEC)/1000.0
            info["ts"] = ts

            with self.light_lock:
                self.latest_light = info

            # Schedule GUI update in main thread
            self.root.after(0, lambda: self.draw_light_frame(annotated))

            time.sleep(0.03)  # ~30 FPS

    # ------------------------------------------------------------------
    # TRAFFIC PROCESS LOOP - IN THREAD
    def highlight_violation(self, annotated, d, alpha=0.28, border_thickness=6, label=None):
        """
        Tint the detected bbox area with semi-transparent red and draw a thick border + label.
        annotated: BGR image (modified in-place)
        d: detection dict with xmin,ymin,xmax,ymax and label
        """
        # safe int coords
        x1 = max(0, int(d.get("xmin", 0)))
        y1 = max(0, int(d.get("ymin", 0)))
        x2 = max(0, int(d.get("xmax", 0)))
        y2 = max(0, int(d.get("ymax", 0)))

        # ensure box is valid
        if x2 <= x1 or y2 <= y1:
            return

        # Clip coords to image bounds
        h, w = annotated.shape[:2]
        x1 = min(max(0, x1), w - 1)
        x2 = min(max(0, x2), w - 1)
        y1 = min(max(0, y1), h - 1)
        y2 = min(max(0, y2), h - 1)
        if x2 <= x1 or y2 <= y1:
            return

        # create overlay and tint bbox area red
        overlay = annotated.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), -1)  # red fill on overlay (BGR)
        cv2.addWeighted(overlay, alpha, annotated, 1 - alpha, 0, annotated)

        # draw thick red border on top
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), border_thickness)

        # decide label text
        if label is None:
            label = "RED LIGHT VIOLATION!"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        tx, ty = x1, max(10, y1 - 10)
        # background rectangle for text
        cv2.rectangle(annotated, (tx, ty - th - 6), (tx + tw + 8, ty + 6), (0, 0, 255), -1)
        cv2.putText(annotated, label, (tx + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


    def process_traffic_thread(self):
        """
        Thread target: read traffic frames, run detection, check light state for violations,
        highlight violations, maintain trackers, write video, and update GUI.
        """
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                # Stop when video ends
                self.running = False
                break

            self.frame_idx += 1

            # Run YOLO detections (annotated should be same size as frame and in BGR)
            try:
                annotated, dets = od.quick_detect_and_annotate(frame, self.roi_line, self.frame_idx)
            except Exception:
                # fallback: if od fails, show raw frame and skip detections
                annotated = frame.copy()
                dets = []

            # ----------- LIGHT STATE READING -------------
            with self.light_lock:
                light_state = self.latest_light.get("state", "unknown")
                light_confidence = float(self.latest_light.get("confidence", 0.0) or 0.0)

            if light_confidence < 0.3:
                light_state = "unknown"

            # Show light info on traffic video (annotated is BGR)
            light_color = {"red": (0, 0, 255), "green": (0, 255, 0), "yellow": (0, 255, 255), "unknown": (150, 150, 150)}
            color = light_color.get(light_state, (255, 255, 255))
            cv2.putText(annotated, f"LIGHT: {light_state.upper()} ({light_confidence:.2f})",
                        (40, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)

            # --------------------------------------------------------------------
            # RED-LIGHT VIOLATION DETECTION (improved + visible highlighting)
            # --------------------------------------------------------------------
            if self.roi_line and len(self.roi_line) == 2 and light_state == "red":

                # Draw bold ROI line on annotated (real coords)
                cv2.line(annotated, tuple(self.roi_line[0]), tuple(self.roi_line[1]), (0, 0, 255), 3)

                VALID_VEHICLES = [
                    "motor", "motorcycle", "bike", "bicycle",
                    "car", "truck", "bus", "autorickshaw"
                ]

                for d in dets:
                    if not any(v in d.get("label", "").lower() for v in VALID_VEHICLES):
                        continue

                    tid = d.get("track_id")
                    # if no track id, try to use bbox as proxy key
                    if not tid:
                        tid = f"{d.get('label','unknown')}_{d.get('xmin',0)}_{d.get('ymin',0)}"

                    # Get vehicle center in REAL video coordinates
                    xmin = int(d.get("xmin", 0))
                    ymin = int(d.get("ymin", 0))
                    xmax = int(d.get("xmax", 0))
                    ymax = int(d.get("ymax", 0))
                    cx = (xmin + xmax) // 2
                    cy = (ymin + ymax) // 2


                    # Determine current side using the GUI helper which already
                    # takes `violation_side` into account. This avoids depending
                    # on the ROI point order or cross-product sign.
                    current_side = "violation" if self.is_on_violation_side(cx, cy, self.roi_line) else "safe"

                    # Create state if new track: store the last observed side
                    if tid not in self.vehicle_crossing_state:
                        self.vehicle_crossing_state[tid] = {
                            "side": current_side,
                            "last_frame": self.frame_idx
                        }
                        # no crossing detected on first observation
                        continue

                    # Update state and detect a crossing from SAFE -> VIOLATION
                    st = self.vehicle_crossing_state[tid]
                    previous_side = st.get("side", "safe")
                    st["side"] = current_side
                    st["last_frame"] = self.frame_idx

                    crossed_now = (previous_side == "safe" and current_side == "violation")

                    # TRUE RED-LIGHT VIOLATION DETECTED: crossing into violation side
                    immediate_violation = crossed_now

                    if immediate_violation or (st.get("side") == "violation" and st.get("side") != previous_side and crossed_now):

                        violation_id = f"{tid}_{d.get('label','')}_red"

                        if violation_id not in self.violation_tracker:
                            # register violation to avoid duplicates
                            self.violation_tracker[violation_id] = self.frame_idx

                            # mark violation on detection
                            d["violation"] = True
                            d["crossing"] = True

                            # Highlight the violating vehicle more visibly
                            try:
                                self.highlight_violation(annotated, d, alpha=0.28, border_thickness=6)
                            except Exception:
                                # fallback: draw a red rectangle if highlight fails
                                cv2.rectangle(annotated, (xmin, ymin), (xmax, ymax), (0, 0, 255), 4)
                                cv2.putText(annotated, "RED LIGHT VIOLATION!", (xmin, max(10, ymin - 10)),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                            # Log violation in Tkinter main thread (capture copies to avoid races)
                            self.root.after(0, lambda det=d.copy(), frm=frame.copy(), ann=annotated.copy():
                                            self.log_violation(det, frm, ann))

            # --------------------------------------------------------------------
            # HELMET VIOLATION (unchanged logic)
            # --------------------------------------------------------------------
            for d in dets:
                # Avoid double-logging detections already marked as red-light violation
                if d.get("violation"):
                    continue
                if d.get("helmet") is False:
                    # mark and immediately highlight + alert
                    d["violation"] = True
                    d["crossing"] = True
                    try:
                        self.highlight_violation(annotated, d, alpha=0.18, border_thickness=4, label="NO HELMET!")
                    except Exception:
                        # fallback visual
                        xmin = int(d.get("xmin", 0))
                        ymin = int(d.get("ymin", 0))
                        xmax = int(d.get("xmax", 0))
                        ymax = int(d.get("ymax", 0))
                        cv2.rectangle(annotated, (xmin, ymin), (xmax, ymax), (0, 0, 255), 3)
                        cv2.putText(annotated, "NO HELMET!", (xmin, max(10, ymin - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                    # update immediate status alert
                    try:
                        self.status_txt.set(f"Violation detected: NO HELMET - Frame {self.frame_idx}")
                    except Exception:
                        pass

                    # schedule logging in main thread
                    self.root.after(0, lambda det=d.copy(), frm=frame.copy(), ann=annotated.copy():
                                    self.log_violation(det, frm, ann))

            # Ensure bounding boxes reflect violation state (red for violations)
            # Redraw boxes here to override any earlier annotation colors so violations
            # are always shown with a red rectangle.
            try:
                for d in dets:
                    xmin = int(d.get("xmin", 0))
                    ymin = int(d.get("ymin", 0))
                    xmax = int(d.get("xmax", 0))
                    ymax = int(d.get("ymax", 0))

                    # Clip to image
                    h, w = annotated.shape[:2]
                    xmin = min(max(0, xmin), w - 1)
                    xmax = min(max(0, xmax), w - 1)
                    ymin = min(max(0, ymin), h - 1)
                    ymax = min(max(0, ymax), h - 1)
                    if xmax <= xmin or ymax <= ymin:
                        continue

                    # If the detection is marked as a violation OR the light is red
                    # and the detector reports that the bbox is over the ROI, draw
                    # a red box immediately so crossing vehicles are visually obvious.
                    # Visual cue: compute current side (use cross-product if available)
                    # Compute current side for drawing using the GUI helper so
                    # 'above' and 'below' behave consistently regardless of ROI order.
                    ccx = (xmin + xmax) // 2
                    ccy = (ymin + ymax) // 2
                    current_side_draw = "violation" if self.is_on_violation_side(ccx, ccy, self.roi_line) else "safe"

                    # Show red if already marked as a violation OR light is red and
                    # the detection is currently on the violation side.
                    is_violation_vis = bool(d.get("violation", False)) or (light_state == "red" and current_side_draw == "violation")
                    color = (0, 0, 255) if is_violation_vis else (0, 255, 0)
                    thickness = 3 if is_violation_vis else 2
                    cv2.rectangle(annotated, (xmin, ymin), (xmax, ymax), color, thickness)
                    label = d.get("label", "")
                    if label:
                        cv2.putText(annotated, label, (xmin, max(10, ymin - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            except Exception:
                pass

            # Draw helmet/head boxes AFTER main bbox redraw so labels are visible
            try:
                annotated = od.annotate_helmet_boxes(annotated, dets)
            except Exception:
                pass

            # -----------------------------------------------------------------
            # MULTI-RIDER VIOLATION: detect when a motor has 3+ riders
            # Mark, highlight, log and alert (avoid duplicates via violation_tracker)
            # -----------------------------------------------------------------
            try:
                for d in dets:
                    if int(d.get('riders', 0)) >= 3 and d.get('label', '').lower() in ('motor','motorcycle','bike','bicycle','scooter','autorickshaw'):
                        # Build a stable id
                        tid = d.get('track_id') or f"{d.get('label','')}_{d.get('xmin',0)}_{d.get('ymin',0)}"
                        violation_id = f"{tid}_{d.get('label','')}_riders"
                        if violation_id in self.violation_tracker:
                            continue
                        # register to avoid duplicates
                        self.violation_tracker[violation_id] = self.frame_idx

                        # mark violation and highlight
                        d['violation'] = True
                        try:
                            self.highlight_violation(annotated, d, alpha=0.18, border_thickness=4, label=f"{int(d.get('riders'))} riders")
                        except Exception:
                            xmin = int(d.get("xmin", 0))
                            ymin = int(d.get("ymin", 0))
                            xmax = int(d.get("xmax", 0))
                            ymax = int(d.get("ymax", 0))
                            cv2.rectangle(annotated, (xmin, ymin), (xmax, ymax), (0, 0, 255), 3)
                            cv2.putText(annotated, f"{int(d.get('riders'))} riders", (xmin, max(10, ymin - 10)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                        # status and audio
                        try:
                            self.status_txt.set(f"Violation detected: {int(d.get('riders'))} riders - Frame {self.frame_idx}")
                        except Exception:
                            pass
                        if self.audio_alert.get():
                            try:
                                beep()
                            except Exception:
                                pass

                        # schedule logging
                        self.root.after(0, lambda det=d.copy(), frm=frame.copy(), ann=annotated.copy():
                                        self.log_violation(det, frm, ann))
            except Exception:
                pass

            # --------------------------------------------------------------------
            # CLEANUP: remove old tracking states and old violation ids
            # --------------------------------------------------------------------
            current_frame = self.frame_idx

            try:
                self.vehicle_crossing_state = {
                    k: v for k, v in self.vehicle_crossing_state.items()
                    if current_frame - v.get("last_frame", current_frame) < 150
                }
            except Exception:
                pass

            self.violation_tracker = {
                k: v for k, v in self.violation_tracker.items()
                if current_frame - v < 120
            }

            # Save video output if writer available
            if self.writer is not None:
                try:
                    self.writer.write(annotated)
                except Exception:
                    pass

            # Update GUI (run in main thread)
            try:
                self.root.after(0, lambda ann=annotated.copy(): self.update_traffic_gui(ann))
            except Exception:
                # GUI may be closed
                pass

            # tiny sleep to reduce CPU if needed
            time.sleep(0.005)

    def update_traffic_gui(self, annotated_frame):
        """Update traffic GUI elements in main thread"""
        self.draw_traffic_frame(annotated_frame)

        # fps update
        now = time.time()
        dt = now - self.last_time
        self.last_time = now
        if dt > 0:
            self.fps = 0.9*self.fps + 0.1*(1/dt) if self.fps else (1/dt)
        self.lbl_fps.config(text=f"FPS: {self.fps:.2f}")
        self.lbl_fno.config(text=f"Frame: {self.frame_idx}")

    # ------------------------------------------------------------------
    def log_violation(self, d, frame, annotated):
        x1,y1,x2,y2 = d.get("xmin",0),d.get("ymin",0),d.get("xmax",0),d.get("ymax",0)
        try:
            x1,y1,x2,y2 = int(x1),int(y1),int(x2),int(y2)
        except:
            x1,y1,x2,y2 = 0,0,0,0

        crop = None
        if x2>x1 and y2>y1 and frame is not None:
            crop = frame[y1:y2, x1:x2]

        saved = ""
        plate = "NOT DETECTED"
        plate_crop = ""

        if crop is not None:
            try:
                pres = od.detect_license_plate(crop, save_dir=DETECT_DIR)
                if pres and pres.get("found"):
                    plate = pres.get("plate_text","DETECTED")
                    plate_crop = pres.get("plate_crop","")
            except:
                pass

        if self.auto_save.get():
            fn = f"viol_{int(time.time())}_{self.frame_idx}.jpg"
            outp = os.path.join(DETECT_DIR, fn)
            try:
                cv2.imwrite(outp, crop if crop is not None else annotated)
                saved = outp
            except:
                saved = ""

        # Determine a descriptive type: prefer no-helmet, then multi-riders, else red-light
        if d.get("helmet") is False:
            vtype = "no-helmet"
        elif d.get("riders", 0) >= 3:
            vtype = f"{int(d.get('riders'))}_riders_overloaded"
        else:
            vtype = "red-light-violation"

        row = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "frame": self.frame_idx,
            "type": vtype,
            "track_id": d.get("track_id"),
            "label": d.get("label"),
            "riders": d.get("riders",0),
            # helmet_score: numeric proxy for helmet confidence (smoothed or box conf)
            "helmet_score": None,
            "plate": plate,
            "plate_crop": plate_crop,
            "saved_image": saved
        }

        # Try to fill in a helmet_score (prefer boolean->1/0, then smoothed score, then box conf)
        try:
            hs = None
            if d.get('helmet') is True:
                hs = 1.0
            elif d.get('helmet') is False:
                hs = 0.0
            # prefer any explicit smooth score
            if hs is None and d.get('helmet_smooth') is not None:
                try:
                    hs = float(d.get('helmet_smooth'))
                except Exception:
                    pass
            # check tracker for smoothed score
            if hs is None and d.get('track_id'):
                try:
                    tr = getattr(od, 'tracker', None)
                    if tr:
                        t = tr.tracks.get(d.get('track_id'))
                        if t and t.get('helmet_smooth') is not None:
                            hs = float(t.get('helmet_smooth'))
                except Exception:
                    pass
            # if boxes available, prefer max helmet box conf
            if hs is None and d.get('helmet_boxes_abs'):
                try:
                    confs = [float(b.get('conf', 0.0)) for b in d.get('helmet_boxes_abs', []) if 'helmet' in b.get('label','').lower()]
                    if confs:
                        hs = max(confs)
                    else:
                        # head-only evidence -> treat as low helmet score
                        head_confs = [float(b.get('conf', 0.0)) for b in d.get('helmet_boxes_abs', []) if 'head' in b.get('label','').lower()]
                        if head_confs:
                            hs = 0.0
                except Exception:
                    pass
            if hs is not None:
                row['helmet_score'] = hs
        except Exception:
            pass

        self.log_df = pd.concat([self.log_df, pd.DataFrame([row])], ignore_index=True)
        self.tree.insert("", 0, values=[row[c] for c in self.log_columns])

        if self.audio_alert.get():
            beep()

        # Update status
        self.status_txt.set(f"Violation detected: {vtype} - Frame {self.frame_idx}")

    # ------------------------------------------------------------------
    def export_log(self):
        if self.log_df.empty:
            messagebox.showinfo("Empty", "No violations logged.")
            return
        try:
            # Save full log and a per-plate summary in the same Excel file
            full = self.log_df.copy()
            # Create a summary by plate: count of violations and last seen timestamp
            summary = full.groupby('plate', dropna=False).agg(
                violations_count=('type', 'count'),
                last_seen=('timestamp', 'max')
            ).reset_index()
            # Normalize empty plate values
            summary['plate'] = summary['plate'].fillna('UNKNOWN')
            # Simple Yes/No column for whether a plate had any violations
            summary['has_violation'] = summary['violations_count'].apply(lambda c: 'Yes' if c>0 else 'No')

            with pd.ExcelWriter(EXCEL_LOG, engine='openpyxl') as writer:
                full.to_excel(writer, sheet_name='full_log', index=False)
                summary.to_excel(writer, sheet_name='by_plate', index=False)

            messagebox.showinfo("Done", f"Saved Excel: {EXCEL_LOG}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save Excel: {e}")

    # ------------------------------------------------------------------
    def open_folder(self):
        # Open the output folder where images and the Excel log are saved
        if platform.system()=="Windows":
            os.startfile(OUT_DIR)
        elif platform.system()=="Darwin":
            subprocess.Popen(["open", OUT_DIR])
        else:
            subprocess.Popen(["xdg-open", OUT_DIR])

    # ------------------------------------------------------------------
    def clear_log(self):
        self.log_df = pd.DataFrame(columns=self.log_columns)
        for r in self.tree.get_children():
            self.tree.delete(r)

# ----------------------------------------------------------------------
def main():
    root = Tk()
    app = TrafficGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
