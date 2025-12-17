"""
object_detection.py  — YOLOv8 Helmet + Motorcycle + Plate detection + Light analysis
+ SEPARATE VIOLATION ANNOTATOR MODULE

Requirements:
    pip install ultralytics opencv-python numpy torch
"""

import os
import cv2
import numpy as np
import time
import threading
import queue
from ultralytics import YOLO
import torch

# speed settings
torch.set_grad_enabled(False)
torch.set_float32_matmul_precision('high')

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Models
VEHICLE_MODEL_PATH = os.path.join(PROJECT_ROOT, "yolo8_moto.pt")
FALLBACK_VEHICLE = "yolov8n.pt"
HELMET_MODEL_PATH = os.path.join(PROJECT_ROOT, "helmet.pt")
PLATE_MODEL_PATH = os.path.join(PROJECT_ROOT, "license_plate_detector.pt")

# Debugging flags
HELMET_DEBUG = True
_helmet_debug_count = 0
DEBUG_SAVE_DIR = os.path.join(PROJECT_ROOT, "debug_helmet_crops")
os.makedirs(DEBUG_SAVE_DIR, exist_ok=True)
# Async worker infrastructure
helmet_job_queue = queue.Queue()
helmet_results = {}   # key -> {"result": bool/None, "boxes": [...], "ts": float}
helmet_pending = set()  # keys currently queued
helmet_v5_model = None
helmet_is_v5 = False

# start helmet worker thread (daemon)
def _helmet_worker():
    while True:
        job = helmet_job_queue.get()
        if job is None:
            helmet_job_queue.task_done()
            break
        key = job.get('key')
        crop = job.get('crop')
        out = {"result": None, "boxes": [], "ts": time.time()}
        try:
            # run the existing detection/classify helper to get boolean if possible
            try:
                res_bool = detect_helmet_from_person_crop(crop)
                out['result'] = res_bool
            except Exception:
                out['result'] = None

            # detection-mode boxes (prefer detection outputs)
            boxes_out = []
            try:
                if 'helmet_model' in globals() and helmet_model is not None:
                    rdet = helmet_model(crop, conf=HELMET_CONF, verbose=False)[0]
                    for b in getattr(rdet, 'boxes', []):
                        try:
                            cls = int(b.cls[0])
                            name = str(helmet_model.names[cls]).lower().strip()
                        except Exception:
                            name = str(getattr(b, 'cls', ''))
                        x1, y1, x2, y2 = map(int, b.xyxy[0])
                        boxes_out.append({"label": name, "bbox": (x1, y1, x2, y2), "conf": float(b.conf[0])})
                elif 'helmet_v5_model' in globals() and helmet_v5_model is not None:
                    rv = helmet_v5_model(crop)
                    try:
                        arr = rv.xyxy[0].cpu().numpy()
                    except Exception:
                        arr = rv.xyxy[0].numpy()
                    for row in arr:
                        x1, y1, x2, y2, confv, clsv = row.tolist()
                        try:
                            name = str(helmet_v5_model.names[int(clsv)]).lower().strip()
                        except Exception:
                            name = str(clsv)
                        boxes_out.append({"label": name, "bbox": (int(x1), int(y1), int(x2), int(y2)), "conf": float(confv)})
            except Exception:
                pass
            out['boxes'] = boxes_out
        except Exception:
            out = {"result": None, "boxes": [], "ts": time.time()}

        # store result and mark pending cleared
        helmet_results[key] = out
        try:
            helmet_pending.discard(key)
        except Exception:
            pass
        if HELMET_DEBUG:
            try:
                print(f"[HELMET_WORKER] stored key={key} result={out.get('result')} boxes={len(out.get('boxes',[]))} ts={out.get('ts')}")
            except Exception:
                pass
        helmet_job_queue.task_done()


# launch worker thread
_hw_thread = threading.Thread(target=_helmet_worker, daemon=True)
_hw_thread.start()

# Inference params
INFER_SIZE = 960
OBJ_CONF = 0.35
HELMET_CONF = 0.45
IOU_NMS = 0.5
MAX_DET = 200

# Tracker & thresholds
IOU_PERSON_MOTOR = 0.15
VERTICAL_OVERLAP_RATIO = 0.25
HELMET_CHECK_INTERVAL = 5
HELMET_HISTORY_LEN = 12
MAX_TRACK_LOST = 40
# Consecutive-frame confirmation for no-helmet to reduce false positives
NO_HELMET_CONSEC_FRAMES = 2
# Helmet smoothing thresholds: above POS -> helmet, below NEG -> no-helmet
HELMET_POS_THRESH = 0.6
HELMET_NEG_THRESH = 0.4

FACE_DET = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

print("[INFO] Loading models...")

# vehicle model
try:
    if os.path.exists(VEHICLE_MODEL_PATH):
        vehicle_model = YOLO(VEHICLE_MODEL_PATH)
        print(f"[INFO] Loaded vehicle model: {VEHICLE_MODEL_PATH}")
    else:
        print(f"[WARNING] {VEHICLE_MODEL_PATH} not found — falling back to {FALLBACK_VEHICLE}")
        vehicle_model = YOLO(FALLBACK_VEHICLE)
except Exception as e:
    print("Vehicle model load error:", e)
    vehicle_model = YOLO(FALLBACK_VEHICLE)

# helmet model
if os.path.exists(HELMET_MODEL_PATH):
    try:
        helmet_model = YOLO(HELMET_MODEL_PATH)
        if HELMET_DEBUG:
            print(f"[INFO] Loaded helmet model: {HELMET_MODEL_PATH}")
            try:
                # print class names for debugging
                print(f"[INFO] helmet model classes: {helmet_model.names}")
            except Exception:
                pass
    except Exception as e:
        helmet_model = None
        print(f"[WARNING] Failed to load helmet model ({HELMET_MODEL_PATH}): {e}")
        # Try YOLOv5 hub fallback (some user-supplied helmet.pt are YOLOv5 format)
        try:
            if HELMET_DEBUG:
                print("[INFO] Attempting torch.hub YOLOv5 load fallback for helmet.pt")
            helmet_v5_model = torch.hub.load('ultralytics/yolov5', 'custom', path=HELMET_MODEL_PATH, force_reload=False)
            helmet_is_v5 = True
            if HELMET_DEBUG:
                try:
                    print(f"[INFO] Loaded helmet model via torch.hub (YOLOv5): classes={getattr(helmet_v5_model, 'names', None)}")
                except Exception:
                    pass
        except Exception as e2:
            helmet_v5_model = None
            print(f"[WARNING] YOLOv5 fallback failed: {e2}")
else:
    helmet_model = None
    print("[WARNING] helmet.pt not found — helmet checks disabled.")

# plate model
if os.path.exists(PLATE_MODEL_PATH):
    plate_model = YOLO(PLATE_MODEL_PATH)
else:
    plate_model = None
    print("[WARNING] license_plate_detector.pt not found — plate detection disabled.")

# ---------------- utility ----------------
def iou_xyxy(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter = inter_w * inter_h
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)

def clip_box(box, frame):
    h, w = frame.shape[:2]
    x1 = max(0, min(box[0], w - 1))
    y1 = max(0, min(box[1], h - 1))
    x2 = max(0, min(box[2], w - 1))
    y2 = max(0, min(box[3], h - 1))
    return int(x1), int(y1), int(x2), int(y2)

# ---------------- Simple Tracker ----------------
class SimpleTracker:
    def __init__(self):
        self.tracks = {}
        self.next_id = 1

    def update(self, dets, frame_idx):
        for tid, t in self.tracks.items():
            t["matched"] = False

        persons = [d for d in dets if d["label"] == "person"]

        for p in persons:
            pbox = (p["xmin"], p["ymin"], p["xmax"], p["ymax"])
            best_iou = 0
            best_tid = None
            for tid, t in self.tracks.items():
                i = iou_xyxy(pbox, t["box"])
                if i > best_iou:
                    best_iou = i
                    best_tid = tid
            if best_iou > 0.30:
                t = self.tracks[best_tid]
                t["box"] = pbox
                t["last_seen"] = frame_idx
                t["matched"] = True
                t["lost"] = 0
                p["track_id"] = best_tid
            else:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {
                    "box": pbox,
                    "last_seen": frame_idx,
                    "helmet": None,
                    "helmet_history": [],
                    "helmet_smooth": None,
                    "last_check": -9999,
                    "matched": True,
                    "lost": 0
                }
                p["track_id"] = tid

        # remove lost tracks
        dead = []
        for tid, t in self.tracks.items():
            if not t["matched"]:
                t["lost"] += 1
                if t["lost"] > MAX_TRACK_LOST:
                    dead.append(tid)
        for tid in dead:
            del self.tracks[tid]

        return dets

tracker = SimpleTracker()

# ---------------- YOLO detection ----------------
def run_vehicle_yolo(frame):
    try:
        res = vehicle_model(frame, imgsz=INFER_SIZE, conf=OBJ_CONF,
                            iou=IOU_NMS, max_det=MAX_DET, verbose=False)[0]
    except:
        res = vehicle_model(frame)[0]

    out = []
    for b in getattr(res, "boxes", []):
        cls = int(b.cls[0])
        label = vehicle_model.names[cls].lower()
        if label not in ("person", "motorcycle", "motorbike", "bicycle", "car", "bus", "truck"):
            continue

        x1, y1, x2, y2 = map(int, b.xyxy[0])
        out.append({
            "xmin": x1, "ymin": y1, "xmax": x2, "ymax": y2,
            "label": label,
            "score": float(b.conf[0]),
            "helmet": None,
            "violation": False,
            "crossed_roi": False
        })
    return out

# ---------------- Helmet Detection ----------------
def detect_helmet_from_person_crop(crop):
    global _helmet_debug_count
    if helmet_model is None and helmet_v5_model is None:
        return None
    if crop is None or crop.size == 0:
        return None

    # prepare grayscale & face detections for head isolation
    h, w = crop.shape[:2]
    try:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        faces = FACE_DET.detectMultiScale(gray, 1.1, 4)
    except Exception:
        faces = []

    # isolate head
    if len(faces) > 0:
        x, y, fw, fh = faces[0]
        head = crop[max(0, y - int(0.4 * fh)):min(h, y + int(1.3 * fh)),
                    max(0, x - int(0.3 * fw)):min(w, x + int(1.3 * fw))]
    else:
        head = crop[: int(0.6 * h), :]

    if head.size == 0:
        return None

    # Quick YOLOv5-only path: if we couldn't load a YOLOv8-style `helmet_model`
    # but we have a YOLOv5 model loaded via torch.hub, use it as a fast fallback.
    if helmet_model is None and helmet_v5_model is not None:
        try:
            rv = helmet_v5_model(head)
            try:
                arr = rv.xyxy[0].cpu().numpy()
            except Exception:
                arr = rv.xyxy[0].numpy()
            helmet_conf = 0.0
            nohelmet_conf = 0.0
            for row in arr:
                x1, y1, x2, y2, confv, clsv = row.tolist()
                try:
                    cname = str(helmet_v5_model.names[int(clsv)]).lower().strip()
                except Exception:
                    cname = str(clsv)
                if 'helmet' in cname or cname in ('with_helmet', 'withhelmet'):
                    helmet_conf = max(helmet_conf, float(confv))
                elif 'head' in cname or cname in ('head', 'person_head'):
                    nohelmet_conf = max(nohelmet_conf, float(confv))
                elif any(tok in cname for tok in ('no_helmet', 'nohelmet', 'withouthelmet', 'without_helmet')):
                    nohelmet_conf = max(nohelmet_conf, float(confv))
            if HELMET_DEBUG:
                print(f"[HELMET_V5] helmet={helmet_conf:.3f}, nohelmet={nohelmet_conf:.3f}")
            if helmet_conf >= 0.4:
                return True
            if helmet_conf < 0.4:
                return False
        except Exception:
            pass

    # normalize helper for class names: make 'with helmet' -> 'with_helmet'
    def norm_name(n):
        try:
            s = str(n).lower()
            s = s.replace('-', ' ').replace('/', ' ').replace('.', ' ')
            s = '_'.join(s.split())
            return s
        except Exception:
            return str(n)

    helmet = 0.0
    nohelmet = 0.0

    # Prefer explicit classification call (more consistent for classifier exports)
    try:
        for s in (384, 224):
            try:
                head_r = cv2.resize(head, (s, s))
            except Exception:
                head_r = head
            # Preprocess: convert BGR->RGB and apply CLAHE on the luminance
            # channel to improve contrast for low-light / motion-blurred crops.
            try:
                head_rgb = cv2.cvtColor(head_r, cv2.COLOR_BGR2RGB)
                ycrcb = cv2.cvtColor(head_rgb, cv2.COLOR_RGB2YCrCb)
                y, cr, cb = cv2.split(ycrcb)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                y = clahe.apply(y)
                ycrcb = cv2.merge((y, cr, cb))
                head_proc_rgb = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
            except Exception:
                head_proc_rgb = cv2.cvtColor(head_r, cv2.COLOR_BGR2RGB)

            # Also prepare a BGR-processed variant (some exports expect BGR)
            try:
                head_bgr = cv2.cvtColor(head_r, cv2.COLOR_BGR2RGB)
                ycrcb2 = cv2.cvtColor(head_bgr, cv2.COLOR_RGB2YCrCb)
                y2, cr2, cb2 = cv2.split(ycrcb2)
                y2 = clahe.apply(y2)
                ycrcb2 = cv2.merge((y2, cr2, cb2))
                head_proc_bgr = cv2.cvtColor(ycrcb2, cv2.COLOR_YCrCb2BGR)
            except Exception:
                head_proc_bgr = head_r

            # Try both processed variants and take the best max-prob result
            candidates = []
            try:
                r1 = helmet_model(head_proc_rgb, task='classify', verbose=False)[0]
                probs1 = getattr(r1, 'probs', None)
                if probs1 is None:
                    for attr in ('probs', 'proba', 'prob', 'scores'):
                        probs1 = getattr(r1, attr, None)
                        if probs1 is not None:
                            break
                max1 = float(np.array(probs1).ravel().max()) if probs1 is not None and np.array(probs1).ravel().size>0 else 0.0
                candidates.append(('rgb', r1, probs1, max1))
            except Exception as e:
                candidates.append(('rgb', None, None, 0.0))
            try:
                r2 = helmet_model(head_proc_bgr, task='classify', verbose=False)[0]
                probs2 = getattr(r2, 'probs', None)
                if probs2 is None:
                    for attr in ('probs', 'proba', 'prob', 'scores'):
                        probs2 = getattr(r2, attr, None)
                        if probs2 is not None:
                            break
                max2 = float(np.array(probs2).ravel().max()) if probs2 is not None and np.array(probs2).ravel().size>0 else 0.0
                candidates.append(('bgr', r2, probs2, max2))
            except Exception as e:
                candidates.append(('bgr', None, None, 0.0))

            # pick best
            best_mode, best_res, best_probs, best_max = max(candidates, key=lambda x: x[3])
            res = best_res
            if HELMET_DEBUG:
                print(f"[HELMET] best_mode={best_mode}, best_max={best_max:.4f}")
                try:
                    if best_probs is not None:
                        barr = np.array(best_probs).ravel()
                        try:
                            names_map = [norm_name(helmet_model.names[i]) for i in range(barr.size)]
                        except Exception:
                            names_map = None
                        print(f"[HELMET] probs={barr}, names={names_map}")
                    else:
                        print(f"[HELMET] no probs returned for best_mode={best_mode}")
                except Exception as e:
                    print(f"[HELMET] debug print failed: {e}")
            # if best produced no signal, save a diagnostic alongside the crop
            if HELMET_DEBUG and (best_probs is None or (isinstance(best_probs, (list, tuple, np.ndarray)) and np.array(best_probs).ravel().size==0)):
                try:
                    ts = int(time.time()*1000)
                    diag_path = os.path.join(DEBUG_SAVE_DIR, f"helmet_diag_{ts}.txt")
                    with open(diag_path, 'w', encoding='utf-8') as f:
                        f.write(f"mode={best_mode}\n")
                        f.write(f"max={best_max}\n")
                        f.write(f"probs={repr(best_probs)}\n")
                        try:
                            f.write(f"model_names={repr(helmet_model.names)}\n")
                        except Exception:
                            pass
                        try:
                            f.write(f"best_res_dir={repr(dir(best_res))}\n")
                        except Exception:
                            pass
                        try:
                            # truncated repr of best_res for inspection
                            r = repr(best_res)
                            f.write(f"best_res_repr={r[:2000]}\n")
                        except Exception:
                            pass
                    print(f"[HELMET] saved diagnostic: {diag_path}")
                except Exception:
                    pass
            probs = getattr(res, 'probs', None)
            if probs is None:
                # some builds return as list-like under different names
                for attr in ('probs', 'proba', 'prob', 'scores'):
                    probs = getattr(res, attr, None)
                    if probs is not None:
                        break
            if probs is None:
                # try detection-style output as fallback
                res_det = helmet_model(head_r, conf=HELMET_CONF, verbose=False)[0]
                boxes = getattr(res_det, 'boxes', [])
                if len(boxes) > 0:
                    # handle detection boxes: prefer explicit 'helmet' boxes.
                    helmet_boxes = []
                    head_boxes = []
                    for b in boxes:
                        try:
                            cname = norm_name(helmet_model.names[int(b.cls[0])])
                        except Exception:
                            cname = norm_name(b.cls[0])
                        c = float(b.conf[0])
                        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                        if 'helmet' in cname or cname in ('helmet', 'with_helmet', 'withhelmet'):
                            helmet_boxes.append(((x1, y1, x2, y2), c))
                        elif 'head' in cname or cname in ('head', 'person_head'):
                            head_boxes.append(((x1, y1, x2, y2), c))
                        else:
                            # fallback: treat names containing 'no' as no-helmet
                            if any(tok in cname for tok in ('no_helmet', 'nohelmet', 'withouthelmet', 'without_helmet')):
                                head_boxes.append(((x1, y1, x2, y2), c))
                    # decide based on boxes
                    if len(helmet_boxes) > 0:
                        helmet = max([c for (_, c) in helmet_boxes])
                    elif len(head_boxes) > 0:
                        # if we see a head but no helmet overlapping it, assume no-helmet
                        # use head confidence as evidence
                        helmet = 0.0
                        nohelmet = max([c for (_, c) in head_boxes])
                    break
                else:
                    probs = None
            if probs is not None:
                arr = np.array(probs).ravel()
                if arr.size == 0:
                    probs = None
                else:
                    idx = int(arr.argmax())
                    conf = float(arr[idx])
                    try:
                        cname = norm_name(helmet_model.names[idx])
                    except Exception:
                        cname = norm_name(idx)
                    if HELMET_DEBUG and _helmet_debug_count < 50:
                        print(f"[HELMET] classification: idx={idx}, conf={conf:.3f}, name='{cname}'")
                    if cname in ('no_helmet', 'nohelmet', 'withouthelmet', 'without_helmet'):
                        nohelmet = max(nohelmet, conf)
                    elif cname in ('helmet', 'with_helmet', 'withhelmet', 'hashelmet'):
                        helmet = max(helmet, conf)
                    break
    except Exception as e:
        if HELMET_DEBUG and _helmet_debug_count < 20:
            print(f"[HELMET] classification attempt failed: {e}")

    # If still undecided and we have no signals, try a final detection call
    try:
        if helmet == 0.0 and nohelmet == 0.0:
            head_r = cv2.resize(head, (384, 384))
            res3 = helmet_model(head_r, conf=HELMET_CONF, verbose=False)[0]
            boxes3 = getattr(res3, 'boxes', [])
            if len(boxes3) > 0:
                helmet_boxes = []
                head_boxes = []
                for b in boxes3:
                    try:
                        cname = norm_name(helmet_model.names[int(b.cls[0])])
                    except Exception:
                        cname = norm_name(b.cls[0])
                    c = float(b.conf[0])
                    x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                    if 'helmet' in cname or cname in ('helmet', 'with_helmet', 'withhelmet'):
                        helmet_boxes.append(((x1, y1, x2, y2), c))
                    elif 'head' in cname or cname in ('head', 'person_head'):
                        head_boxes.append(((x1, y1, x2, y2), c))
                    else:
                        if any(tok in cname for tok in ('no_helmet', 'nohelmet', 'withouthelmet', 'without_helmet')):
                            head_boxes.append(((x1, y1, x2, y2), c))
                if len(helmet_boxes) > 0:
                    helmet = max([c for (_, c) in helmet_boxes])
                elif len(head_boxes) > 0:
                    nohelmet = max([c for (_, c) in head_boxes])
    except Exception:
        pass

    # If still nothing useful, save crop for inspection occasionally
    if HELMET_DEBUG and helmet == 0.0 and nohelmet == 0.0 and _helmet_debug_count < 200:
        fn = os.path.join(DEBUG_SAVE_DIR, f"helmet_crop_missing_{int(time.time()*1000)}.jpg")
        try:
            cv2.imwrite(fn, head)
            print(f"[HELMET] saved crop for inspection: {fn}")
        except Exception:
            pass

    # Decision thresholds (relaxed)
    # ---- CUSTOM RULE FOR YOLOv8 ----
# If helmet probability < 0.4 → NO HELMET
    if helmet < 0.4:
        return False

    # If helmet probability ≥ 0.4 → HELMET
    if helmet >= 0.4:
        return True

    return None



def opencv_helmet_heuristic(crop):
    """
    Fast OpenCV heuristic to guess helmet vs no-helmet from a head crop.
    Returns (result_bool_or_None, boxes_list)
    boxes_list contains dicts with keys: label, bbox (relative to crop), conf
    This is intentionally simple and conservative: it returns None when uncertain.
    """
    if crop is None or crop.size == 0:
        return None, []
    try:
        h, w = crop.shape[:2]
        # normalize size for stable thresholds
        nw = 160
        scale = nw / float(max(1, w))
        nh = int(h * scale)
        small = cv2.resize(crop, (nw, max(8, nh)))

        # skin detection in YCrCb
        ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
        lower = np.array((0, 133, 77), dtype=np.uint8)
        upper = np.array((255, 173, 127), dtype=np.uint8)
        skin = cv2.inRange(ycrcb, lower, upper)
        skin_ratio = float(cv2.countNonZero(skin)) / (small.shape[0] * small.shape[1])

        # saturation / color metric in HSV (helmets often have colored surface)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        mean_sat = float(np.mean(sat))

        # edge density (helmets often produce more edges on top due to trim/visor)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = float(cv2.countNonZero(edges)) / (small.shape[0] * small.shape[1])

        # heuristics thresholds (conservative)
        # low skin ratio and moderate saturation => helmet likely
        if skin_ratio < 0.15 and mean_sat > 35:
            res = True
        # high skin ratio => likely no helmet
        elif skin_ratio > 0.40 and mean_sat < 60:
            res = False
        # edge density cue: if many edges and low skin -> helmet
        elif edge_density > 0.02 and skin_ratio < 0.25:
            res = True
        else:
            res = None

        # produce simple bounding boxes for visualization
        boxes = []
        # head box: assume head occupies top ~50% of crop
        hx1 = 0
        hy1 = 0
        hx2 = w
        hy2 = int(h * 0.5)
        boxes.append({"label": "head", "bbox": (hx1, hy1, hx2, hy2), "conf": float(1.0 - skin_ratio)})
        if res is True:
            # approximate helmet box as top 60% of head
            bx1 = int(w * 0.05)
            by1 = 0
            bx2 = int(w * 0.95)
            by2 = int(h * 0.45)
            boxes.append({"label": "helmet", "bbox": (bx1, by1, bx2, by2), "conf": float(max(0.2, mean_sat/255.0))})

        return res, boxes
    except Exception:
        return None, []
    

# ---------------- Plate Detection ----------------
def detect_license_plate(crop, save_dir=None):
    out = {"found": False, "plate_crop": "", "plate_text": ""}
    if plate_model is None:
        return out
    if crop is None or crop.size == 0:
        return out

    r = plate_model(crop, conf=0.25, verbose=False)[0]
    boxes = r.boxes

    best = None
    best_conf = 0
    for b in boxes:
        conf = float(b.conf[0])
        if conf > best_conf:
            best_conf = conf
            best = b.xyxy[0].tolist()

    if best is None:
        return out

    x1, y1, x2, y2 = [int(x) for x in best]
    plate_img = crop[y1:y2, x1:x2]
    path = ""

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, f"plate_{time.time()}.jpg")
        cv2.imwrite(path, plate_img)

    out["found"] = True
    out["plate_crop"] = path
    out["plate_text"] = "DETECTED"
    return out

# ---------------- Traffic Light Analyzer ----------------
def analyze_traffic_light(frame, frame_idx=0):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    blur = cv2.GaussianBlur(hsv, (5,5), 0)

    # color masks
    red1 = cv2.inRange(blur, (0,120,120), (10,255,255))
    red2 = cv2.inRange(blur, (160,120,120), (180,255,255))
    red = cv2.bitwise_or(red1, red2)

    green = cv2.inRange(blur, (35,80,60), (90,255,255))
    yellow = cv2.inRange(blur, (15,100,120), (35,255,255))

    ar = red.sum(); ag = green.sum(); ay = yellow.sum()
    total = max(ar + ag + ay, 1)
    confs = {
        "red": ar / total,
        "green": ag / total,
        "yellow": ay / total
    }
    state = max(confs, key=confs.get)
    # create a small annotated copy to visualize the detected light state
    annotated = frame.copy()
    light_color = {"red": (0, 0, 255), "green": (0, 255, 0), "yellow": (0, 255, 255), "unknown": (150, 150, 150)}
    color = light_color.get(state, (255, 255, 255))
    text = f"LIGHT: {state.upper()} ({confs[state]:.2f})"
    cv2.putText(annotated, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)

    info = {"state": state, "confidence": confs[state]}
    return annotated, info

# ---------------- Main Annotator ----------------
def annotate_frame(frame, roi_line=None, frame_idx=0):
    dets = run_vehicle_yolo(frame)
    dets = tracker.update(dets, frame_idx)

    persons = [d for d in dets if d["label"] == "person"]
    motors = [d for d in dets if "motor" in d["label"]]

    # helmet + triple rider checks
    for m in motors:
        m_box = (m["xmin"], m["ymin"], m["xmax"], m["ymax"])
        best = None
        best_iou = 0
        for p in persons:
            i = iou_xyxy(m_box, (p["xmin"], p["ymin"], p["xmax"], p["ymax"]))
            if i > best_iou:
                best_iou = i
                best = p

        if best_iou > IOU_PERSON_MOTOR and best:
            tid = best.get("track_id")
            track = tracker.tracks.get(tid)
            if track:
                # head crop: expand vertically and add horizontal padding so
                # the helmet / head region is more likely included even when
                # rider is leaning or bounding box is tight.
                x1, y1, x2, y2 = clip_box((best["xmin"], best["ymin"], best["xmax"], best["ymax"]), frame)
                person_h = max(1, y2 - y1)
                pad_w = max(4, (x2 - x1) // 8)
                cx1 = max(0, x1 - pad_w)
                cx2 = min(frame.shape[1] - 1, x2 + pad_w)
                top = max(0, y1 - int(0.45 * person_h))
                bottom = min(frame.shape[0] - 1, y1 + int(0.40 * person_h))
                crop = frame[top: bottom, cx1:cx2]
                # Run helmet inference only at intervals per tracked person to
                # avoid calling the helmet model every frame which causes lag.
                helmet_res = None
                last_check = track.get("last_check", -9999)
                if frame_idx - last_check >= HELMET_CHECK_INTERVAL:
                    # enqueue helmet job if not already pending
                    key = f"track_{tid}"
                    if key not in helmet_pending and key not in helmet_results:
                        try:
                            # copy crop to decouple from frame buffer
                            helmet_job_queue.put({"key": key, "crop": crop.copy()})
                            helmet_pending.add(key)
                        except Exception:
                            pass
                    track["last_check"] = frame_idx
                    # update history smoothing
                    if "helmet_history" not in track:
                        track["helmet_history"] = []
                    v = 0.5
                    if helmet_res is True:
                        v = 1.0
                    elif helmet_res is False:
                        v = 0.0
                    track["helmet_history"].append(v)
                    # cap history
                    if len(track["helmet_history"]) > HELMET_HISTORY_LEN:
                        track["helmet_history"] = track["helmet_history"][-HELMET_HISTORY_LEN:]
                    avg = sum(track["helmet_history"]) / max(1, len(track["helmet_history"]))
                    track["helmet_smooth"] = avg
                else:
                    # reuse smoothed decision if available; also check async cache
                    avg = track.get("helmet_smooth", None)
                    if avg is not None:
                        if avg > HELMET_POS_THRESH:
                            helmet_res = True
                        elif avg < HELMET_NEG_THRESH:
                            helmet_res = False
                        else:
                            helmet_res = None
                    # if async worker has produced a result for this track, use it
                    key = f"track_{tid}"
                    if key in helmet_results:
                        hr = helmet_results.pop(key)
                        # boolean result
                        helmet_res = hr.get('result', None)
                        # map boxes into absolute coords for this crop
                        boxes = hr.get('boxes', [])
                        if HELMET_DEBUG:
                            try:
                                print(f"[HELMET_APPLY] person key={key} result={helmet_res} boxes={len(boxes)}")
                            except Exception:
                                pass
                        abs_boxes = []
                        for b in boxes:
                            x1, y1, x2, y2 = b.get('bbox', (0,0,0,0))
                            abs_boxes.append({"label": b.get('label',''), "bbox": (x1 + cx1, y1 + top, x2 + cx1, y2 + top), "conf": b.get('conf',0.0)})
                        if len(abs_boxes) > 0:
                            best["helmet_boxes_abs"] = abs_boxes
                            m["helmet_boxes_abs"] = abs_boxes
                    # If no async result yet and still undecided, try OpenCV heuristic
                    if helmet_res is None:
                        try:
                            heur_res, heur_boxes = opencv_helmet_heuristic(crop)
                            if heur_res is not None:
                                helmet_res = heur_res
                                # map heuristic boxes to absolute coords
                                absb = []
                                for b in heur_boxes:
                                    x1, y1b, x2, y2b = b.get('bbox', (0,0,0,0))
                                    absb.append({"label": b.get('label',''), "bbox": (x1 + cx1, y1b + top, x2 + cx1, y2b + top), "conf": b.get('conf',0.0)})
                                if len(absb) > 0:
                                    best["helmet_boxes_abs"] = absb
                                    m["helmet_boxes_abs"] = absb
                                if helmet_res is False:
                                    m["violation"] = True
                                    best["violation"] = True
                        except Exception:
                            pass
                # attach any async-produced boxes/boolean result already available
                # (the worker will populate `helmet_results` when done)
                # synchronous detection is intentionally avoided here to keep frame rate smooth
                if isinstance(helmet_res, dict):
                    best_res_bool = helmet_res.get('result')
                else:
                    best_res_bool = helmet_res
                # attach boolean result if available and maintain a small
                # consecutive-frame counter to avoid flapping/false positives
                if best_res_bool is not None:
                    best["helmet"] = best_res_bool
                    m["helmet"] = best_res_bool
                    # ensure counter exists
                    track_nohelmet = track.get('no_helmet_count', 0) if track else m.get('no_helmet_count', 0)
                    if best_res_bool is False:
                        track_nohelmet = int(track_nohelmet) + 1
                    else:
                        track_nohelmet = 0
                    # write back counter
                    if track:
                        track['no_helmet_count'] = track_nohelmet
                    else:
                        m['no_helmet_count'] = track_nohelmet
                    # only mark violation after N consecutive frames to reduce false positives
                    if track_nohelmet >= NO_HELMET_CONSEC_FRAMES:
                        m["violation"] = True
                        best["violation"] = True
        else:
            # Fallback: if no person associated with this motor, try detecting
            # helmet from the top region of the motor bounding box itself. This
            # helps when the person detector misses the rider but the helmet
            # is still visible within the motor bbox.
            x1, y1, x2, y2 = clip_box((m["xmin"], m["ymin"], m["xmax"], m["ymax"]), frame)
            motor_h = y2 - y1
            # take the upper portion of the motor bbox as a pseudo-head crop
            # expand width slightly and use a larger vertical slice to include
            # more of the rider/head area (helps classifier see helmet)
            pad_w = max(4, (x2 - x1) // 8)
            cx1 = max(0, x1 - pad_w)
            cx2 = min(frame.shape[1] - 1, x2 + pad_w)
            crop = frame[y1: y1 + int(0.8 * motor_h), cx1:cx2]
            # throttle helmet inference for motor-only crops too, store per-motor
            last_check = m.get("last_check", -9999)
            helmet_res = None
            helmet_boxes_abs = []
            if frame_idx - last_check >= HELMET_CHECK_INTERVAL:
                # enqueue motor crop for async helmet check to avoid blocking
                key = f"motor_{m.get('track_id', id(m))}"
                if key not in helmet_pending and key not in helmet_results:
                    try:
                        helmet_job_queue.put({"key": key, "crop": crop.copy(), "meta": {"cx1": cx1, "y_off": y1}})
                        helmet_pending.add(key)
                    except Exception:
                        pass
                m["last_check"] = frame_idx
                if "helmet_history" not in m:
                    m["helmet_history"] = []
                # no immediate result, append neutral value until worker returns
                v = 0.5
                m["helmet_history"].append(v)
                if len(m["helmet_history"]) > HELMET_HISTORY_LEN:
                    m["helmet_history"] = m["helmet_history"][-HELMET_HISTORY_LEN:]
                avg = sum(m["helmet_history"]) / max(1, len(m["helmet_history"]))
                m["helmet_smooth"] = avg
            else:
                # reuse smoothed decision if available; also check async cache
                avg = m.get("helmet_smooth", None)
                if avg is not None:
                    if avg > HELMET_POS_THRESH:
                        helmet_res = True
                    elif avg < HELMET_NEG_THRESH:
                        helmet_res = False
                    else:
                        helmet_res = None
                key = f"motor_{m.get('track_id', id(m))}"
                if key in helmet_results:
                    hr = helmet_results.pop(key)
                    helmet_res = hr.get('result', None)
                    if HELMET_DEBUG:
                        try:
                            print(f"[HELMET_APPLY] motor key={key} result={helmet_res} boxes={len(hr.get('boxes',[]))}")
                        except Exception:
                            pass
                    boxes = hr.get('boxes', [])
                    abs_boxes = []
                    for b in boxes:
                        x1, y1b, x2, y2b = b.get('bbox', (0,0,0,0))
                        abs_boxes.append({"label": b.get('label',''), "bbox": (x1 + cx1, y1b + y1, x2 + cx1, y2b + y1), "conf": b.get('conf',0.0)})
                    if len(abs_boxes) > 0:
                        m["helmet_boxes_abs"] = abs_boxes
                        best["helmet_boxes_abs"] = abs_boxes
                    if HELMET_DEBUG and key in helmet_results:
                        # (this branch won't run because we popped above) kept for safety
                        try:
                            print(f"[HELMET_APPLY] motor key={key} result={helmet_res} boxes={len(boxes)}")
                        except Exception:
                            pass
                # If still undecided, try fast OpenCV heuristic on this motor crop
                if helmet_res is None:
                    try:
                        heur_res, heur_boxes = opencv_helmet_heuristic(crop)
                        if heur_res is not None:
                            helmet_res = heur_res
                            absb = []
                            for b in heur_boxes:
                                x1, y1b, x2, y2b = b.get('bbox', (0,0,0,0))
                                absb.append({"label": b.get('label',''), "bbox": (x1 + cx1, y1b + y1, x2 + cx1, y2b + y1), "conf": b.get('conf',0.0)})
                            if len(absb) > 0:
                                m["helmet_boxes_abs"] = absb
                                best["helmet_boxes_abs"] = absb
                            if helmet_res is False:
                                m["violation"] = True
                                best["violation"] = True
                    except Exception:
                        pass
            # attach boolean result if available
            if isinstance(helmet_res, dict):
                best_res_bool = helmet_res.get('result')
            else:
                best_res_bool = helmet_res
            if best_res_bool is not None:
                best["helmet"] = best_res_bool
                m["helmet"] = best_res_bool
                if best_res_bool is False:
                    m["violation"] = True
                    best["violation"] = True
            else:
                # reuse previous smoothed result / boxes if available
                avg = m.get("helmet_smooth", None)
                if avg is not None:
                    if avg > HELMET_POS_THRESH:
                        helmet_res = True
                    elif avg < HELMET_NEG_THRESH:
                        helmet_res = False
                    else:
                        helmet_res = None
                helmet_boxes_abs = m.get("helmet_boxes_abs", [])

            if isinstance(helmet_res, dict):
                res_bool = helmet_res.get('result')
            else:
                res_bool = helmet_res
            if res_bool is not None:
                    # update per-motor counter to avoid single-frame false positives
                    nohelm_cnt = int(m.get('no_helmet_count', 0))
                    if res_bool is False:
                        nohelm_cnt += 1
                    else:
                        nohelm_cnt = 0
                    m['no_helmet_count'] = nohelm_cnt
                    m["helmet"] = res_bool
                    if nohelm_cnt >= NO_HELMET_CONSEC_FRAMES:
                        m["violation"] = True
            if len(helmet_boxes_abs) > 0:
                m["helmet_boxes_abs"] = helmet_boxes_abs

    # triple rider
    for m in motors:
        cnt = 0
        for p in persons:
            if iou_xyxy((m["xmin"], m["ymin"], m["xmax"], m["ymax"]),
                        (p["xmin"], p["ymin"], p["xmax"], p["ymax"])) > 0.1:
                cnt += 1
        m["riders"] = cnt
        if cnt >= 3:
            m["violation"] = True

    # ------------------ Person-only helmet checks ------------------
    # For riders on bicycles or standalone pedestrians, run helmet checks
    # so 'no helmet' is detected even when there is no motor vehicle bbox.
    for p in persons:
        # skip if already evaluated by motor-person association
        if p.get("helmet") is not None:
            continue
        tid = p.get('track_id')
        track = tracker.tracks.get(tid) if tid else None
        x1, y1, x2, y2 = clip_box((p.get('xmin',0), p.get('ymin',0), p.get('xmax',0), p.get('ymax',0)), frame)
        person_h = max(1, y2 - y1)
        pad_w = max(4, (x2 - x1) // 8)
        cx1 = max(0, x1 - pad_w)
        cx2 = min(frame.shape[1] - 1, x2 + pad_w)
        top = max(0, y1 - int(0.45 * person_h))
        bottom = min(frame.shape[0] - 1, y1 + int(0.40 * person_h))
        crop = frame[top: bottom, cx1:cx2]
        helmet_res = None
        # Determine last_check from track if available, else per-detection
        last_check = -9999
        if track:
            last_check = track.get('last_check', -9999)
        else:
            last_check = p.get('last_check', -9999)

        if frame_idx - last_check >= HELMET_CHECK_INTERVAL:
            key = f"track_{tid}" if tid else f"person_{id(p)}_{frame_idx}"
            if key not in helmet_pending and key not in helmet_results:
                try:
                    helmet_job_queue.put({"key": key, "crop": crop.copy()})
                    helmet_pending.add(key)
                except Exception:
                    pass
            if track:
                track['last_check'] = frame_idx
            else:
                p['last_check'] = frame_idx
            # append neutral history
            if track is not None:
                if 'helmet_history' not in track:
                    track['helmet_history'] = []
                track['helmet_history'].append(0.5)
                if len(track['helmet_history']) > HELMET_HISTORY_LEN:
                    track['helmet_history'] = track['helmet_history'][-HELMET_HISTORY_LEN:]
                track['helmet_smooth'] = sum(track['helmet_history'])/max(1,len(track['helmet_history']))
            else:
                if 'helmet_history' not in p:
                    p['helmet_history'] = []
                p['helmet_history'].append(0.5)
                if len(p['helmet_history']) > HELMET_HISTORY_LEN:
                    p['helmet_history'] = p['helmet_history'][-HELMET_HISTORY_LEN:]
                p['helmet_smooth'] = sum(p['helmet_history'])/max(1,len(p['helmet_history']))
        else:
            # reuse smoothed decision if available
            avg = None
            if track:
                avg = track.get('helmet_smooth', None)
            else:
                avg = p.get('helmet_smooth', None)
                if avg is not None:
                    if avg > HELMET_POS_THRESH:
                        helmet_res = True
                    elif avg < HELMET_NEG_THRESH:
                        helmet_res = False
                    else:
                        helmet_res = None
            # consume async result if present
            key = f"track_{tid}" if tid else f"person_{id(p)}_{frame_idx}"
            if key in helmet_results:
                hr = helmet_results.pop(key)
                if HELMET_DEBUG:
                    try:
                        print(f"[HELMET_APPLY] person-only key={key} result={hr.get('result')} boxes={len(hr.get('boxes',[]))}")
                    except Exception:
                        pass
                helmet_res = hr.get('result', None)
                boxes = hr.get('boxes', [])
                abs_boxes = []
                for b in boxes:
                    x1b, y1b, x2b, y2b = b.get('bbox', (0,0,0,0))
                    abs_boxes.append({"label": b.get('label',''), "bbox": (x1b + cx1, y1b + top, x2b + cx1, y2b + top), "conf": b.get('conf',0.0)})
                if len(abs_boxes) > 0:
                    p['helmet_boxes_abs'] = abs_boxes
        # if still undecided, run OpenCV heuristic quickly
        if helmet_res is None:
            try:
                heur_res, heur_boxes = opencv_helmet_heuristic(crop)
                if heur_res is not None:
                    helmet_res = heur_res
                    absb = []
                    for b in heur_boxes:
                        x1b, y1b, x2b, y2b = b.get('bbox', (0,0,0,0))
                        absb.append({"label": b.get('label',''), "bbox": (x1b + cx1, y1b + top, x2b + cx1, y2b + top), "conf": b.get('conf',0.0)})
                    if len(absb) > 0:
                        p['helmet_boxes_abs'] = absb
                    if helmet_res is False:
                        p['violation'] = True
            except Exception:
                pass
        # attach boolean result if available
        if isinstance(helmet_res, dict):
            pr = helmet_res.get('result')
        else:
            pr = helmet_res
        # maintain a per-track consecutive-no-helmet counter to confirm
        # the absence of a helmet across a small number of frames before
        # marking a violation (reduces false positives)
        tid = p.get('track_id')
        track_obj = tracker.tracks.get(tid) if tid else None
        nohelm_cnt = 0
        if track_obj:
            nohelm_cnt = int(track_obj.get('no_helmet_count', 0))
        else:
            nohelm_cnt = int(p.get('no_helmet_count', 0))

        if pr is not None:
            p['helmet'] = pr
            if pr is False:
                nohelm_cnt += 1
            else:
                nohelm_cnt = 0
        else:
            # if undecided but heuristic boxes exist and indicate head without helmet,
            # increment counter conservatively
            hb = p.get('helmet_boxes_abs', [])
            head_only = False
            if hb:
                # if any box label contains 'head' but no box labeled 'helmet'
                has_head = any('head' in b.get('label','').lower() for b in hb)
                has_helmet = any('helmet' in b.get('label','').lower() for b in hb)
                if has_head and not has_helmet:
                    head_only = True
            if head_only:
                nohelm_cnt += 1
            else:
                # keep existing smoothing value influence (do not aggressively mark)
                pass

        # write back counter
        if track_obj:
            track_obj['no_helmet_count'] = nohelm_cnt
        else:
            p['no_helmet_count'] = nohelm_cnt

        # finally, mark violation only after reaching threshold
        if nohelm_cnt >= NO_HELMET_CONSEC_FRAMES:
            p['helmet'] = False
            p['violation'] = True

    # roi-line crossing info (do NOT mark as violation here).
    # Provide both a simple boolean fallback (`crossed_roi`) and a
    # geometric cross-product (`cross_cp`) so the GUI can evaluate
    # whether a detection is on the 'above' or 'below' side of the line.
    if roi_line:
        (lx1, ly1), (lx2, ly2) = roi_line[0], roi_line[1]
        line_y = min(ly1, ly2)
        for d in dets:
            # bbox center
            cx = (d.get("xmin", 0) + d.get("xmax", 0)) / 2.0
            cy = (d.get("ymin", 0) + d.get("ymax", 0)) / 2.0

            # cross product (sign indicates which side of the directed line the center lies)
            cp = (lx2 - lx1) * (cy - ly1) - (ly2 - ly1) * (cx - lx1)
            d["cross_cp"] = float(cp)

            # simple fallback for horizontal-ish lines (keeps backward compatibility)
            d["crossed_roi"] = (d.get("ymax", 0) > line_y)

    return frame.copy(), dets

# ---------------- SEPARATE VIOLATION ANNOTATOR ----------------
def annotate_violations(img, dets):
    """
    Draws ONLY violation boxes in RED.
    Does not modify the base annotate_frame() output.
    """
    out = img.copy()
    for d in dets:
        if d.get("violation", False):
            x1, y1, x2, y2 = d["xmin"], d["ymin"], d["xmax"], d["ymax"]
            label = d["label"]

            if d.get("helmet") is False:
                label += " | NO HELMET"
            if d.get("riders", 0) >= 3:
                label += f" | {d['riders']} riders"

            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(out, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    return out

# ---------------- Helmet/Head Box Annotator ----------------
def annotate_helmet_boxes(img, dets):
    """
    Draws helmet/head boxes (if any) on the image.
    """
    out = img.copy()
    for d in dets:
        boxes = d.get("helmet_boxes_abs", [])
        for b in boxes:
            label = b.get("label", "")
            x1, y1, x2, y2 = b.get("bbox", (0,0,0,0))
            conf = b.get("conf", 0.0)
            # choose color: helmet=green, head=orange
            if 'helmet' in label:
                color = (0, 255, 0)
            else:
                color = (0, 165, 255)
            cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            txt = f"{label} {conf:.2f}"
            cv2.putText(out, txt, (int(x1), max(12, int(y1)-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return out
# ---------------- Public Wrapper ----------------
def quick_detect_and_annotate(frame, roi_line, frame_idx=0):
    annotated, dets = annotate_frame(frame, roi_line, frame_idx)
    vio_annotated = annotate_violations(annotated, dets)
    # overlay helmet/head boxes (kept separate so violations stay prominent)
    final = annotate_helmet_boxes(vio_annotated, dets)
    return final, dets


if __name__ == "__main__":
    print("object_detection.py loaded with separate violation annotator.")
