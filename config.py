import os


BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, 'output')
DETECT_DIR = os.path.join(BASE, 'Detected')
EXCEL_LOG = os.path.join(BASE, 'violations.xlsx')


os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(DETECT_DIR, exist_ok=True)


CONFIG = {
'OUT_DIR': OUT_DIR,
'DETECT_DIR': DETECT_DIR,
'EXCEL_LOG': EXCEL_LOG,
'VIDEO_PREVIEW_SIZE': {'light': (500,350), 'traffic': (900,550)},
'ROI_CANVAS': {'w':900,'h':550},
'FPS_SLEEP': 0.005
}