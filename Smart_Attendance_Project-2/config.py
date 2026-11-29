"""
Central configuration for the Smart Attendance project.
All tunable parameters live here so you don't have to dig into modules.
"""
from pathlib import Path

# ---- Paths ----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR  = PROJECT_ROOT / "dataset"
MODELS_DIR   = PROJECT_ROOT / "models"
RESULTS_DIR  = PROJECT_ROOT / "results"

RAW_VIDEOS_DIR    = DATASET_DIR / "raw_videos"        # put student videos here
RAW_FRAMES_DIR    = DATASET_DIR / "raw_frames"        # frames extracted from videos
FACES_DIR         = DATASET_DIR / "faces"             # cropped, filtered faces (final training set)
DATABASE_PATH     = MODELS_DIR  / "face_database.pkl" # student embeddings

for d in (DATASET_DIR, MODELS_DIR, RESULTS_DIR,
          RAW_VIDEOS_DIR, RAW_FRAMES_DIR, FACES_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---- Frame extraction -----------------------------------------------------
FRAME_INTERVAL = 15        # save every Nth frame. 30fps video -> ~2 frames/sec.
MAX_FRAMES_PER_VIDEO = None  # cap to e.g. 300 if videos are very long; None = no cap

# ---- Face extraction / quality ------------------------------------------
MIN_FACE_SIZE   = 80       # px. Reject smaller detections (too low-res for ArcFace)
BLUR_THRESHOLD  = 60.0     # Laplacian variance. Below this = blurry, rejected.
                           # Lower threshold = more permissive. 60 is a reasonable middle ground.
FACE_MARGIN     = 0.25     # crop margin around the detected bbox (proportion of face size)

# ---- Recognition model --------------------------------------------------
# Options: 'buffalo_l' (best, ResNet50 ArcFace), 'buffalo_s' (lighter, faster)
INSIGHTFACE_MODEL = "buffalo_l"
DET_SIZE = (640, 640)       # face detector input size. Bigger = catches smaller faces.
USE_GPU  = False            # set True if you installed onnxruntime-gpu

# Cosine-similarity threshold above which a face is considered a known student.
# Typical range: 0.40 (lenient) to 0.55 (strict). 0.45 is a good default for buffalo_l.
RECOGNITION_THRESHOLD = 0.45

# ---- Phone detection ----------------------------------------------------
YOLO_MODEL = "yolov8n.pt"   # nano. Use 'yolov8s.pt' or 'yolov8m.pt' for better accuracy.
PHONE_CONF_THRESHOLD = 0.30 # YOLO's confidence threshold for keeping a phone detection
PHONE_CLASS_ID = 67         # COCO class id for 'cell phone'

# ---- Phone <-> student association --------------------------------------
# A phone is associated to a student if its center falls inside the student's
# extended "body region" - face bbox extended downward and slightly outward.
BODY_HEIGHT_MULTIPLIER = 2.5  # body region extends face_height * this much downward
BODY_WIDTH_MULTIPLIER  = 1.5  # body region extends face_width * this on each side from face center

# ---- Reporting ----------------------------------------------------------
REPORT_FORMAT = "xlsx"      # 'csv' or 'xlsx'

# Status labels used in the report
STATUS_PRESENT_ATTENTIVE = "Present (Attentive)"
STATUS_PRESENT_DISTRACTED = "Present (Distracted - Phone)"
STATUS_ABSENT             = "Absent"
STATUS_UNKNOWN            = "Unknown Person"
