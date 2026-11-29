# AI-Based Smart Attendance System with Face Recognition and Attention Monitoring

End-to-end computer-vision pipeline that:
1. Detects and recognizes students from classroom images.
2. Detects mobile phones and associates them with students.
3. Marks each enrolled student as **Present (Attentive)**, **Present (Distracted - Phone)**, or **Absent**.
4. Exports a report (xlsx/csv) and an annotated overlay image.

---

## Why this design

For face recognition with ~20–50 students and only a few dozen images each, **fine-tuning a CNN classifier is *worse* than the modern alternative**. Instead we use **embedding-based recognition**:

- Pre-trained ArcFace (ResNet50, trained on Glint360K) maps any face image to a 512-d unit vector.
- We compute this vector for every gallery image of every student → "embedding database".
- At inference, we compute the embedding of each detected face and find the closest match by cosine similarity.

This *is* transfer learning — we transfer the entire learned face-representation — but we avoid the training step that would hurt accuracy on tiny per-class datasets. Adding/removing students is also instant: just rebuild the database.

For phone detection we use **YOLOv8 pre-trained on COCO**, which already includes a `cell phone` class — no training needed.

---

## Project layout

```
Smart_Attendance_Project/
├── README.md
├── requirements.txt
├── config.py                       # all tunable parameters
├── dataset/
│   ├── raw_videos/                 # <-- DROP YOUR STUDENT VIDEOS HERE
│   ├── raw_frames/                 # auto-populated: frames per student
│   └── faces/                      # auto-populated: cropped faces per student
├── models/
│   └── face_database.pkl           # auto-populated: embedding database
├── results/                        # reports + overlay images go here
├── notebooks/                      # for any exploration you want to do
└── src/
    ├── main.py                     # CLI entry point
    ├── data_preparation/
    │   ├── video_to_frames.py
    │   ├── face_extractor.py
    │   └── prepare_dataset.py
    ├── face_recognition/
    │   ├── build_database.py
    │   └── recognizer.py
    ├── attention_monitoring/
    │   └── phone_detector.py
    └── pipeline/
        ├── attendance_system.py
        ├── visualizer.py
        └── report_generator.py
```

---

## Setup

```bash
cd Smart_Attendance_Project
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

GPU optional but recommended. For NVIDIA GPU:
```bash
pip uninstall -y onnxruntime
pip install onnxruntime-gpu
```
…and set `USE_GPU = True` in `config.py`.

---

## Workflow

### Step 1 — Prepare the dataset

Drop one video per student into `dataset/raw_videos/`. **Use the student's name as the filename** (e.g., `alice.mp4`, `bob_smith.mov`). The system uses the filename as the identity label.

When recording each student's video, ask for: head turning slightly left/right/up/down, neutral and smiling expression, with/without glasses if applicable. ~30–60 seconds each is plenty. **Variation matters far more than length.**

Then:

```bash
python -m src.main prepare
```

This will:
- Extract every 15th frame from each video → `dataset/raw_frames/<student>/`
- Detect the largest face per frame, crop with margin
- Reject frames where the face is too small (<80px) or too blurry
- Save kept face crops → `dataset/faces/<student>/`

**Manual sanity check (recommended):** open `dataset/faces/<student>/` for each student and delete any obviously-wrong crops (someone walking by, a badly cropped frame, etc.). The cleaner the gallery, the higher the recognition accuracy.

Target: **~40–80 quality crops per student**. If you have less, record more video. If you have hundreds, you can either keep them (no harm) or thin them out manually for a cleaner gallery.

### Step 2 — Build the embedding database

```bash
python -m src.main enroll
```

This computes ArcFace embeddings for every face crop and saves them to `models/face_database.pkl`. Runs once; rerun whenever you add/remove a student or change the dataset.

### Step 3 — Run attendance on a classroom image

```bash
python -m src.main run path/to/classroom.jpg
```

This produces:
- `results/overlay_<name>.jpg` — original image with bounding boxes (green = attentive, orange = distracted, red = unknown, magenta = phone)
- `results/attendance_<timestamp>.xlsx` — the report

For a folder of images:
```bash
python -m src.main run-batch path/to/folder/
```

---

## Tuning (in `config.py`)

| Param | What to change if … |
|---|---|
| `RECOGNITION_THRESHOLD` (default `0.45`) | Too many "Unknown" → lower to `0.40`. Wrong students recognized → raise to `0.50`. |
| `INSIGHTFACE_MODEL` | `buffalo_l` (best). Switch to `buffalo_s` only if `buffalo_l` is too slow on your machine. |
| `DET_SIZE` (default `(640,640)`) | Increase to `(1024,1024)` if classroom shots are wide and faces are small. Slower but catches smaller faces. |
| `MIN_FACE_SIZE` (default `80`) | Lower to `60` if many students sit far from the camera. |
| `BLUR_THRESHOLD` (default `60`) | Lower to `30` if too many crops are being rejected. Raise to `100` for stricter quality. |
| `YOLO_MODEL` | `yolov8n.pt` (nano, fast). Use `yolov8s.pt` or `yolov8m.pt` for better small-phone recall. |
| `PHONE_CONF_THRESHOLD` (default `0.30`) | Lower to `0.20` if phones are missed. Raise if too many false positives. |
| `BODY_HEIGHT_MULTIPLIER` / `BODY_WIDTH_MULTIPLIER` | Phone-to-student association radius. Tighten if phones get attributed to the wrong student. |

---

## Known limitations & notes for the report

- **Phone-student association is heuristic.** Without body-keypoint detection, we approximate the body region as a rectangle below the face. In tightly packed classrooms this can attribute a phone to the wrong nearby student. If you want to push this further, add a pose estimator (e.g., YOLOv8-pose) and associate the phone with the student whose hand keypoint is closest to it.
- **Profile / occluded faces are harder.** ArcFace handles moderate yaw fine but extreme profile shots will hurt accuracy. Make sure recording videos include some head-turning, but expect classroom side profiles to recognize less reliably.
- **An "Unknown" detection is a feature, not a bug.** It's how the system handles non-enrolled people walking through the frame. The threshold is the knob.
- **No retraining is needed to add a student.** Add a video, rerun `prepare` (or just `face_extractor` on that one folder) and `enroll`. Adding an existing student's extra footage is the same flow.

---

## Project responsibilities (3-person team)

| Component | Files |
|---|---|
| Face recognition (dataset + embeddings + recognizer) | `data_preparation/`, `face_recognition/` |
| Attention monitoring (phone detection + association) | `attention_monitoring/`, association logic in `pipeline/attendance_system.py` |
| System integration (pipeline + CLI + reporting + viz) | `pipeline/`, `src/main.py`, `config.py` |
