"""Shared configuration for the local offline ISL sign recognition pipeline."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RAW_VIDEOS_DIR = DATA_DIR / "raw_videos"
LANDMARKS_DIR = DATA_DIR / "landmarks"
MANIFEST_PATH = DATA_DIR / "manifest.json"
MODELS_DIR = ROOT_DIR / "models"

# Source Google Drive folder containing raw class subfolders
DRIVE_FOLDER_ID = "1M-gzfp09jlTYOER7HMNLl56qtgoMluRj"
DRIVE_FOLDER_URL = f"https://drive.google.com/drive/folders/{DRIVE_FOLDER_ID}?usp=sharing"

# Video extraction settings
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".wmv"}
TARGET_SAMPLE_FPS = 12.0        # 5-6s clip -> ~60-72 frames (model uses 48); ~25% faster, full motion fidelity
MAX_FRAME_WIDTH = 480           # Clean hand/face resolution while reducing Holistic CPU work significantly
MAX_FRAMES_PER_CLIP = 96        # Cap ~8s @ 12fps
MAX_INTERP_GAP = 6              # Linearly interpolate short MediaPipe dropouts (<=6 frames)

# MediaPipe Holistic extraction settings
MP_MODEL_COMPLEXITY = 1         # 1 = accurate hands/pose; good balance on CPU
MP_MIN_DET_CONF = 0.5
MP_MIN_TRACK_CONF = 0.35        # Keep both hands locked through fast motion & crowds

# Sequence windowing for training & real-time inference
SEQ_LEN = 48                    # Model input length (resampled cleanly from active buffer)
INFER_BUFFER_FRAMES = 28        # Fast rolling window (~1.8s) so old signs flush out quickly!
IDLE_CLASS_NAME = "__IDLE__"    # Optional idle/no-sign gating

# Upper-body MediaPipe Pose indices (21 landmarks; excludes lower body/legs)
POSE_INDICES = [
    0,                          # nose
    2, 5,                       # left/right eye center
    7, 8,                       # left/right ear
    9, 10,                      # mouth left/right
    11, 12,                     # left/right shoulder
    13, 14,                     # left/right elbow
    15, 16,                     # left/right wrist
    17, 18, 19, 20, 21, 22,     # coarse pinky/index/thumb anchors
    23, 24,                     # left/right hip (torso reference)
]

# Compact, high-signal ISL facial expression indices (43 landmarks from FaceMesh 468)
FACE_INDICES = [
    # Left eyebrow (5)
    70, 63, 105, 66, 107,
    # Right eyebrow (5)
    336, 296, 334, 293, 300,
    # Left eye (6)
    33, 160, 158, 133, 153, 144,
    # Right eye (6)
    362, 385, 387, 263, 373, 380,
    # Outer lips (8)
    61, 39, 0, 269, 291, 405, 17, 181,
    # Inner lips (4)
    13, 14, 78, 308,
    # Nose bridge & tips (3)
    168, 1, 4,
    # Face contour / chin / cheeks / forehead (6)
    152, 234, 454, 10, 50, 280,
]

# Dimensions of each slice in the base per-frame feature vector
N_POSE = len(POSE_INDICES)          # 21 -> 63 floats (x,y,z torso-normalized)
N_HAND = 21                         # 21 -> 63 floats each (torso-normalized)
N_HAND_LOCAL = 20                   # 20 -> 60 floats each (wrist-centered, palm-scaled, excl. wrist)
N_FACE = len(FACE_INDICES)          # 43 -> 86 floats (x,y face-normalized)
N_FACE_RATIOS = 10                  # mouth/eye/brow ratios + head pitch/roll/yaw
N_GEOM_DISTS = 14                   # inter-hand, wrist-to-face/torso, thumb-index pinch
N_PRESENCE = 4                      # [pose, left_hand, right_hand, face]

# Slice offsets inside the 423-dim base vector
OFF_POSE = 0
OFF_LH_TORSO = OFF_POSE + N_POSE * 3                 # 63
OFF_RH_TORSO = OFF_LH_TORSO + N_HAND * 3             # 126
OFF_LH_LOCAL = OFF_RH_TORSO + N_HAND * 3             # 189
OFF_RH_LOCAL = OFF_LH_LOCAL + N_HAND_LOCAL * 3       # 249
OFF_FACE = OFF_RH_LOCAL + N_HAND_LOCAL * 3           # 309
OFF_FACE_RATIOS = OFF_FACE + N_FACE * 2              # 395
OFF_GEOM = OFF_FACE_RATIOS + N_FACE_RATIOS           # 405
OFF_PRESENCE = OFF_GEOM + N_GEOM_DISTS               # 419
BASE_FEAT_DIM = OFF_PRESENCE + N_PRESENCE            # 423

# Velocity channels added dynamically during training & inference:
# pose(63) + lh_torso(63) + rh_torso(63) + lh_local(60) + rh_local(60) + face_ratios(10) + geom(14) = 333
VEL_INDICES_END_A = OFF_FACE                         # 0..309 (pose + both hands torso & local)
VEL_INDICES_START_B = OFF_FACE_RATIOS                # 395..419 (face ratios + geom dists)
VEL_INDICES_END_B = OFF_PRESENCE
MODEL_FEAT_DIM = BASE_FEAT_DIM + VEL_INDICES_END_A + (VEL_INDICES_END_B - VEL_INDICES_START_B)  # 756

# Real-time inference defaults (fast, smooth, responsive)
INFER_STRIDE_FRAMES = 2         # Smooth MediaPipe hands every frame; run ONNX every 2nd frame
SMOOTH_WINDOW = 3               # Fast weighted smoothing without sluggish lag
CONF_THRESHOLD = 0.42           # Speaks/locks signs cleanly without waiting for 56%+
MOTION_ENERGY_THRESHOLD = 0.006 # Reliable repeated-sign gating
COOLDOWN_SECONDS = 0.9          # Prevent duplicate spam while staying responsive
MAX_IDLE_SECONDS = 0.55         # Flush old sign quickly when hands lower/pause

# ONNX / model artifact paths
MODEL_ONNX_PATH = MODELS_DIR / "sign_model.onnx"
MODEL_PT_PATH = MODELS_DIR / "sign_model_best.pt"
LABELS_PATH = MODELS_DIR / "labels.json"
META_PATH = MODELS_DIR / "model_meta.json"
EVAL_REPORT_PATH = MODELS_DIR / "eval_report.json"

# Parallel workers (8 physical cores avoids MediaPipe thread oversubscription)
CPU_WORKERS = 8
