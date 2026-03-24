"""
config.py — Shared constants and path configuration for the Hindi ASR pipeline.

All paths, model identifiers, and hyperparameters are centralised here so that
every module imports from a single source of truth.
"""

import os
from pathlib import Path

# ═══════════════════════════════════════════════════════════════
# Directory layout
# ═══════════════════════════════════════════════════════════════
PROJECT_ROOT   = Path(__file__).resolve().parent
DATA_DIR       = PROJECT_ROOT / "data"
AUDIO_DIR      = DATA_DIR / "audio"
TRANS_DIR      = DATA_DIR / "transcriptions"
CLIPS_DIR      = DATA_DIR / "clips"
PROCESSED_DIR  = DATA_DIR / "processed"
OUTPUT_DIR     = PROJECT_ROOT / "outputs"

# Create directories on import
for d in [AUDIO_DIR, TRANS_DIR, CLIPS_DIR, PROCESSED_DIR, OUTPUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════════════════════════════════════
# Data source
# ═══════════════════════════════════════════════════════════════
BASE_URL       = "https://storage.googleapis.com/upload_goai"
DATASET_CSV    = DATA_DIR / "dataset_index.csv"

# ═══════════════════════════════════════════════════════════════
# Audio settings
# ═══════════════════════════════════════════════════════════════
TARGET_SR      = 16_000          # Whisper expects 16 kHz
MIN_SEGMENT_S  = 1.0             # drop segments shorter than 1 s
MAX_SEGMENT_S  = 30.0            # drop segments longer than 30 s
PEAK_NORM      = 0.95            # target peak amplitude

# ═══════════════════════════════════════════════════════════════
# Model settings
# ═══════════════════════════════════════════════════════════════
MODEL_ID       = "openai/whisper-small"
LANGUAGE       = "hi"
TASK           = "transcribe"
FINETUNED_DIR  = PROJECT_ROOT / "whisper-small-hi"
FINAL_MODEL    = PROJECT_ROOT / "whisper-small-hi-final"

# ═══════════════════════════════════════════════════════════════
# Training hyperparameters
# ═══════════════════════════════════════════════════════════════
TRAIN_BATCH    = 16
EVAL_BATCH     = 8
GRAD_ACCUM     = 2               # effective batch = TRAIN_BATCH × GRAD_ACCUM
LEARNING_RATE  = 1e-5
WARMUP_STEPS   = 500
MAX_STEPS      = 4000
EVAL_STEPS     = 500
SAVE_STEPS     = 500
LOG_STEPS      = 25
GEN_MAX_LEN    = 225

# ═══════════════════════════════════════════════════════════════
# Evaluation
# ═══════════════════════════════════════════════════════════════
FLEURS_DATASET = "google/fleurs"
FLEURS_LANG    = "hi_in"
ERROR_SAMPLE_N = 25
ERROR_SEED     = 42
