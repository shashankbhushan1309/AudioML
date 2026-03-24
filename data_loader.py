"""
data_loader.py — Step 1: Data Collection
=========================================

Downloads audio and transcription files from GCP.

URL Mapping (per assignment instructions):
  Original (broken):
    https://storage.googleapis.com/joshtalks-data-collection/hq_data/hi/{folder_id}/{rec_id}_audio.wav
  Working (modified):
    https://storage.googleapis.com/upload_goai/{folder_id}/{rec_id}_audio.wav

The folder_id is extracted from the original `rec_url_gcp` column (NOT
user_id).  For example, from:
    .../hq_data/hi/967179/825780_audio.wav
we extract folder_id = 967179.

Reasoning
---------
* We download everything up-front so that the rest of the pipeline can
  operate entirely on local files — no network dependency during training.
* `download_file` skips files that already exist (idempotent / safe to re-run).
"""

import json
import re
import requests
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from config import BASE_URL, AUDIO_DIR, TRANS_DIR, DATASET_CSV


# ═══════════════════════════════════════════════════════════════
# URL construction
# ═══════════════════════════════════════════════════════════════

def extract_folder_id(gcp_url: str) -> str:
    """
    Extract the folder_id from an original JoshTalks GCP URL.

    Example:
      Input:  https://storage.googleapis.com/joshtalks-data-collection/hq_data/hi/967179/825780_audio.wav
      Output: '967179'

    The folder_id is the path component immediately before {recording_id}_.
    """
    # Match the numeric folder before the recording filename
    match = re.search(r'/(\d+)/\d+_\w+\.\w+$', gcp_url)
    if match:
        return match.group(1)
    # Fallback: try splitting on /
    parts = gcp_url.rstrip('/').split('/')
    if len(parts) >= 2:
        return parts[-2]
    raise ValueError(f"Cannot extract folder_id from URL: {gcp_url}")


def build_urls(row: pd.Series) -> dict:
    """
    Construct working download URLs by replacing the base domain.

    Uses the folder_id from rec_url_gcp (NOT user_id) and the correct
    filename suffix (_audio.wav, _transcription.json, _metadata.json).

    Parameters
    ----------
    row : pd.Series
        Must contain 'recording_id' and 'rec_url_gcp'.

    Returns
    -------
    dict with keys 'audio', 'transcription', 'metadata'
    """
    rid = row["recording_id"]
    folder_id = extract_folder_id(str(row["rec_url_gcp"]))

    return {
        "audio":         f"{BASE_URL}/{folder_id}/{rid}_audio.wav",
        "transcription": f"{BASE_URL}/{folder_id}/{rid}_transcription.json",
        "metadata":      f"{BASE_URL}/{folder_id}/{rid}_metadata.json",
    }


# ═══════════════════════════════════════════════════════════════
# Download helper
# ═══════════════════════════════════════════════════════════════

def download_file(url: str, dest: str, timeout: int = 60) -> str:
    """
    Download a single file from `url` to `dest`.

    * Skips if dest already exists (idempotent).
    * Creates parent directories automatically.
    * Raises on HTTP errors.
    """
    dest_path = Path(dest)
    if dest_path.exists():
        return str(dest_path)

    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(dest_path, "wb") as f:
        f.write(resp.content)

    return str(dest_path)


# ═══════════════════════════════════════════════════════════════
# Main loader
# ═══════════════════════════════════════════════════════════════

def load_dataset_index(csv_path: str = None) -> list[dict]:
    """
    Read the dataset index CSV, download all audio + transcription
    files, and return a list of record dicts.

    Parameters
    ----------
    csv_path : str or None
        Path to the dataset index CSV.  Defaults to config.DATASET_CSV.

    Returns
    -------
    list[dict] — each dict has keys:
        user_id, recording_id, language, duration, audio_path, trans_path,
        folder_id
    """
    csv_path = csv_path or str(DATASET_CSV)
    df = pd.read_csv(csv_path)

    records = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Downloading"):
        urls = build_urls(row)
        folder_id = extract_folder_id(str(row["rec_url_gcp"]))

        audio_path = str(AUDIO_DIR / f"{row['recording_id']}_audio.wav")
        trans_path = str(TRANS_DIR / f"{row['recording_id']}_transcription.json")

        try:
            download_file(urls["audio"], audio_path)
        except (requests.HTTPError, requests.ConnectionError) as e:
            print(f"  ⚠ Audio download failed for {row['recording_id']}: {e}")

        try:
            download_file(urls["transcription"], trans_path)
        except (requests.HTTPError, requests.ConnectionError) as e:
            print(f"  ⚠ Transcription download failed for {row['recording_id']}: {e}")
            continue

        records.append({
            "user_id":      row["user_id"],
            "recording_id": row["recording_id"],
            "folder_id":    folder_id,
            "language":     row.get("language", "hi"),
            "duration":     row.get("duration", 0),
            "audio_path":   audio_path,
            "trans_path":   trans_path,
        })

    print(f"✓ Loaded {len(records)} records from {csv_path}")
    return records


# ═══════════════════════════════════════════════════════════════
# CLI entry
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download Hindi ASR dataset")
    parser.add_argument("--csv", default=str(DATASET_CSV),
                        help="Path to dataset index CSV")
    args = parser.parse_args()

    records = load_dataset_index(args.csv)
    print(f"Downloaded {len(records)} recordings.")
    # Print first record's URLs for verification
    if records:
        df = pd.read_csv(args.csv)
        urls = build_urls(df.iloc[0])
        print(f"\nSample URLs for verification:")
        for k, v in urls.items():
            print(f"  {k}: {v}")
