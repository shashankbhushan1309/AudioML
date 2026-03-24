"""
segment_builder.py — Step 2: Dataset Construction
===================================================

Converts raw recordings + transcription JSONs into training-ready
(audio_clip, text) sample pairs.

Each transcription JSON contains segments with `start`, `end`,
`speaker_id`, and `text` fields.  This module:

1.  Parses the JSON (handles both list and dict-with-'segments' formats).
2.  Filters segments by duration (1–30 s) to match Whisper's context
    window while excluding noise bursts.
3.  Slices the full audio at sample-level precision using start/end
    timestamps.
4.  Writes each clip as a separate WAV file.

Reasoning
---------
* Whisper's max context window is 30 seconds — segments longer than that
  would be silently truncated, discarding aligned text.
* Segments shorter than 1 second are almost always noise, laughter, or
  accidental clicks that degrade training.
* Sample-level slicing (int(start * sr)) avoids frame-boundary rounding
  errors that accumulate in long recordings.
"""

import json
import numpy as np
import soundfile as sf
from pathlib import Path
from typing import Optional

from config import CLIPS_DIR, MIN_SEGMENT_S, MAX_SEGMENT_S


# ═══════════════════════════════════════════════════════════════
# Transcription parsing
# ═══════════════════════════════════════════════════════════════

def parse_transcription(trans_path: str) -> list[dict]:
    """
    Load transcription JSON and return a list of segment dicts.

    Handles two known formats:
    * List of segments directly: [{start, end, speaker_id, text}, ...]
    * Dict with 'segments' key:  {"segments": [...]}

    Parameters
    ----------
    trans_path : str — path to transcription JSON file.

    Returns
    -------
    list[dict] — each dict has keys: start, end, speaker_id, text
    """
    with open(trans_path, encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data
    elif isinstance(data, dict) and "segments" in data:
        return data["segments"]
    else:
        raise ValueError(
            f"Unknown transcription format in {trans_path}: "
            f"expected list or dict with 'segments' key."
        )


# ═══════════════════════════════════════════════════════════════
# Segment extraction
# ═══════════════════════════════════════════════════════════════

def build_samples(
    record: dict,
    min_dur: float = MIN_SEGMENT_S,
    max_dur: float = MAX_SEGMENT_S,
    output_dir: Optional[str] = None,
) -> list[dict]:
    """
    Split a full recording into per-segment clips paired with text.

    Parameters
    ----------
    record     : dict — must have 'audio_path', 'trans_path', 'recording_id'
    min_dur    : float — minimum segment duration in seconds
    max_dur    : float — maximum segment duration in seconds
    output_dir : str or None — directory for clip WAVs (default: config.CLIPS_DIR)

    Returns
    -------
    list[dict] — each dict has:
        audio  : str   — path to clip WAV
        text   : str   — transcription text for the segment
        duration : float
        speaker_id : int or None
    """
    output_dir = Path(output_dir or CLIPS_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    audio, sr = sf.read(record["audio_path"])
    # Ensure mono (average channels if stereo)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    segments = parse_transcription(record["trans_path"])

    samples = []
    for idx, seg in enumerate(segments):
        start = float(seg["start"])
        end   = float(seg["end"])
        dur   = end - start

        # ── Duration filtering ──────────────────────────────
        if dur < min_dur or dur > max_dur:
            continue

        # ── Skip empty text ─────────────────────────────────
        text = seg.get("text", "").strip()
        if not text:
            continue

        # ── Extract audio clip ──────────────────────────────
        start_sample = int(start * sr)
        end_sample   = int(end * sr)
        clip = audio[start_sample:end_sample]

        clip_name = f"{record['recording_id']}_{idx:04d}.wav"
        clip_path = output_dir / clip_name
        sf.write(str(clip_path), clip, sr)

        samples.append({
            "audio":      str(clip_path),
            "text":       text,
            "duration":   round(dur, 3),
            "speaker_id": seg.get("speaker_id"),
        })

    return samples


def build_all_samples(records: list[dict], **kwargs) -> list[dict]:
    """
    Run build_samples over every record and flatten into a single list.

    Parameters
    ----------
    records : list[dict] — output from data_loader.load_dataset_index()

    Returns
    -------
    list[dict] — all (audio, text) sample pairs
    """
    all_samples = []
    for rec in records:
        try:
            samples = build_samples(rec, **kwargs)
            all_samples.extend(samples)
        except Exception as e:
            print(f"  ⚠ Error processing {rec['recording_id']}: {e}")
    print(f"✓ Built {len(all_samples)} samples from {len(records)} recordings")
    return all_samples


# ═══════════════════════════════════════════════════════════════
# CLI entry
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    from data_loader import load_dataset_index

    records = load_dataset_index()
    samples = build_all_samples(records)
    print(f"Total training samples: {len(samples)}")
    if samples:
        print(f"Example: {samples[0]}")
