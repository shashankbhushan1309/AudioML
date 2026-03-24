"""
audio_preprocess.py — Step 3a: Audio Preprocessing
====================================================

Three mandatory operations:

1. **Resample to 16 kHz**
   Whisper's mel-spectrogram feature extractor expects exactly 16 kHz input.
   Feeding audio at other sample rates (e.g. 44.1 kHz, 48 kHz) causes the
   mel bins to correspond to incorrect frequency ranges, degrading accuracy
   and doubling compute for higher rates.

2. **Convert to mono**
   Stereo channels may have different gain levels or even different content
   (e.g. left = speaker, right = interviewer).  Averaging to mono produces
   a single consistent waveform and halves memory during training.

3. **Peak amplitude normalization**
   Conversational recordings have wildly varying microphone gains.
   Normalizing the peak amplitude to 0.95 ensures:
   - No digital clipping (peak < 1.0)
   - Consistent dynamic range across samples
   - Stable gradient magnitudes during training
"""

import librosa
import numpy as np
import soundfile as sf
from pathlib import Path

from config import TARGET_SR, PEAK_NORM, PROCESSED_DIR


def preprocess_audio(
    input_path: str,
    output_path: str = None,
    target_sr: int = TARGET_SR,
    peak_norm: float = PEAK_NORM,
) -> str:
    """
    Load audio, resample to 16 kHz mono, peak-normalize, and save.

    Parameters
    ----------
    input_path  : str   — path to source audio file
    output_path : str   — path for processed WAV (default: processed/ dir)
    target_sr   : int   — target sample rate (default: 16000)
    peak_norm   : float — target peak amplitude (default: 0.95)

    Returns
    -------
    str — path to the processed file
    """
    if output_path is None:
        output_path = str(PROCESSED_DIR / Path(input_path).name)

    # Load → resample → mono in one call
    audio, sr = librosa.load(input_path, sr=target_sr, mono=True)

    # Peak normalization
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio * (peak_norm / peak)

    # Ensure output directory exists
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, audio, target_sr)

    return output_path


def preprocess_all(samples: list[dict], output_dir: str = None) -> list[dict]:
    """
    Apply preprocess_audio to every sample's audio file in-place
    (updates the 'audio' key to point to the processed file).

    Parameters
    ----------
    samples    : list[dict] — each with 'audio' key
    output_dir : str        — output directory (default: config.PROCESSED_DIR)

    Returns
    -------
    list[dict] — same samples with updated audio paths
    """
    out_dir = Path(output_dir or PROCESSED_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    processed = []
    for s in samples:
        try:
            out_path = str(out_dir / Path(s["audio"]).name)
            preprocess_audio(s["audio"], out_path)
            new_s = dict(s)
            new_s["audio"] = out_path
            processed.append(new_s)
        except Exception as e:
            print(f"  ⚠ Audio error {s['audio']}: {e}")

    print(f"✓ Preprocessed {len(processed)} / {len(samples)} audio files")
    return processed


# ═══════════════════════════════════════════════════════════════
# CLI entry
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess audio files")
    parser.add_argument("input", help="Input audio file")
    parser.add_argument("--output", default=None, help="Output path")
    args = parser.parse_args()

    out = preprocess_audio(args.input, args.output)
    print(f"✓ Processed → {out}")
