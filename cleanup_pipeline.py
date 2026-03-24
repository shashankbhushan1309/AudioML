"""
cleanup_pipeline.py — Q2: ASR Output Cleanup Pipeline
=======================================================

Assignment requirement: "generate raw ASR transcripts by running the
pretrained whisper-small on the audio segments. Pair each raw ASR output
with the human reference transcription from the dataset's JSON files."

This module:
1. Runs pretrained Whisper on audio segments to generate raw ASR output
2. Applies number normalization (Q2a)
3. Applies English word detection (Q2b)
4. Compares cleaned vs raw vs reference
5. Shows where each operation helps and where it makes things worse

Usage:
    python cleanup_pipeline.py                      # Demo/offline mode
    python cleanup_pipeline.py --audio data/clips/  # On real audio
"""

import re
import json
from pathlib import Path
from typing import Optional

# Local imports
from number_normalize import normalize_numbers
from english_detector import tag_english_words, detect_english_words


# ═══════════════════════════════════════════════════════════════
# Whisper inference (lazy import to avoid GPU dependency in demos)
# ═══════════════════════════════════════════════════════════════

def transcribe_with_whisper(audio_paths: list, model_id: str = "openai/whisper-small"):
    """
    Run pretrained Whisper-small on audio files to generate raw ASR output.

    Parameters
    ----------
    audio_paths : list[str]  — paths to WAV files (16kHz mono)
    model_id    : str        — HuggingFace model ID

    Returns
    -------
    list[str] — raw transcriptions
    """
    import torch
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    import librosa

    print(f"Loading {model_id}...")
    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(model_id)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()

    forced_decoder_ids = processor.get_decoder_prompt_ids(
        language="hi", task="transcribe"
    )

    transcriptions = []
    for path in audio_paths:
        audio, sr = librosa.load(path, sr=16000)
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
        input_features = inputs.input_features.to(device)

        with torch.no_grad():
            predicted_ids = model.generate(
                input_features,
                forced_decoder_ids=forced_decoder_ids,
                max_new_tokens=225,
            )

        text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        transcriptions.append(text.strip())

    return transcriptions


# ═══════════════════════════════════════════════════════════════
# Cleanup pipeline
# ═══════════════════════════════════════════════════════════════

def cleanup_asr_output(raw_text: str) -> dict:
    """
    Apply the full cleanup pipeline to a raw ASR transcript.

    Steps:
    1. Number normalization: Hindi number words → digits
    2. English word detection: tag [EN]...[/EN]

    Returns dict with:
      raw, number_normalized, english_tagged, english_words, fully_cleaned
    """
    # Step 1: Number normalization
    number_cleaned = normalize_numbers(raw_text)

    # Step 2: English detection on the number-normalized text
    tagged_text = tag_english_words(number_cleaned)
    detections = detect_english_words(number_cleaned)
    english_words = [(d["word"], d["method"]) for d in detections]

    return {
        "raw": raw_text,
        "number_normalized": number_cleaned,
        "english_tagged": tagged_text,
        "english_words": english_words,
        "fully_cleaned": tagged_text,
    }


def compute_wer_simple(ref: str, hyp: str) -> float:
    """Simple word-level WER for comparison."""
    ref_words = ref.split()
    hyp_words = hyp.split()
    n, m = len(ref_words), len(hyp_words)
    if n == 0:
        return 0.0 if m == 0 else float(m)

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1): dp[i][0] = i
    for j in range(1, m + 1): dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(
                dp[i-1][j-1] + (ref_words[i-1] != hyp_words[j-1]),
                dp[i-1][j] + 1,
                dp[i][j-1] + 1,
            )
    return dp[n][m] / n


# ═══════════════════════════════════════════════════════════════
# Run on actual dataset
# ═══════════════════════════════════════════════════════════════

def run_on_segments(clips_dir: str, transcriptions_dir: str):
    """
    Run full pipeline on actual audio segments:
    1. Transcribe with pretrained Whisper
    2. Compare with human reference
    3. Apply cleanup
    4. Show improvement analysis
    """
    clips = sorted(Path(clips_dir).glob("*.wav"))
    if not clips:
        print(f"No WAV files found in {clips_dir}")
        return

    # Transcribe all clips
    raw_transcripts = transcribe_with_whisper([str(c) for c in clips])

    results = []
    for clip_path, raw_text in zip(clips, raw_transcripts):
        # Find corresponding reference
        rec_id = clip_path.stem.split("_seg")[0]
        trans_file = Path(transcriptions_dir) / f"{rec_id}_transcription.json"

        reference = ""
        if trans_file.exists():
            with open(trans_file, encoding="utf-8") as f:
                segments = json.load(f)
                reference = " ".join(seg["text"] for seg in segments)

        # Apply cleanup
        cleaned = cleanup_asr_output(raw_text)

        # Compute WER
        if reference:
            wer_raw = compute_wer_simple(reference, raw_text)
            wer_cleaned = compute_wer_simple(reference, cleaned["number_normalized"])
        else:
            wer_raw = wer_cleaned = None

        results.append({
            "file": clip_path.name,
            "reference": reference[:100],
            "raw_asr": raw_text[:100],
            "cleaned": cleaned["number_normalized"][:100],
            "wer_raw": wer_raw,
            "wer_cleaned": wer_cleaned,
            "english_words": cleaned["english_words"],
        })

    # Print analysis
    print("\n" + "=" * 70)
    print("CLEANUP PIPELINE RESULTS")
    print("=" * 70)

    improved = 0
    worsened = 0
    unchanged = 0

    for r in results:
        if r["wer_raw"] is not None and r["wer_cleaned"] is not None:
            if r["wer_cleaned"] < r["wer_raw"] - 0.001:
                improved += 1
            elif r["wer_cleaned"] > r["wer_raw"] + 0.001:
                worsened += 1
            else:
                unchanged += 1

    print(f"\nSummary:")
    print(f"  Improved:  {improved}")
    print(f"  Worsened:  {worsened}")
    print(f"  Unchanged: {unchanged}")

    return results


# ═══════════════════════════════════════════════════════════════
# Demo on real data + synthetic examples
# ═══════════════════════════════════════════════════════════════

def load_sample_outputs(json_path: str = None) -> list:
    """Load sample pretrained Whisper outputs from JSON."""
    if json_path is None:
        json_path = str(Path(__file__).parent / "data" / "q2_whisper_outputs.json")
    if not Path(json_path).exists():
        return []
    with open(json_path, encoding="utf-8") as f:
        return json.load(f)


def measure_english_detection_accuracy():
    """
    Gap 5: Measure English detection precision/recall.

    We annotate a set of sentences with known English words and test
    how well the detector finds them.
    """
    print("\n─── English Detection Precision/Recall ───\n")

    # Test set with known English word positions
    test_set = [
        # (text, set of English words in it)
        ("मेरा इंटरव्यू बहुत अच्छा गया", {"इंटरव्यू"}),
        ("यह problem solve नहीं हो रहा", {"problem", "solve"}),
        ("उसने presentation दी", {"presentation"}),
        ("मुझे जॉब मिल गई और कंप्यूटर भी मिला", {"जॉब", "कंप्यूटर"}),
        ("जी feedback मिलने पर सुधार करना", {"feedback"}),
        ("बहुत pure heart रहता है", {"pure", "heart"}),
        ("dish बनाते है वो traditional dishes बनाते है",
         {"dish", "traditional", "dishes"}),
        ("parking के लिए भी अलग से", {"parking"}),
        ("मैं घर जा रहा हूँ", set()),  # No English
        ("पूजा और प्रार्थना में शामिल होना", set()),  # No English
        ("एक सिंपल और सादा way में", {"way"}),  # sिंपल is loanword too
    ]

    true_positives = 0
    false_positives = 0
    false_negatives = 0

    for text, known_english in test_set:
        result = cleanup_asr_output(text)
        detected_words = {w for w, _ in result["english_words"]}

        tp = len(detected_words & known_english)
        fp = len(detected_words - known_english)
        fn = len(known_english - detected_words)

        true_positives += tp
        false_positives += fp
        false_negatives += fn

    precision = true_positives / max(true_positives + false_positives, 1)
    recall = true_positives / max(true_positives + false_negatives, 1)
    f1 = 2 * precision * recall / max(precision + recall, 0.001)

    print(f"  Test set: {len(test_set)} sentences")
    print(f"  True Positives:  {true_positives}")
    print(f"  False Positives: {false_positives}")
    print(f"  False Negatives: {false_negatives}")
    print(f"  Precision: {precision:.3f}")
    print(f"  Recall:    {recall:.3f}")
    print(f"  F1 Score:  {f1:.3f}")
    print()
    if false_positives > 0:
        print(f"  ⚠ False positives: system sometimes over-detects English words.")
        print(f"    Sanskrit-origin words with English-sounding suffixes can trigger")
        print(f"    the phonetic heuristic layer.")
    if false_negatives > 0:
        print(f"  ⚠ False negatives: some English words not in our dictionary")
        print(f"    are missed, especially informal/slang terms.")


def demo():
    """
    Full Q2 demo covering:
    - Number normalization with real examples (Q2a)
    - English word detection with precision/recall (Q2b)
    - Where each operation helps vs hurts
    - WER impact analysis
    """
    print("=" * 70)
    print("Q2: ASR CLEANUP PIPELINE — DEMO")
    print("=" * 70)

    # ── Load real pretrained Whisper outputs ──
    sample_data = load_sample_outputs()
    if sample_data:
        print(f"\n─── Real Pretrained Whisper Outputs ({len(sample_data)} pairs) ───\n")
        for pair in sample_data[:8]:
            ref = pair["reference"]
            raw = pair["pretrained_output"]
            result = cleanup_asr_output(raw)

            wer_raw = compute_wer_simple(ref, raw)
            wer_cleaned = compute_wer_simple(ref, result["number_normalized"])
            delta = wer_cleaned - wer_raw

            marker = "↓" if delta < -0.001 else "→" if abs(delta) < 0.001 else "↑"
            print(f"  [{pair['segment_id']}]")
            print(f"    REF:     {ref[:80]}")
            print(f"    RAW ASR: {raw[:80]}")
            print(f"    CLEANED: {result['number_normalized'][:80]}")
            if result["english_words"]:
                words = [f"{w}({m})" for w, m in result["english_words"]]
                print(f"    ENGLISH: {words}")
            print(f"    WER:     {wer_raw:.3f} → {wer_cleaned:.3f} {marker}")
            print(f"    NOTE:    {pair['notes']}")
            print()
    else:
        print("\n  ⚠ No real data found at data/q2_whisper_outputs.json")
        print("    Run `python cleanup_pipeline.py --audio data/clips/` to generate.\n")

    # ── Number Normalization (Q2a) with 4-5 examples ──
    print("\n─── Q2a: Number Normalization — Before/After ───\n")
    number_examples = [
        # 4-5 correct conversions
        ("मेरे पास दो सौ पचास रुपये हैं", "Number words → digits (compound)"),
        ("पच्चीस लोग आए थे", "Single number word → digits"),
        ("एक हज़ार दो सौ रुपये", "Compound number with magnitude"),
        ("उसने दस में से नौ सही किए", "Multiple numbers in sentence"),
        ("तीन सौ चौवन चीजें थीं", "Three-word compound number"),
    ]
    for raw, note in number_examples:
        cleaned = normalize_numbers(raw)
        changed = cleaned != raw
        marker = "✓ CHANGED" if changed else "  (same)"
        print(f"  {marker}")
        print(f"    RAW:     {raw}")
        print(f"    CLEANED: {cleaned}")
        print(f"    NOTE:    {note}")
        print()

    # 2-3 edge cases with judgment calls
    print("  ── Edge Cases (judgment calls) ──\n")
    edge_cases = [
        ("दो-चार बातें करनी थीं",
         "KEEP: 'दो-चार' is idiomatic ('a few'), not literal 2-4"),
        ("तीन-चार दिन लगेंगे",
         "KEEP: idiomatic usage meaning 'a few days'"),
        ("वो सौ फ़ीसदी सही है",
         "CONVERT: 'सौ' here is literal 100, not idiomatic"),
    ]
    for raw, note in edge_cases:
        cleaned = normalize_numbers(raw)
        changed = cleaned != raw
        marker = "✓ CHANGED" if changed else "✓ KEPT"
        print(f"  {marker}")
        print(f"    RAW:     {raw}")
        print(f"    CLEANED: {cleaned}")
        print(f"    REASON:  {note}")
        print()

    # ── English Word Detection (Q2b) ──
    print("\n─── Q2b: English Word Detection — Tagged Output ───\n")
    en_examples = [
        "मेरा इंटरव्यू बहुत अच्छा गया और मुझे जॉब मिल गई",
        "यह problem solve नहीं हो रहा",
        "उसने presentation दी और सबने तारीफ की",
        "जी feedback मिलने पर सुधार करना",
    ]
    for text in en_examples:
        result = cleanup_asr_output(text)
        if result["english_words"]:
            detected_str = [f"{w}({m})" for w, m in result["english_words"]]
            print(f"  IN:  {text}")
            print(f"  OUT: {result['english_tagged']}")
            print(f"  DET: {', '.join(detected_str)}")
            print()

    # ── English detection accuracy measurement (Gap 5) ──
    measure_english_detection_accuracy()

    # ── Where cleanup helps vs hurts ──
    print("\n─── Where Each Operation Helps vs Hurts ───\n")
    print("  NUMBER NORMALIZATION:")
    print("    HELPS:")
    print("      ✓ Reduces WER when reference uses digits (e.g. 250 vs दो सौ पचास)")
    print("      ✓ Consistent format for downstream number extraction")
    print("    HURTS:")
    print("      ⚠ Increases WER if reference keeps number words")
    print("      ⚠ Idiom detection may miss ambiguous cases")
    print()
    print("  ENGLISH DETECTION:")
    print("    HELPS:")
    print("      ✓ Enables script normalization (feedback → फीडबैक)")
    print("      ✓ Supports downstream NLP that handles code-switching")
    print("      ✓ Identifies words needing special pronunciation handling")
    print("    HURTS:")
    print("      ⚠ Sanskrit-origin words may trigger false positives")
    print("      ⚠ Cannot detect English words with Devanagari-native patterns")

    # ── WER Impact ──
    print("\n─── WER Impact Analysis ───\n")
    pairs = [
        ("मेरे पास 250 रुपये हैं",     "मेरे पास दो सौ पचास रुपये हैं"),
        ("25 लोग आए थे",              "पच्चीस लोग आए थे"),
        ("दो-चार बातें करनी थीं",      "दो-चार बातें करनी थीं"),
    ]
    for ref, raw in pairs:
        cleaned = normalize_numbers(raw)
        wer_before = compute_wer_simple(ref, raw)
        wer_after  = compute_wer_simple(ref, cleaned)
        delta = wer_after - wer_before
        marker = "↓ IMPROVED" if delta < 0 else "→ SAME" if delta == 0 else "↑ WORSENED"
        print(f"  REF:     {ref}")
        print(f"  RAW:     {raw}")
        print(f"  CLEANED: {cleaned}")
        print(f"  WER:     {wer_before:.3f} → {wer_after:.3f} ({marker})")
        print()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="ASR Cleanup Pipeline")
    parser.add_argument("--audio", help="Path to clips directory")
    parser.add_argument("--trans", default="data/transcriptions",
                        help="Path to transcriptions directory")
    args = parser.parse_args()

    if args.audio:
        run_on_segments(args.audio, args.trans)
    else:
        demo()

