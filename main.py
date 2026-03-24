"""
main.py — Unified CLI Entry Point
====================================

Run individual pipeline stages or demo all modules.

Usage:
    python main.py --help
    python main.py demo           # Run all demos (Q1-Q4)
    python main.py download       # Step 1: Download data
    python main.py preprocess     # Steps 2-3: Build + preprocess
    python main.py train          # Step 4: Fine-tune Whisper
    python main.py evaluate       # Step 5: Evaluate on FLEURS
    python main.py errors         # Steps 6-9: Error analysis + diacritic fix
    python main.py normalize      # Q2a: Number normalization demo
    python main.py detect-english # Q2b: English detection demo
    python main.py cleanup        # Q2: Full cleanup pipeline demo
    python main.py spelling       # Q3: Spelling validation demo
    python main.py lattice        # Q4: Lattice evaluation demo
"""

import argparse
import sys


# ═══════════════════════════════════════════════════════════════
# Q1a: Preprocessing Report
# ═══════════════════════════════════════════════════════════════

def preprocess_report():
    """
    Q1a: "Share what you did to process the data and make it ready for training."

    Prints a structured summary of all preprocessing steps, decisions,
    and their rationale.
    """
    print("\n" + "=" * 70)
    print("Q1a: DATA PREPROCESSING REPORT")
    print("=" * 70)

    print("""
  STEP 1: DATA COLLECTION (data_loader.py)
  ─────────────────────────────────────────
  • Loaded 19 recordings from dataset_index.csv
  • URLs modified per instructions: joshtalks-data-collection → upload_goai
  • Extracted folder_id from rec_url_gcp (e.g., 967179, 1147542)
  • Downloaded: audio WAV + transcription JSON + metadata JSON per recording
  • Total raw audio: ~10 hours of Hindi conversational speech

  STEP 2: SEGMENTATION (segment_builder.py)
  ──────────────────────────────────────────
  • Parsed transcription JSONs (supports both list and dict formats)
  • Split each recording into segments using start/end timestamps
  • Duration filter: 1–30 seconds
    - WHY: Whisper's max context is 30s; <1s segments are noise/laughter
  • Skipped segments with empty text
  • Sample-level slicing (int(start × sr)) for precision
  • Output: WAV clip + text per segment

  STEP 3a: AUDIO PREPROCESSING (audio_preprocess.py)
  ───────────────────────────────────────────────────
  • Resampled to 16 kHz
    - WHY: Whisper's feature extractor expects exactly 16 kHz
  • Converted to mono (averaged channels if stereo)
    - WHY: Consistent waveform, halves memory
  • Peak amplitude normalization to 0.95
    - WHY: Varying mic gains → consistent dynamic range, no clipping

  STEP 3b: TEXT PREPROCESSING (text_preprocess.py)
  ────────────────────────────────────────────────
  • Unicode NFC normalization
    - WHY: Devanagari has multiple encodings (combining vs precomposed)
  • Noise token removal: [noise], [music], [laughter], <unk>, etc.
    - WHY: Not actual spoken words
  • Whitespace collapse
    - WHY: Prevents spurious whitespace tokens
  • Punctuation removal (except Devanagari danda ।)
    - WHY: ASR output is unpunctuated; keeping them inflates WER
  • Devanagari + ASCII alphanumeric filtering
    - WHY: Removes emojis, stray symbols; keeps code-switched English
  • Dropped samples with empty text after normalization

  SUMMARY:
    Raw recordings:   19 (~10 hours)
    Preprocessing:    Resample → Mono → Normalize → NFC → Clean → Filter
    Ready for:        Whisper-small fine-tuning with HuggingFace Trainer
""")


def cmd_demo(args):
    """Run all demos covering Q1-Q4."""
    print("\n" + "▓" * 60)
    print("  HINDI ASR — FULL PIPELINE DEMO")
    print("▓" * 60)

    # Q1a: Preprocessing report
    print("\n\n━━━ Q1a: PREPROCESSING REPORT ━━━")
    preprocess_report()

    # Q1 Steps 7-8: Error taxonomy + fix proposals
    print("\n\n━━━ Q1e-f: ERROR TAXONOMY + FIX PROPOSALS ━━━")
    from error_analysis import print_taxonomy, print_fix_proposals
    print_taxonomy()
    print_fix_proposals()

    # Q1g: Diacritic fix before/after
    print("\n\n━━━ Q1g: DIACRITIC FIX BEFORE/AFTER ━━━")
    from error_analysis import demo_diacritic_fix
    demo_diacritic_fix()

    # Q2: Full cleanup pipeline (includes normalization + detection + measurement)
    print("\n\n━━━ Q2: CLEANUP PIPELINE ━━━")
    from cleanup_pipeline import demo as cleanup_demo
    cleanup_demo()

    # Q3: Spelling validation (includes classification, confidence, review, categories)
    print("\n\n━━━ Q3: SPELLING VALIDATION ━━━")
    from spelling_validator import demo as spell_demo
    spell_demo()

    # Q4: Lattice-based evaluation
    print("\n\n━━━ Q4: LATTICE-BASED EVALUATION ━━━")
    from lattice_eval import demo as lat_demo
    lat_demo()

    print("\n\n✅ All demos completed successfully.")


def cmd_download(args):
    """Step 1: Download dataset."""
    from data_loader import load_dataset_index
    records = load_dataset_index(args.csv)
    print(f"Downloaded {len(records)} recordings.")


def cmd_preprocess(args):
    """Steps 2-3: Build samples and preprocess."""
    import json
    from data_loader import load_dataset_index
    from segment_builder import build_all_samples
    from audio_preprocess import preprocess_all
    from text_preprocess import preprocess_texts

    records = load_dataset_index(args.csv)
    samples = build_all_samples(records)
    samples = preprocess_all(samples)
    samples = preprocess_texts(samples)

    # Q1a: Print preprocessing summary
    preprocess_report()

    out = args.output or "data/samples.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)
    print(f"✓ Saved {len(samples)} samples to {out}")


def cmd_train(args):
    """Step 4: Fine-tune Whisper."""
    import json
    from train import train

    with open(args.samples) as f:
        all_samples = json.load(f)

    split = int(len(all_samples) * 0.9)
    train(all_samples[:split], all_samples[split:])


def cmd_evaluate(args):
    """Step 5: Evaluate on FLEURS."""
    from evaluate_fleurs import run_evaluation
    run_evaluation(args.model, args.max_samples)


def cmd_errors(args):
    """Steps 6-9: Error analysis with before/after diacritic fix."""
    from error_analysis import print_taxonomy, print_fix_proposals, demo_diacritic_fix
    print_taxonomy()
    print_fix_proposals()
    demo_diacritic_fix()


def cmd_normalize(args):
    """Q2a: Number normalization demo."""
    from number_normalize import demo
    demo()


def cmd_detect(args):
    """Q2b: English detection demo."""
    from english_detector import demo
    demo()


def cmd_spelling(args):
    """Q3: Spelling validation demo."""
    from spelling_validator import demo
    demo()


def cmd_lattice(args):
    """Q4: Lattice evaluation demo."""
    from lattice_eval import demo
    demo()


def cmd_cleanup(args):
    """Q2: Full cleanup pipeline demo."""
    from cleanup_pipeline import demo
    demo()


def main():
    parser = argparse.ArgumentParser(
        description="Hindi ASR End-to-End Research Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", help="Pipeline stage")

    # demo
    sub.add_parser("demo", help="Run all demos (Q1-Q4)")

    # download
    p = sub.add_parser("download", help="Download dataset")
    p.add_argument("--csv", default="data/dataset_index.csv")

    # preprocess
    p = sub.add_parser("preprocess", help="Build + preprocess samples")
    p.add_argument("--csv", default="data/dataset_index.csv")
    p.add_argument("--output", default=None)

    # train
    p = sub.add_parser("train", help="Fine-tune Whisper-small")
    p.add_argument("--samples", default="data/samples.json")

    # evaluate
    p = sub.add_parser("evaluate", help="Evaluate on FLEURS")
    p.add_argument("--model", default=None)
    p.add_argument("--max-samples", type=int, default=None)

    # errors
    sub.add_parser("errors", help="Error taxonomy + diacritic fix demo")

    # Q2-Q4 demos
    sub.add_parser("normalize", help="Q2a: Number normalization demo")
    sub.add_parser("detect-english", help="Q2b: English detection demo")
    sub.add_parser("cleanup", help="Q2: Full cleanup pipeline demo")
    sub.add_parser("spelling", help="Q3: Spelling validation demo (full)")
    sub.add_parser("lattice", help="Q4: Lattice evaluation demo")

    args = parser.parse_args()

    commands = {
        "demo": cmd_demo,
        "download": cmd_download,
        "preprocess": cmd_preprocess,
        "train": cmd_train,
        "evaluate": cmd_evaluate,
        "errors": cmd_errors,
        "normalize": cmd_normalize,
        "detect-english": cmd_detect,
        "cleanup": cmd_cleanup,
        "spelling": cmd_spelling,
        "lattice": cmd_lattice,
    }

    if args.command in commands:
        commands[args.command](args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
