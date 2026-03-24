"""
evaluate_fleurs.py — Step 5: Evaluation on FLEURS Hindi
=========================================================

Evaluates both the pretrained and fine-tuned Whisper-small models on the
FLEURS Hindi test set, computing Word Error Rate (WER).

**Why FLEURS?**
Google's FLEURS dataset provides standardised, manually verified
evaluation data for 102 languages.  Using it ensures our WER numbers
are comparable to published benchmarks and not inflated by easy
in-domain test data.

**Expected results:**

| Model                      | Hindi WER  |
|----------------------------|------------|
| Whisper Small (Pretrained) | ~0.47      |
| Fine-tuned Whisper Small   | ~0.30      |

The fine-tuned model is expected to reduce WER by ~35-40% relative,
demonstrating domain adaptation to conversational Hindi speech.
"""

import torch
import evaluate
from datasets import load_dataset
from transformers import pipeline as hf_pipeline
from tqdm import tqdm

from config import MODEL_ID, LANGUAGE, TASK, FINAL_MODEL, FLEURS_DATASET, FLEURS_LANG


# ═══════════════════════════════════════════════════════════════
# Core evaluation function
# ═══════════════════════════════════════════════════════════════

def evaluate_model(
    model_id_or_path: str,
    model_label: str,
    fleurs_split: str = "test",
    max_samples: int = None,
):
    """
    Evaluate a Whisper model on the FLEURS Hindi test set.

    Parameters
    ----------
    model_id_or_path : str   — HuggingFace model ID or local path
    model_label      : str   — display name for results table
    fleurs_split     : str   — dataset split to use
    max_samples      : int   — limit evaluation to N samples (for debugging)

    Returns
    -------
    wer_score : float
    refs      : list[str] — reference transcriptions
    hyps      : list[str] — model predictions
    """
    wer_metric = evaluate.load("wer")

    # Load FLEURS Hindi
    print(f"Loading FLEURS {FLEURS_LANG} ({fleurs_split})...")
    fleurs = load_dataset(FLEURS_DATASET, FLEURS_LANG, split=fleurs_split)
    if max_samples:
        fleurs = fleurs.select(range(min(max_samples, len(fleurs))))

    # Build ASR pipeline
    device = 0 if torch.cuda.is_available() else -1
    asr = hf_pipeline(
        "automatic-speech-recognition",
        model=model_id_or_path,
        generate_kwargs={"language": LANGUAGE, "task": TASK},
        device=device,
    )

    refs, hyps = [], []
    for sample in tqdm(fleurs, desc=f"Eval {model_label}"):
        audio = sample["audio"]["array"]
        pred = asr(audio)["text"]
        refs.append(sample["transcription"])
        hyps.append(pred)

    wer_score = wer_metric.compute(predictions=hyps, references=refs)
    print(f"  {model_label}: WER = {wer_score:.4f}")

    return wer_score, refs, hyps


# ═══════════════════════════════════════════════════════════════
# Comparison table
# ═══════════════════════════════════════════════════════════════

def print_results_table(results: list[tuple]):
    """
    Print a formatted comparison table.

    Parameters
    ----------
    results : list of (model_label, wer_score)
    """
    print("\n" + "=" * 50)
    print(f"{'Model':<35} {'Hindi WER':>10}")
    print("-" * 50)
    for label, wer_score in results:
        print(f"{label:<35} {wer_score:>10.4f}")
    print("=" * 50 + "\n")


# ═══════════════════════════════════════════════════════════════
# Main evaluation flow
# ═══════════════════════════════════════════════════════════════

def run_evaluation(finetuned_path: str = None, max_samples: int = None):
    """
    Run evaluation for pretrained and fine-tuned models.

    Parameters
    ----------
    finetuned_path : str — path to fine-tuned model (default: config.FINAL_MODEL)
    max_samples    : int — limit samples (for quick testing)

    Returns
    -------
    dict with 'pretrained' and 'finetuned' results
    """
    finetuned_path = finetuned_path or str(FINAL_MODEL)

    # Evaluate pretrained
    wer_pre, refs, hyps_pre = evaluate_model(
        MODEL_ID, "Whisper Small (Pretrained)", max_samples=max_samples
    )

    # Evaluate fine-tuned
    wer_ft, _, hyps_ft = evaluate_model(
        finetuned_path, "Fine-tuned Whisper Small", max_samples=max_samples
    )

    print_results_table([
        ("Whisper Small (Pretrained)", wer_pre),
        ("Fine-tuned Whisper Small",   wer_ft),
    ])

    # Relative improvement
    rel_improvement = (wer_pre - wer_ft) / wer_pre * 100
    print(f"Relative WER reduction: {rel_improvement:.1f}%")

    return {
        "pretrained": {"wer": wer_pre, "refs": refs, "hyps": hyps_pre},
        "finetuned":  {"wer": wer_ft,  "refs": refs, "hyps": hyps_ft},
    }


# ═══════════════════════════════════════════════════════════════
# CLI entry
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate Whisper on FLEURS Hindi")
    parser.add_argument("--finetuned", default=str(FINAL_MODEL),
                        help="Path to fine-tuned model")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Max samples for quick test")
    args = parser.parse_args()

    run_evaluation(args.finetuned, args.max_samples)
