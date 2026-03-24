"""
train.py — Step 4: Model Training
===================================

Fine-tunes openai/whisper-small on the processed Hindi dataset using
HuggingFace Transformers Seq2Seq training loop.

Architecture & Hyperparameter Rationale
---------------------------------------
* **Whisper-small (244M params)**: The smallest multilingual Whisper variant
  that still has strong Hindi coverage.  Balances quality with single-GPU
  trainability.

* **Batch 16 + gradient_accumulation 2 → effective 32**:
  Fills a 16 GB GPU without OOM while providing stable gradient estimates.

* **Learning rate 1e-5**:
  Much lower than the usual 1e-4 because we fine-tune from a well-
  pretrained checkpoint.  A higher LR risks catastrophic forgetting of
  Whisper's general speech representations.

* **Warmup 500 steps**:
  Prevents large early-training updates from destabilising the pretrained
  weights.  Allows the optimizer to calibrate its second-moment estimates.

* **Max 4000 steps (~23 epochs at batch 32 over ~5500 samples)**:
  Provides enough passes for convergence on ~10 hrs of speech without
  overfitting.

* **fp16 = True (if CUDA)**:
  Halves VRAM usage and doubles throughput; essential for Whisper-small
  on a single consumer GPU.

* **Gradient checkpointing**:
  Trades ~20% speed for ~40% memory savings.  Enables larger effective
  batch sizes.

* **predict_with_generate = True**:
  Required for seq2seq models — ensures eval uses autoregressive
  decoding, not teacher-forced logits.
"""

import torch
import numpy as np
import evaluate
from dataclasses import dataclass
from typing import Any, Dict, List, Union
from pathlib import Path

from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
from datasets import Dataset, Audio

from config import (
    MODEL_ID, LANGUAGE, TASK,
    TRAIN_BATCH, EVAL_BATCH, GRAD_ACCUM,
    LEARNING_RATE, WARMUP_STEPS, MAX_STEPS,
    EVAL_STEPS, SAVE_STEPS, LOG_STEPS, GEN_MAX_LEN,
    FINETUNED_DIR, FINAL_MODEL, TARGET_SR,
)


# ═══════════════════════════════════════════════════════════════
# Model & processor init
# ═══════════════════════════════════════════════════════════════

def load_model_and_processor():
    """
    Load Whisper-small model and processor, configured for Hindi
    transcription.

    Returns
    -------
    model, processor
    """
    processor = WhisperProcessor.from_pretrained(
        MODEL_ID, language=LANGUAGE, task=TASK
    )
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID)

    # Set forced decoder IDs for Hindi transcription
    model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(
        language=LANGUAGE, task=TASK
    )
    model.config.suppress_tokens = []

    return model, processor


# ═══════════════════════════════════════════════════════════════
# Dataset preparation
# ═══════════════════════════════════════════════════════════════

def prepare_hf_dataset(samples: list[dict], processor) -> Dataset:
    """
    Convert list of sample dicts into a HuggingFace Dataset with
    input_features and labels ready for Whisper training.

    Parameters
    ----------
    samples   : list[dict] — each with 'audio' path and 'text'
    processor : WhisperProcessor

    Returns
    -------
    Dataset with 'input_features' and 'labels' columns
    """
    ds = Dataset.from_dict({
        "audio": [s["audio"] for s in samples],
        "text":  [s["text"]  for s in samples],
    })
    ds = ds.cast_column("audio", Audio(sampling_rate=TARGET_SR))

    def prepare_fn(batch):
        audio_array = batch["audio"]["array"]
        input_feat = processor(
            audio_array, sampling_rate=TARGET_SR, return_tensors="pt"
        ).input_features[0]
        labels = processor.tokenizer(batch["text"]).input_ids
        batch["input_features"] = input_feat
        batch["labels"] = labels
        return batch

    ds = ds.map(prepare_fn, remove_columns=ds.column_names)
    return ds


# ═══════════════════════════════════════════════════════════════
# Data collator
# ═══════════════════════════════════════════════════════════════

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """
    Pads input features and labels to the longest sequence in the batch.

    * Input features are padded by the feature extractor.
    * Labels are padded by the tokenizer, with pad positions set to -100
      so they are ignored by the cross-entropy loss.
    * If the tokenizer prepends a BOS token, it is stripped to avoid
      double BOS in the decoder.
    """
    processor: Any

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Pad input features
        input_features = [
            {"input_features": f["input_features"]} for f in features
        ]
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )

        # Pad labels
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(
            label_features, return_tensors="pt"
        )
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # Strip BOS if present
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


# ═══════════════════════════════════════════════════════════════
# WER metric
# ═══════════════════════════════════════════════════════════════

def build_compute_metrics(processor):
    """
    Build a compute_metrics function for the Trainer.

    Uses the `evaluate` library's WER implementation, which handles
    tokenization-level alignment automatically.
    """
    wer_metric = evaluate.load("wer")

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids

        # Replace -100 with pad token id for decoding
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

        pred_str = processor.tokenizer.batch_decode(
            pred_ids, skip_special_tokens=True
        )
        label_str = processor.tokenizer.batch_decode(
            label_ids, skip_special_tokens=True
        )

        wer = wer_metric.compute(predictions=pred_str, references=label_str)
        return {"wer": wer}

    return compute_metrics


# ═══════════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════════

def train(train_samples: list[dict], eval_samples: list[dict]):
    """
    Fine-tune Whisper-small on the provided Hindi samples.

    Parameters
    ----------
    train_samples : list[dict] — training set (audio path + text)
    eval_samples  : list[dict] — evaluation set

    Returns
    -------
    trainer : Seq2SeqTrainer (trained)
    """
    model, processor = load_model_and_processor()

    print("Preparing training dataset...")
    train_ds = prepare_hf_dataset(train_samples, processor)

    print("Preparing evaluation dataset...")
    eval_ds = prepare_hf_dataset(eval_samples, processor)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(FINETUNED_DIR),
        per_device_train_batch_size=TRAIN_BATCH,
        per_device_eval_batch_size=EVAL_BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        warmup_steps=WARMUP_STEPS,
        max_steps=MAX_STEPS,
        gradient_checkpointing=True,
        fp16=torch.cuda.is_available(),
        evaluation_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_steps=SAVE_STEPS,
        logging_steps=LOG_STEPS,
        predict_with_generate=True,
        generation_max_length=GEN_MAX_LEN,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        push_to_hub=False,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DataCollatorSpeechSeq2SeqWithPadding(processor),
        compute_metrics=build_compute_metrics(processor),
        tokenizer=processor.feature_extractor,
    )

    print("Starting training...")
    trainer.train()

    # Save final model
    trainer.save_model(str(FINAL_MODEL))
    processor.save_pretrained(str(FINAL_MODEL))
    print(f"✓ Model saved to {FINAL_MODEL}")

    return trainer


# ═══════════════════════════════════════════════════════════════
# CLI entry
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import json, argparse

    parser = argparse.ArgumentParser(description="Fine-tune Whisper-small on Hindi")
    parser.add_argument("--samples-json", required=True,
                        help="Path to JSON file with train/eval samples")
    parser.add_argument("--eval-split", type=float, default=0.1,
                        help="Fraction of data for evaluation")
    args = parser.parse_args()

    with open(args.samples_json) as f:
        all_samples = json.load(f)

    split_idx = int(len(all_samples) * (1 - args.eval_split))
    train_samples = all_samples[:split_idx]
    eval_samples  = all_samples[split_idx:]
    print(f"Train: {len(train_samples)} | Eval: {len(eval_samples)}")

    train(train_samples, eval_samples)
