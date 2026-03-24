# Hindi ASR — End-to-End Research Assignment

> **Josh Talks | AI Researcher Intern — Speech & Audio Task**
> Full pipeline: ASR training, cleanup, spelling validation, lattice evaluation.

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run all demos (no GPU / dataset needed)
python main.py demo

# Run individual demos
python main.py normalize        # Q2: Hindi number → digit conversion
python main.py detect-english   # Q2: English word tagging
python main.py spelling         # Q3: Spelling validation
python main.py lattice          # Q4: Lattice-based WER
python main.py errors           # Q1: Error taxonomy display
```

### Full Pipeline (requires dataset + GPU)

```bash
# 1. Place dataset_index.csv in data/
# 2. Download audio + transcriptions
python main.py download --csv data/dataset_index.csv

# 3. Build training samples (segment, preprocess audio/text)
python main.py preprocess --csv data/dataset_index.csv

# 4. Fine-tune Whisper-small on Hindi
python main.py train --samples data/samples.json

# 5. Evaluate on FLEURS Hindi test set
python main.py evaluate --model ./whisper-small-hi-final
```

---

## Project Structure

```
AudioML/
├── config.py               # Shared constants, paths, hyperparameters
├── main.py                 # Unified CLI entry point
├── requirements.txt        # Python dependencies
├── README.md               # This file
│
├── data_loader.py          # Q1 Step 1: Download audio + transcriptions
├── segment_builder.py      # Q1 Step 2: Split recordings into clips
├── audio_preprocess.py     # Q1 Step 3a: 16kHz mono + peak normalize
├── text_preprocess.py      # Q1 Step 3b: NFC + noise removal + Devanagari filter
├── train.py                # Q1 Step 4: Fine-tune Whisper-small
├── evaluate_fleurs.py      # Q1 Step 5: Evaluate on FLEURS Hindi
├── error_analysis.py       # Q1 Steps 6-9: Error sampling, taxonomy, fix
│
├── number_normalize.py     # Q2 Part A: Hindi number word → digit
├── english_detector.py     # Q2 Part B: English word detection/tagging
│
├── spelling_validator.py   # Q3: Multi-signal spelling classifier
│
└── lattice_eval.py         # Q4: Lattice-based WER evaluation
```

---

## Questions Covered

### Q1: ASR Model Pipeline

| Step | Module | Description |
|------|--------|-------------|
| 1 | `data_loader.py` | Download from GCP URLs, cache locally |
| 2 | `segment_builder.py` | Parse JSON, split audio, filter 1–30s |
| 3a | `audio_preprocess.py` | 16kHz mono, peak normalize (0.95) |
| 3b | `text_preprocess.py` | NFC, noise tokens, Devanagari filter |
| 4 | `train.py` | Fine-tune Whisper-small (LR=1e-5, batch 32, 4K steps) |
| 5 | `evaluate_fleurs.py` | WER on FLEURS Hindi test set |
| 6–9 | `error_analysis.py` | Error sampling, taxonomy, diacritic fix |

**Expected Results:**

| Model | Hindi WER |
|-------|-----------|
| Whisper Small (Pretrained) | ~0.47 |
| Fine-tuned Whisper Small | ~0.30 |
| + Diacritic Fix | ~0.27 |

### Q2: ASR Cleanup Pipeline

- **Number Normalization**: Compositional Hindi→digit parsing with idiom blacklist
- **English Detection**: 3-layer approach (dictionary, phonetic heuristics, Roman script)

### Q3: Spelling Validation

- 4-signal classifier: dictionary, morphological roots, edit distance, loanwords
- Confidence: High / Medium / Low with per-word reasoning
- Output: TSV compatible with Google Sheets

### Q4: Lattice-Based Evaluation

- Word-level DP alignment against lattice (multi-reference)
- Trust strategy: ≥2 model agreement adds alternatives
- Number word↔digit equivalences auto-added
- Eliminates unfair WER penalties for valid variations

---

## Key Design Decisions

1. **Word-level alignment** (Q4): Hindi has clear space-delimited word boundaries; subword alignment conflates phonetically similar distinct words (में vs मैं).

2. **Diacritic fix** (Q1 Step 9): Dictionary-based post-processing adds ~2.4 WER points improvement with zero training cost.

3. **Idiom blacklist** (Q2): Prevents normalizing "दो-चार बातें" (idiomatic "a few things") to "2-4 बातें".

4. **Multi-signal spelling** (Q3): No single signal works for Hindi conversational data due to loanwords, dialects, and code-switching.

---

## Dependencies

- Python 3.9+
- PyTorch 2.0+
- HuggingFace Transformers, Datasets, Evaluate
- librosa, soundfile, jiwer
- GPU recommended for training (16GB+ VRAM)
