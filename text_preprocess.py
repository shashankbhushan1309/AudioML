"""
text_preprocess.py — Step 3b: Text Preprocessing
==================================================

Text normalization for Hindi Devanagari transcripts.  Every step is
designed to produce clean, consistent labels for Whisper fine-tuning.

Step-by-step reasoning
----------------------

1. **Unicode NFC normalization**
   Several Devanagari characters have multiple valid Unicode encodings.
   For example, the nukta (e.g. ड़) can be represented as a single
   codepoint or as ड + combining nukta.  NFC collapses these to the
   canonical composed form so the tokenizer sees consistent sequences.

2. **Noise / annotation token removal**
   ASR transcription guidelines often include markers like [noise],
   [music], [laughter], <unk>.  These do not correspond to actual spoken
   words and must be stripped before training.

3. **Whitespace collapse**
   Multiple spaces, tabs, or newlines are collapsed to a single space.
   This prevents the tokenizer from generating spurious whitespace tokens.

4. **Punctuation removal**
   Standalone punctuation marks (comma, period, quotes, etc.) are removed.
   Hindi ASR output is typically unpunctuated; keeping punctuation in
   references would inflate WER by penalising the model for not predicting
   punctuation.  The Devanagari danda (।) is optionally preserved.

5. **Devanagari-only filtering**
   After removing noise and punctuation, we keep only:
   - Devanagari characters (U+0900–U+097F)
   - Devanagari digits (U+0966–U+096F)
   - ASCII letters/digits (for code-switched English words)
   - Spaces
   Everything else (emojis, other scripts, stray symbols) is dropped.
"""

import re
import unicodedata


# ═══════════════════════════════════════════════════════════════
# Noise tokens to strip
# ═══════════════════════════════════════════════════════════════

NOISE_TOKENS = frozenset({
    "[noise]", "[music]", "[laughter]", "[silence]",
    "<unk>", "[UNK]", "***", "[inaudible]", "[crosstalk]",
})


# ═══════════════════════════════════════════════════════════════
# Main normaliser
# ═══════════════════════════════════════════════════════════════

def normalize_text(text: str) -> str:
    """
    Apply the full normalisation pipeline to a Hindi transcription string.

    Parameters
    ----------
    text : str — raw transcription text

    Returns
    -------
    str — normalised text ready for tokenisation
    """
    # 1. Unicode NFC normalization
    text = unicodedata.normalize("NFC", text)

    # 2. Remove noise/annotation tokens
    for tok in NOISE_TOKENS:
        text = text.replace(tok, " ")

    # 3. Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # 4. Remove standalone punctuation (preserve Devanagari danda ।)
    text = re.sub(r'[!"#$%&\'()*+,\-./:;<=>?@\[\\\]^_`{|}~]', "", text)

    # 5. Keep only Devanagari + ASCII alphanumeric + spaces
    text = re.sub(r"[^\u0900-\u097F\u0966-\u096F a-zA-Z0-9]", "", text)

    return text.strip()


def normalize_batch(texts: list[str]) -> list[str]:
    """Apply normalize_text to a list of strings."""
    return [normalize_text(t) for t in texts]


# ═══════════════════════════════════════════════════════════════
# Convenience: apply to sample dicts
# ═══════════════════════════════════════════════════════════════

def preprocess_texts(samples: list[dict]) -> list[dict]:
    """
    Normalize the 'text' field of each sample dict in-place.

    Removes samples whose text becomes empty after normalization
    (these would be label-less training examples).

    Parameters
    ----------
    samples : list[dict] — each must have a 'text' key

    Returns
    -------
    list[dict] — filtered samples with normalised text
    """
    cleaned = []
    for s in samples:
        norm = normalize_text(s["text"])
        if norm:  # skip empty after normalisation
            new_s = dict(s)
            new_s["text"] = norm
            cleaned.append(new_s)
    dropped = len(samples) - len(cleaned)
    if dropped:
        print(f"  ℹ Dropped {dropped} samples with empty text after normalisation")
    print(f"✓ Normalised text for {len(cleaned)} samples")
    return cleaned


# ═══════════════════════════════════════════════════════════════
# CLI entry
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Quick demo
    test_cases = [
        "  मैं   घर   जा   रहा   हूँ  [noise]  ",
        "उसने [laughter] कहा कि ***",
        "यह 'किताब' बहुत (अच्छी) है!",
        "मेरा interview हुआ",
    ]
    for t in test_cases:
        print(f"IN : {t!r}")
        print(f"OUT: {normalize_text(t)!r}\n")
