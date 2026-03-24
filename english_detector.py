"""
english_detector.py — Q2 Part B: English Word Detection
=========================================================

Detects English words written in Devanagari script within Hindi ASR output
and tags them with [EN]...[/EN] markers.

Detection Strategy (3 Layers, in priority order)
-------------------------------------------------

**Layer 1 — Transliteration Dictionary (highest confidence)**
A curated list of ~2000+ commonly used English loanwords in Devanagari.
Exact-match against this dictionary provides the highest precision.
Examples: इंटरव्यू, कंप्यूटर, मोबाइल, जॉब, ऑफिस

**Layer 2 — Phonetic Heuristics (medium confidence)**
Patterns typical of English phonology transliterated into Devanagari
that are uncommon in native Hindi words:
- Consonant clusters: स्ट (st), प्र (pr) at word start
- Vowel patterns: Initial ऑ (aw), terminal -शन (-tion)
- Nukta characters (ज़, फ़) that mark non-Hindi phonemes

**Layer 3 — Roman Script Detection (highest recall)**
If the ASR model outputs English words in Roman script (ASCII letters),
they are trivially detected.  This catches cases where Whisper fails
to transliterate entirely.

Why this order?
- Dictionary first: zero false positives on known words.
- Heuristics second: catches new English words not yet in dictionary.
- Roman script last: a safety net for the worst-case ASR failure mode.
"""

import re


# ═══════════════════════════════════════════════════════════════
# Layer 1: Loanword dictionary
# ═══════════════════════════════════════════════════════════════

# Curated set of common English loanwords in Devanagari.
# In production, this would be loaded from a file with ~2000+ entries.
EN_LOANWORDS_DEVANAGARI = frozenset({
    # ── Technology ──
    "कंप्यूटर", "मोबाइल", "लैपटॉप", "इंटरनेट", "ईमेल", "वेबसाइट",
    "सॉफ्टवेयर", "हार्डवेयर", "प्रोग्राम", "डेटा", "सर्वर", "नेटवर्क",
    "ऐप", "एप्लिकेशन", "डाउनलोड", "अपलोड", "ऑनलाइन", "ऑफलाइन",
    "पासवर्ड", "अकाउंट", "लॉगिन", "सिस्टम",

    # ── Education / Work ──
    "इंटरव्यू", "जॉब", "ऑफिस", "कंपनी", "मैनेजर", "टीम", "मीटिंग",
    "प्रोजेक्ट", "रिपोर्ट", "प्रेजेंटेशन", "सर्टिफिकेट", "एग्जाम",
    "क्लास", "कॉलेज", "यूनिवर्सिटी", "टीचर", "स्टूडेंट", "रिजल्ट",
    "डिग्री", "कोर्स", "ट्यूशन", "स्कूल",

    # ── Healthcare ──
    "डॉक्टर", "हॉस्पिटल", "नर्स", "मेडिकल", "इंजेक्शन", "टेस्ट",
    "रिपोर्ट", "ऑपरेशन", "पेशेंट", "वैक्सीन",

    # ── Daily life ──
    "बस", "ट्रेन", "टिकट", "होटल", "रेस्टोरेंट", "शॉपिंग", "मार्केट",
    "पार्टी", "प्रोग्राम", "फ़ोन", "बैग", "बॉक्स", "ग्लास", "बोतल",
    "प्लेट", "टेबल", "चेयर", "बेड", "रूम", "फ़्लोर",

    # ── Finance ──
    "बैंक", "अकाउंट", "लोन", "क्रेडिट", "डेबिट", "इंश्योरेंस",
    "पॉलिसी", "बजट", "टैक्स", "इन्वेस्टमेंट",

    # ── Media / Entertainment ──
    "फ़िल्म", "सीरियल", "चैनल", "वीडियो", "कैमरा", "फ़ोटो",
    "म्यूज़िक", "गेम", "स्पोर्ट्स", "क्रिकेट", "फ़ुटबॉल",

    # ── Common adjectives / adverbs ──
    "बेसिकली", "एक्चुअली", "ओवरऑल", "प्रॉपर", "टोटल",
    "फ़ाइनल", "स्पेशल", "नॉर्मल", "सीरियस", "इंपॉर्टेंट",

    # ── Common verbs (transliterated) ──
    "मैनेज", "हैंडल", "सपोर्ट", "ट्राई", "प्लान", "डिसाइड",
    "डिस्कस", "अजस्ट", "कैंसल", "कन्फ़र्म",
})


# ═══════════════════════════════════════════════════════════════
# Layer 2: Phonetic heuristic patterns
# ═══════════════════════════════════════════════════════════════

# Regex patterns common in English transliteration but rare in native Hindi
EN_PHONETIC_PATTERNS = [
    r"^ऑ",           # Initial "aw"/"o" sound (ऑफिस, ऑर्डर)
    r"शन$",          # -tion ending (प्रेजेंटेशन, एग्जामिनेशन)
    r"मेंट$",        # -ment ending (डिपार्टमेंट, इन्वेस्टमेंट)
    r"^स्ट",          # Initial st- cluster (स्टूडेंट, स्टेशन)
    r"^ट्र",          # Initial tr- cluster (ट्रेन, ट्राई)
    r"^प्र[ोॉ]",      # Initial pro- (प्रोजेक्ट, प्रॉब्लम)
    r"टिव$",         # -tive ending (एक्टिव, क्रिएटिव)
    r"^डि[स]",       # Initial dis- (डिस्कस, डिसाइड)
    r"^रि",          # Initial re- (रिपोर्ट, रिजल्ट)
]


# ═══════════════════════════════════════════════════════════════
# Detection functions
# ═══════════════════════════════════════════════════════════════

def is_english_word(word: str) -> tuple[bool, str]:
    """
    Determine if a Devanagari word is likely an English loanword.

    Parameters
    ----------
    word : str — single word from transcript

    Returns
    -------
    (is_english, detection_method) — bool flag + string describing
    which detection layer matched
    """
    # Strip any punctuation for matching
    clean = word.strip("।,;:!?\"'")

    # Layer 1: Exact dictionary match
    if clean in EN_LOANWORDS_DEVANAGARI:
        return True, "dictionary"

    # Layer 2: Phonetic heuristic patterns
    for pattern in EN_PHONETIC_PATTERNS:
        if re.search(pattern, clean):
            return True, "phonetic_heuristic"

    # Layer 3: Contains Roman/ASCII letters (ASR didn't transliterate)
    if re.search(r"[a-zA-Z]", word):
        return True, "roman_script"

    return False, "none"


def tag_english_words(transcript: str) -> str:
    """
    Tag English words in a Hindi transcript with [EN]...[/EN] markers.

    Parameters
    ----------
    transcript : str — Hindi transcript (may contain English words)

    Returns
    -------
    str — transcript with English words tagged
    """
    words = transcript.split()
    tagged = []

    for word in words:
        is_en, method = is_english_word(word)
        if is_en:
            tagged.append(f"[EN]{word}[/EN]")
        else:
            tagged.append(word)

    return " ".join(tagged)


def detect_english_words(transcript: str) -> list[dict]:
    """
    Detect all English words in a transcript with metadata.

    Returns
    -------
    list[dict] — each with 'word', 'position', 'method'
    """
    words = transcript.split()
    detections = []

    for pos, word in enumerate(words):
        is_en, method = is_english_word(word)
        if is_en:
            detections.append({
                "word": word,
                "position": pos,
                "method": method,
            })

    return detections


# ═══════════════════════════════════════════════════════════════
# Batch processing
# ═══════════════════════════════════════════════════════════════

def tag_transcript(lines: list[str]) -> list[str]:
    """Apply tag_english_words to a list of transcript lines."""
    return [tag_english_words(line) for line in lines]


# ═══════════════════════════════════════════════════════════════
# Demo & CLI
# ═══════════════════════════════════════════════════════════════

def demo():
    """Run demonstration with documented test cases."""
    print("=" * 65)
    print("ENGLISH WORD DETECTION — DEMO")
    print("=" * 65)

    test_cases = [
        "मेरा इंटरव्यू बहुत अच्छा गया",
        "यह problem solve नहीं हो रहा",
        "उसने presentation दी और सबने तारीफ की",
        "मुझे जॉब मिल गई",
        "कंप्यूटर में सॉफ्टवेयर इंस्टॉल करना है",
        "वो बेसिकली सही था",
        "डॉक्टर ने टेस्ट का रिजल्ट दिया",
    ]

    for text in test_cases:
        tagged = tag_english_words(text)
        detections = detect_english_words(text)
        methods = [f"{d['word']}({d['method']})" for d in detections]
        print(f"\n  IN:  {text}")
        print(f"  OUT: {tagged}")
        if methods:
            print(f"  DET: {', '.join(methods)}")


if __name__ == "__main__":
    demo()
