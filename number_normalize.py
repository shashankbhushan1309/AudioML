"""
number_normalize.py — Q2 Part A: Number Normalization
=======================================================

Converts Hindi number words to Arabic digits in ASR output.

Design Rationale
-----------------
Hindi number words are compositional: compound numbers are formed by
combining units, tens, hundreds, and thousands.  For example:

    तीन सौ पचास → 3 × 100 + 50 = 350

The pipeline uses a two-phase approach:
1. Tokenize the transcript into candidate spans.
2. Greedily match the longest valid number phrase and replace with
   its digit equivalent.

**Edge case strategy:**
We do NOT normalize number words inside idiomatic multi-word expressions:
    दो-चार = "a few" (NOT 2-4)
    तीन-चार बातें = "a few things"

A heuristic blacklist of such idioms is checked before normalization.

Correct Conversions:
    मेरे पास दो किताबें हैं → मेरे पास 2 किताबें हैं
    पच्चीस लोग आए → 25 लोग आए
    तीन सौ पचास रुपये → 350 रुपये
    एक हज़ार दो सौ → 1200

Edge Cases (NOT converted):
    दो-चार बातें करनी थीं → unchanged (idiomatic)
    तीन-चार दिन लगेंगे → unchanged (idiomatic)
"""

import re


# ═══════════════════════════════════════════════════════════════
# Number word dictionaries
# ═══════════════════════════════════════════════════════════════

# Units (0–19)
UNITS = {
    "शून्य": 0, "एक": 1, "दो": 2, "तीन": 3, "चार": 4,
    "पाँच": 5, "पांच": 5, "छह": 6, "छः": 6, "सात": 7,
    "आठ": 8, "नौ": 9, "दस": 10, "ग्यारह": 11, "बारह": 12,
    "तेरह": 13, "चौदह": 14, "पंद्रह": 15, "सोलह": 16,
    "सत्रह": 17, "अठारह": 18, "उन्नीस": 19,
}

# Tens (20–99) — Hindi has unique words for many of these
TENS = {
    "बीस": 20, "इक्कीस": 21, "बाईस": 22, "तेईस": 23,
    "चौबीस": 24, "पच्चीस": 25, "छब्बीस": 26, "सत्ताईस": 27,
    "अट्ठाईस": 28, "उनतीस": 29, "तीस": 30, "इकतीस": 31,
    "बत्तीस": 32, "तैंतीस": 33, "चौंतीस": 34, "पैंतीस": 35,
    "छत्तीस": 36, "सैंतीस": 37, "अड़तीस": 38, "उनतालीस": 39,
    "चालीस": 40, "इकतालीस": 41, "बयालीस": 42, "तैंतालीस": 43,
    "चौवालीस": 44, "पैंतालीस": 45, "छियालीस": 46, "सैंतालीस": 47,
    "अड़तालीस": 48, "उनचास": 49, "पचास": 50, "इक्यावन": 51,
    "बावन": 52, "तिरपन": 53, "चौवन": 54, "पचपन": 55,
    "छप्पन": 56, "सत्तावन": 57, "अट्ठावन": 58, "उनसठ": 59,
    "साठ": 60, "इकसठ": 61, "बासठ": 62, "तिरसठ": 63,
    "चौंसठ": 64, "पैंसठ": 65, "छियासठ": 66, "सड़सठ": 67,
    "अड़सठ": 68, "उनहत्तर": 69, "सत्तर": 70, "इकहत्तर": 71,
    "बहत्तर": 72, "तिहत्तर": 73, "चौहत्तर": 74, "पचहत्तर": 75,
    "छिहत्तर": 76, "सतहत्तर": 77, "अठहत्तर": 78, "उनासी": 79,
    "अस्सी": 80, "इक्यासी": 81, "बयासी": 82, "तिरासी": 83,
    "चौरासी": 84, "पचासी": 85, "छियासी": 86, "सतासी": 87,
    "अट्ठासी": 88, "नवासी": 89, "नब्बे": 90, "इक्यानवे": 91,
    "बानवे": 92, "तिरानवे": 93, "चौरानवे": 94, "पंचानवे": 95,
    "छियानवे": 96, "सत्तानवे": 97, "अट्ठानवे": 98, "निन्यानवे": 99,
}

# Magnitude words
MAGNITUDES = {
    "सौ": 100,
    "हज़ार": 1000,
    "हजार": 1000,
    "लाख": 100_000,
    "करोड़": 10_000_000,
    "अरब": 1_000_000_000,
}

# Combined lookup (units + tens)
ALL_NUM_WORDS = {**UNITS, **TENS}

# Idiomatic expressions — should NOT be converted
IDIOMS = frozenset({
    "दो-चार", "तीन-चार", "चार-पाँच", "चार-पांच",
    "दस-बीस", "दस-पंद्रह", "सौ-दो", "दो-एक",
    "एक-दो", "एक-एक", "एक-आध", "चार-छह",
})


# ═══════════════════════════════════════════════════════════════
# Conversion logic
# ═══════════════════════════════════════════════════════════════

def words_to_num(tokens: list[str]) -> int:
    """
    Convert a list of Hindi number-word tokens to an integer.

    Uses a stack-based approach to handle Indian number system
    composition (thousands → hundreds → tens/units).

    Examples:
        ['तीन', 'सौ', 'पचास']     → 350
        ['एक', 'हज़ार', 'दो', 'सौ'] → 1200
        ['पच्चीस']                → 25
    """
    result = 0
    current = 0

    for token in tokens:
        if token in MAGNITUDES:
            mag = MAGNITUDES[token]
            # If no number before magnitude, assume 1 (e.g. "सौ" = 100)
            current = current if current > 0 else 1
            # Handle cascading magnitudes (e.g. दो लाख तीन हज़ार)
            if mag > 100 and result > 0 and result < mag:
                result = result * mag + current * mag
                current = 0
            else:
                result += current * mag
                current = 0
        elif token in ALL_NUM_WORDS:
            current += ALL_NUM_WORDS[token]

    return result + current


def normalize_numbers(text: str) -> str:
    """
    Replace Hindi number-word phrases with Arabic digit equivalents.

    Preserves idiomatic expressions (दो-चार, etc.) unchanged.

    Parameters
    ----------
    text : str — input transcript

    Returns
    -------
    str — transcript with number words replaced by digits
    """
    # Step 1: Check for hyphenated idioms — skip normalization
    for idiom in IDIOMS:
        if idiom in text:
            # Replace idiom with placeholder, normalize rest, restore
            placeholder = f"__IDIOM_{hash(idiom)}__"
            text = text.replace(idiom, placeholder)

    words = text.split()
    output = []
    i = 0

    while i < len(words):
        # Check if current word starts a number phrase
        if words[i] in ALL_NUM_WORDS or words[i] in MAGNITUDES:
            # Greedy match: extend span as long as next words are number tokens
            span = []
            j = i
            while j < len(words) and (
                words[j] in ALL_NUM_WORDS or words[j] in MAGNITUDES
            ):
                span.append(words[j])
                j += 1
            # Convert the span to a number
            num = words_to_num(span)
            output.append(str(num))
            i = j
        else:
            output.append(words[i])
            i += 1

    result = " ".join(output)

    # Restore idiom placeholders
    for idiom in IDIOMS:
        placeholder = f"__IDIOM_{hash(idiom)}__"
        result = result.replace(placeholder, idiom)

    return result


# ═══════════════════════════════════════════════════════════════
# Batch processing
# ═══════════════════════════════════════════════════════════════

def normalize_transcript(lines: list[str]) -> list[str]:
    """Apply normalize_numbers to a list of transcript lines."""
    return [normalize_numbers(line) for line in lines]


# ═══════════════════════════════════════════════════════════════
# Demo & CLI
# ═══════════════════════════════════════════════════════════════

def demo():
    """Run demonstration with documented test cases."""
    print("=" * 60)
    print("NUMBER NORMALIZATION — DEMO")
    print("=" * 60)

    correct_cases = [
        ("मेरे पास दो किताबें हैं", "मेरे पास 2 किताबें हैं"),
        ("पच्चीस लोग आए", "25 लोग आए"),
        ("तीन सौ पचास रुपये", "350 रुपये"),
        ("एक हज़ार दो सौ", "1200"),
        ("उसने दस में से नौ सही किए", "उसने 10 में से 9 सही किए"),
    ]

    print("\n── Correct Conversions ──")
    for inp, expected in correct_cases:
        result = normalize_numbers(inp)
        status = "✓" if result == expected else "✗"
        print(f"  {status} IN:  {inp}")
        print(f"    OUT: {result}")
        if result != expected:
            print(f"    EXP: {expected}")
        print()

    edge_cases = [
        ("दो-चार बातें करनी थीं", "दो-चार बातें करनी थीं"),
        ("तीन-चार दिन लगेंगे", "तीन-चार दिन लगेंगे"),
        ("वो सौ फ़ीसदी सही है", "वो 100 फ़ीसदी सही है"),
    ]

    print("── Edge Cases ──")
    for inp, expected in edge_cases:
        result = normalize_numbers(inp)
        status = "✓" if result == expected else "✗"
        print(f"  {status} IN:  {inp}")
        print(f"    OUT: {result}")
        if result != expected:
            print(f"    EXP: {expected}")
        print()


if __name__ == "__main__":
    demo()
