
import re
import unicodedata


# ==========================================
# 1. SAFETY CONFIGURATION
# ==========================================

SAFETY_VERSION = "1.0"

# Only allow selected formatting punctuation
# to be ignored during local recovery.

SAFE_FORMATTING_PUNCTUATION = {
    ",",
    ";",
    ":"
}

PROTECTED_SYMBOLS = set(
    "+#.-/%<>=!&@\\−–—±×÷≤≥"
)


# ==========================================
# 2. NORMALIZE TEXT FOR SAFETY CHECKS
# ==========================================

def normalize_safety_text(text: str) -> str:

    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize(
        "NFKC",
        text
    )

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==========================================
# 3. EXTRACT NUMERICAL VALUES
# ==========================================

def extract_numeric_values(text: str) -> list:

    text = normalize_safety_text(text)

    return re.findall(
        r"[+\-−]?\d+(?:[.,:/\-–]\d+)*%?",
        text
    )


# ==========================================
# 4. EXTRACT PROTECTED SYMBOLS
# ==========================================

def extract_protected_symbols(text: str) -> list:

    text = normalize_safety_text(text)

    return [
        character
        for character in text
        if character in PROTECTED_SYMBOLS
    ]


# ==========================================
# 5. CONSERVATIVE FORMATTING NORMALIZATION
# ==========================================

def normalize_safe_formatting(text: str) -> str:

    text = normalize_safety_text(text)

    normalized = []

    for index, character in enumerate(text):

        if unicodedata.category(character) == "Cf":
            continue

        if character in SAFE_FORMATTING_PUNCTUATION:

            # Preserve punctuation inside numbers.
            previous = (
                text[index - 1]
                if index > 0
                else ""
            )

            following = (
                text[index + 1]
                if index + 1 < len(text)
                else ""
            )

            if previous.isdigit() and following.isdigit():

                normalized.append(character)

            # Ignore punctuation only when followed
            # by whitespace or the end of the text.

            elif not following or following.isspace():

                continue

            else:

                normalized.append(character)

        else:

            normalized.append(character)

    result = "".join(normalized)

    result = re.sub(r"\s+", " ", result)

    return result.strip().casefold()


# ==========================================
# 6. PROTECT SOURCE MATCH BOUNDARIES
# ==========================================

def is_identifier_character(character: str) -> bool:

    if not character:
        return False

    return (
        character.isalnum()
        or character in {"+", "#", "_"}
        or unicodedata.category(character).startswith("M")
    )


def has_safe_source_boundaries(
    source: str,
    start: int,
    end: int
) -> bool:

    if (
        not isinstance(source, str)
        or start < 0
        or end > len(source)
        or start >= end
    ):

        return False

    first = source[start]
    last = source[end - 1]

    previous = (
        source[start - 1]
        if start > 0
        else ""
    )

    following = (
        source[end]
        if end < len(source)
        else ""
    )

    # Reject partial identifiers such as:
    # C inside C#
    # Python inside MicroPython

    if (
        is_identifier_character(first)
        and is_identifier_character(previous)
    ):

        return False

    if (
        is_identifier_character(last)
        and is_identifier_character(following)
    ):

        return False

    # Protect identifiers and values containing dots,
    # hyphens, slashes and other technical symbols.

    connectors = {".", "-", "/", ":", "−", "–"}

    if (
        previous in connectors
        and start >= 2
        and source[start - 2].isalnum()
        and first.isalnum()
    ):

        return False

    if (
        following in connectors
        and end + 1 < len(source)
        and source[end + 1].isalnum()
        and last.isalnum()
    ):

        return False

    # Protect leading technical symbols and signs.

    if previous in {".", "+", "#", "-", "−", "<", ">", "="}:

        return False

    # Protect percentages and comparison symbols.

    if following in {"%", "+", "#", "<", ">", "="}:

        return False

    return True


# ==========================================
# 7. VERIFY SAFE SOURCE OCCURRENCE
# ==========================================

def has_safe_source_occurrence(
    evidence: str,
    source_text: str
) -> bool:

    evidence = normalize_safety_text(evidence)

    source = normalize_safety_text(source_text)

    if not evidence or not source:
        return False

    search_start = 0

    while True:

        position = source.find(
            evidence,
            search_start
        )

        if position == -1:
            return False

        end = position + len(evidence)

        if has_safe_source_boundaries(
            source,
            position,
            end
        ):

            return True

        search_start = position + 1


# ==========================================
# 8. VALIDATE RECOVERED QUOTATION SAFETY
# ==========================================

def validate_recovery_safety(
    original_evidence: str,
    recovered_quotation: str
) -> dict:

    if (
        not isinstance(original_evidence, str)
        or not isinstance(recovered_quotation, str)
        or not original_evidence.strip()
        or not recovered_quotation.strip()
    ):

        return {
            "safe": False,
            "reason": "invalid_safety_input"
        }

    # --------------------------------------
    # Protect numerical values.
    # --------------------------------------

    original_numbers = extract_numeric_values(
        original_evidence
    )

    recovered_numbers = extract_numeric_values(
        recovered_quotation
    )

    if original_numbers != recovered_numbers:

        return {
            "safe": False,
            "reason": "numeric_value_mismatch"
        }

    # --------------------------------------
    # Protect technical symbols.
    # --------------------------------------

    original_symbols = extract_protected_symbols(
        original_evidence
    )

    recovered_symbols = extract_protected_symbols(
        recovered_quotation
    )

    if original_symbols != recovered_symbols:

        return {
            "safe": False,
            "reason": "protected_symbol_mismatch"
        }

    # --------------------------------------
    # Allow only conservative formatting
    # differences.
    # --------------------------------------

    original_normalized = normalize_safe_formatting(
        original_evidence
    )

    recovered_normalized = normalize_safe_formatting(
        recovered_quotation
    )

    if original_normalized != recovered_normalized:

        return {
            "safe": False,
            "reason": "unsafe_text_difference"
        }

    return {
        "safe": True,
        "reason": "formatting_safety_passed"
    }
