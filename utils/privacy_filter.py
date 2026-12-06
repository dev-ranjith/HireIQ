
import re


# ==========================================
# PERSONAL INFORMATION PATTERNS
# ==========================================

PRIVACY_PATTERNS = {

    "email": (
        r"\b[A-Za-z0-9._%+-]+"
        r"@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    ),

    "phone": (
        r"(?<!\w)"
        r"(?:\+?\d{1,3}[ \t.-]?)?"
        r"(?:"
        r"\d{5}[ \t.-]?\d{5}"
        r"|"
        r"(?:\(\d{3}\)|\d{3})"
        r"[ \t.-]?\d{3}[ \t.-]?\d{4}"
        r")"
        r"(?!\w)"
    ),

    "url": (
        r"(?:https?://|www\.)[^\s<>]+"
        r"|(?:linkedin\.com|github\.com)/[^\s<>]+"
    ),

    "aadhaar": (
        r"(?<!\d)[2-9]\d{3}[ \t-]?"
        r"\d{4}[ \t-]?\d{4}(?!\d)"
    ),

    "pan": (
        r"\b[A-Z]{5}\d{4}[A-Z]\b"
    ),

    "date_of_birth": (
        r"\b(?:date of birth|dob|birth date)"
        r"\s*[:\-]?\s*"
        r"\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4}\b"
    )
}


# ==========================================
# REMOVE PERSONAL INFORMATION
# ==========================================

def redact_personal_information(text: str) -> dict:

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    redacted_text = text

    redaction_counts = {}

    processing_order = [
        "email",
        "url",
        "date_of_birth",
        "aadhaar",
        "pan",
        "phone"
    ]

    for category in processing_order:

        pattern = PRIVACY_PATTERNS[category]

        replacement = f"[{category.upper()}_REDACTED]"

        redacted_text, count = re.subn(
            pattern,
            replacement,
            redacted_text,
            flags=re.IGNORECASE
        )

        redaction_counts[category] = count

    total_redactions = sum(
        redaction_counts.values()
    )

    return {
        "redacted_text": redacted_text.strip(),
        "redaction_counts": redaction_counts,
        "total_redactions": total_redactions
    }
