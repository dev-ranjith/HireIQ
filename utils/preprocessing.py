
import re
import unicodedata


def clean_text(text: str) -> str:
    """Clean and normalize text for NLP analysis."""

    # Normalize Unicode characters
    text = unicodedata.normalize("NFKC", text)

    # Convert text to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove email addresses
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.\w+\b", " ", text)

    # Remove unnecessary special characters
    text = re.sub(r"[^\w\s+#.\-]", " ", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()
