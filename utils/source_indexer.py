
import re

SOURCE_INDEX_VERSION = "1.0"

SOURCE_PREFIXES = {
    "Resume": "RES",
    "Job Description": "JD"
}


# ==========================================
# 1. BUILD SOURCE INDEX
# ==========================================

def build_source_index(
    document_text: str,
    source_type: str
) -> dict:

    if not isinstance(document_text, str):
        raise ValueError(
            "Document must contain text."
        )

    if not document_text.strip():
        raise ValueError(
            "Document cannot be empty."
        )

    if source_type not in SOURCE_PREFIXES:
        raise ValueError(
            "Invalid source document type."
        )

    prefix = SOURCE_PREFIXES[source_type]

    source_index = {}

    # Preserve original text and character offsets.
    # Ignore empty lines without modifying content.

    for match in re.finditer(
        r"[^\r\n]+",
        document_text
    ):

        original_text = match.group()

        if not original_text.strip():
            continue

        start = match.start()
        end = match.end()

        source_id = (
            f"{prefix}{len(source_index) + 1:04d}"
        )

        source_index[source_id] = {
            "source_id": source_id,
            "text": original_text,
            "start_offset": start,
            "end_offset": end
        }

    if not source_index:
        raise ValueError(
            "No readable source sections found."
        )

    return source_index


# ==========================================
# 2. PREPARE INDEXED DOCUMENT FOR AI
# ==========================================

def format_indexed_document(
    source_index: dict
) -> str:

    if not isinstance(source_index, dict):
        raise ValueError(
            "Source index must be a dictionary."
        )

    if not source_index:
        raise ValueError(
            "Source index cannot be empty."
        )

    return "\n".join(
        f"[{source_id}] {item['text']}"
        for source_id, item in source_index.items()
    )


# ==========================================
# 3. RETRIEVE EXACT SOURCE EVIDENCE
# ==========================================

def retrieve_source_evidence(
    source_ids: list[str],
    source_index: dict,
    original_document: str
) -> list[dict]:

    if not isinstance(source_ids, list):
        raise ValueError(
            "Source IDs must be a list."
        )

    if not source_ids:
        raise ValueError(
            "At least one source ID is required."
        )

    if any(
        not isinstance(item, str)
        or not item.strip()
        for item in source_ids
    ):
        raise ValueError(
            "Invalid source ID."
        )

    if len(source_ids) != len(set(source_ids)):
        raise ValueError(
            "Duplicate source IDs detected."
        )

    evidence = []

    for source_id in source_ids:

        if source_id not in source_index:
            raise ValueError(
                "Unknown source ID."
            )

        item = source_index[source_id]

        start = item["start_offset"]
        end = item["end_offset"]

        if not (
            0 <= start < end <= len(original_document)
        ):
            raise ValueError(
                "Invalid source offsets."
            )

        original_text = original_document[start:end]

        if original_text != item["text"]:
            raise ValueError(
                "Source integrity verification failed."
            )

        evidence.append({
            "source_id": source_id,
            "evidence": original_text,
            "start_offset": start,
            "end_offset": end
        })

    return evidence


# ==========================================
# 4. PREPARE COMPLETE INDEXED SOURCE
# ==========================================

def prepare_indexed_source(
    document_text: str,
    source_type: str
) -> dict:

    source_index = build_source_index(
        document_text=document_text,
        source_type=source_type
    )

    indexed_document = format_indexed_document(
        source_index
    )

    return {
        "source_type": source_type,
        "source_index": source_index,
        "indexed_document": indexed_document,
        "total_source_sections": len(source_index),
        "document_character_count": len(document_text),
        "index_version": SOURCE_INDEX_VERSION
    }
