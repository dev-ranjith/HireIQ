
from copy import deepcopy
from time import perf_counter

from utils.source_indexer import (
    build_source_index,
    retrieve_source_evidence
)

from utils.ai_source_schema import (
    SourceAIExtractionResponse
)

from utils.ai_extraction_schema import (
    AIExtractionResponse
)


RECONSTRUCTION_VERSION = "1.0"

RESUME_CATEGORIES = (
    "skills",
    "projects",
    "education",
    "experience"
)


# ==========================================
# 1. RECONSTRUCT INDIVIDUAL EVIDENCE
# ==========================================

def reconstruct_evidence_item(
    item: dict,
    source_index: dict,
    original_document: str
) -> dict:

    reconstructed = deepcopy(item)

    source_ids = reconstructed.pop(
        "source_ids"
    )

    retrieved_sources = retrieve_source_evidence(

        source_ids=source_ids,

        source_index=source_index,

        original_document=original_document
    )

    # Sort references into original document order.

    retrieved_sources.sort(
        key=lambda source: source["start_offset"]
    )

    # Retrieve one contiguous original source span.
    # Never combine separate quotations artificially.

    start_offset = retrieved_sources[0][
        "start_offset"
    ]

    end_offset = retrieved_sources[-1][
        "end_offset"
    ]

    evidence = original_document[
        start_offset:end_offset
    ]

    if not evidence.strip():

        raise ValueError(
            "Reconstructed evidence is empty."
        )

    reconstructed["evidence"] = evidence

    return {
        "item": reconstructed,

        "source_reference": {
            "source_ids": [
                source["source_id"]
                for source in retrieved_sources
            ],

            "start_offset": start_offset,

            "end_offset": end_offset,

            "evidence_character_count": len(evidence)
        }
    }


# ==========================================
# 2. RECONSTRUCT EVIDENCE CATEGORY
# ==========================================

def reconstruct_category(
    items: list,
    source_index: dict,
    original_document: str,
    source_type: str,
    category: str
) -> dict:

    reconstructed_items = []

    source_references = []

    for item_index, item in enumerate(items):

        result = reconstruct_evidence_item(

            item=item,

            source_index=source_index,

            original_document=original_document
        )

        reconstructed_items.append(
            result["item"]
        )

        reference = result["source_reference"]

        reference.update({
            "source_type": source_type,

            "category": category,

            "item_index": item_index
        })

        source_references.append(reference)

    return {
        "items": reconstructed_items,

        "source_references": source_references
    }


# ==========================================
# 3. COMPLETE EVIDENCE RECONSTRUCTION
# ==========================================

def reconstruct_extraction_evidence(
    source_extraction: dict,
    resume_text: str,
    job_description: str
) -> dict:

    start_time = perf_counter()

    # Validate the source-referenced AI response.

    validated_source = (
        SourceAIExtractionResponse.model_validate(
            source_extraction
        )
    )

    reconstructed = validated_source.model_dump()

    # Rebuild indexes from the same original
    # redacted documents supplied to the AI.

    resume_index = build_source_index(
        document_text=resume_text,

        source_type="Resume"
    )

    jd_index = build_source_index(
        document_text=job_description,

        source_type="Job Description"
    )

    all_source_references = []

    category_statistics = {}


    # ======================================
    # 4. RECONSTRUCT RESUME EVIDENCE
    # ======================================

    for category in RESUME_CATEGORIES:

        result = reconstruct_category(

            items=reconstructed["resume"][category],

            source_index=resume_index,

            original_document=resume_text,

            source_type="Resume",

            category=category
        )

        reconstructed["resume"][category] = (
            result["items"]
        )

        all_source_references.extend(
            result["source_references"]
        )

        category_statistics[
            f"resume.{category}"
        ] = len(result["items"])


    # ======================================
    # 5. RECONSTRUCT JOB REQUIREMENTS
    # ======================================

    jd_result = reconstruct_category(

        items=reconstructed[
            "job_description"
        ]["requirements"],

        source_index=jd_index,

        original_document=job_description,

        source_type="Job Description",

        category="requirements"
    )

    reconstructed[
        "job_description"
    ]["requirements"] = jd_result["items"]

    all_source_references.extend(
        jd_result["source_references"]
    )

    category_statistics[
        "job_description.requirements"
    ] = len(jd_result["items"])


    # ======================================
    # 6. BACKWARD COMPATIBILITY VALIDATION
    # ======================================

    validated_extraction = (
        AIExtractionResponse.model_validate(
            reconstructed
        )
    )

    final_extraction = (
        validated_extraction.model_dump()
    )


    # ======================================
    # 7. RECONSTRUCTION METADATA
    # ======================================

    metadata = {

        "reconstruction_version":
            RECONSTRUCTION_VERSION,

        "reconstruction_method":
            "Deterministic Source Reference Retrieval",

        "resume_source_sections":
            len(resume_index),

        "jd_source_sections":
            len(jd_index),

        "total_reconstructed_items":
            len(all_source_references),

        "total_source_references":
            sum(
                len(item["source_ids"])
                for item in all_source_references
            ),

        "category_statistics":
            category_statistics,

        "source_references":
            all_source_references,

        "source_integrity_verified":
            True,

        "legacy_schema_validation_passed":
            True,

        "semantic_validation_performed":
            False,

        "ai_generated_quotations":
            0,

        "ai_api_calls":
            0,

        "processing_time":
            round(
                perf_counter() - start_time,
                4
            )
    }

    final_extraction[
        "reconstruction_metadata"
    ] = metadata


    # ======================================
    # 8. PRINT SAFE DIAGNOSTICS
    # ======================================

    print("\n" + "=" * 60)

    print("HIREIQ EVIDENCE RECONSTRUCTION REPORT")

    print("=" * 60)

    print(
        "Reconstruction Version:",
        RECONSTRUCTION_VERSION
    )

    print(
        "Resume Source Sections:",
        metadata["resume_source_sections"]
    )

    print(
        "JD Source Sections:",
        metadata["jd_source_sections"]
    )

    print(
        "Reconstructed Evidence Items:",
        metadata["total_reconstructed_items"]
    )

    print(
        "Total Source References:",
        metadata["total_source_references"]
    )

    print(
        "Source Integrity Verified:",
        metadata["source_integrity_verified"]
    )

    print(
        "Legacy Schema Validation:",
        metadata["legacy_schema_validation_passed"]
    )

    print("AI Generated Quotations: 0")

    print("AI API Calls: 0")

    print(
        "Processing Time:",
        metadata["processing_time"],
        "seconds"
    )

    print("=" * 60)

    return final_extraction
