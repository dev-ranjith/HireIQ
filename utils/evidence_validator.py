
import re
import unicodedata

from copy import deepcopy
from collections import Counter

from utils.ai_extraction_schema import (
    AIExtractionResponse
)

from utils.privacy_filter import (
    redact_personal_information
)

from utils.evidence_safety import (
    has_safe_source_occurrence
)


# ==========================================
# 1. STRICT EVIDENCE NORMALIZATION
# ==========================================

def normalize_evidence(text: str) -> str:

    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize(
        "NFC",
        text
    )

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==========================================
# 2. STRICT EVIDENCE VERIFICATION
# ==========================================

def evidence_exists(
    evidence: str,
    source_text: str
) -> bool:

    normalized_evidence = normalize_evidence(
        evidence
    )

    normalized_source = normalize_evidence(
        source_text
    )

    if not normalized_evidence or not normalized_source:
        return False

    # Layer 1:
    # Strict source quotation verification.

    if normalized_evidence not in normalized_source:
        return False

    # Layer 2:
    # Protect technical identifiers and
    # meaning-sensitive source boundaries.

    return has_safe_source_occurrence(
        normalized_evidence,
        normalized_source
    )


# ==========================================
# 3. SKILL NAME NORMALIZATION
# ==========================================

def normalize_skill_name(text: str) -> str:

    return normalize_evidence(text).casefold()


# ==========================================
# 4. UNICODE COMPATIBILITY NORMALIZATION
# ==========================================

def normalize_compatibility(text: str) -> str:

    if not isinstance(text, str):
        return ""

    return normalize_evidence(
        unicodedata.normalize("NFKC", text)
    )


# ==========================================
# 5. INVISIBLE CHARACTER REMOVAL
# ==========================================

def remove_invisible_characters(text: str) -> str:

    if not isinstance(text, str):
        return ""

    cleaned = "".join(
        character
        for character in text
        if unicodedata.category(character) != "Cf"
    )

    return normalize_evidence(cleaned)


# ==========================================
# 6. PUNCTUATION NORMALIZATION
# ==========================================

def remove_punctuation(text: str) -> str:

    if not isinstance(text, str):
        return ""

    cleaned = "".join(
        character
        for character in text
        if not unicodedata.category(
            character
        ).startswith("P")
    )

    return normalize_evidence(cleaned)


# ==========================================
# 7. COMBINED DIAGNOSTIC NORMALIZATION
# ==========================================

def normalize_for_diagnostics(text: str) -> str:

    text = normalize_compatibility(text)

    text = remove_invisible_characters(text)

    text = remove_punctuation(text)

    return text.casefold()


# ==========================================
# 8. NORMALIZED TEXT MATCHING
# ==========================================

def contains_normalized_text(
    evidence: str,
    source_text: str
) -> bool:

    return bool(
        evidence
        and source_text
        and evidence in source_text
    )


# ==========================================
# 9. EVIDENCE MISMATCH DIAGNOSTICS
# ==========================================

def diagnose_evidence_mismatch(
    evidence: str,
    source_text: str
) -> str:

    normalized_evidence = normalize_evidence(
        evidence
    )

    normalized_source = normalize_evidence(
        source_text
    )

    if not normalized_evidence:
        return "empty_evidence"

    if not normalized_source:
        return "empty_source"

    # Strict evidence verification.

    if evidence_exists(
        evidence,
        source_text
    ):

        return "exact_match"

    # Detect unsafe substring boundaries.

    if normalized_evidence in normalized_source:

        return "unsafe_source_boundary"

    # Case mismatch.

    if contains_normalized_text(
        normalized_evidence.casefold(),
        normalized_source.casefold()
    ):

        return "case_mismatch"

    # Unicode compatibility mismatch.

    if contains_normalized_text(
        normalize_compatibility(evidence),
        normalize_compatibility(source_text)
    ):

        return "unicode_compatibility_mismatch"

    # Invisible character mismatch.

    if contains_normalized_text(
        remove_invisible_characters(evidence),
        remove_invisible_characters(source_text)
    ):

        return "invisible_character_mismatch"

    # Punctuation mismatch.

    if contains_normalized_text(
        remove_punctuation(evidence),
        remove_punctuation(source_text)
    ):

        return "punctuation_mismatch"

    # Combined formatting mismatch.

    if contains_normalized_text(
        normalize_for_diagnostics(evidence),
        normalize_for_diagnostics(source_text)
    ):

        return "combined_formatting_mismatch"

    return "source_mismatch"


# ==========================================
# 10. BUILD PRIVACY-SAFE REJECTION RECORD
# ==========================================

def build_rejection_record(
    source_name: str,
    category: str,
    item_index: int,
    evidence: str,
    source_text: str
) -> dict:

    diagnostic_type = diagnose_evidence_mismatch(
        evidence,
        source_text
    )

    reason = (
        "Evidence quotation has unsafe source boundaries."
        if diagnostic_type == "unsafe_source_boundary"
        else "Evidence quotation not found in source document."
    )

    return {
        "source": source_name,

        "category": category,

        "item_index": item_index,

        "reason": reason,

        "diagnostic_type": diagnostic_type,

        "evidence_character_count": len(evidence),

        "evidence_word_count": len(evidence.split()),

        "source_character_count": len(source_text)
    }


# ==========================================
# 11. PRINT VALIDATION REPORT
# ==========================================

def print_evidence_validation_report(
    report: dict
) -> None:

    print("\n" + "=" * 60)

    print("HIREIQ EVIDENCE VALIDATION REPORT")

    print("=" * 60)

    print(
        "Total Evidence Checked:",
        report["total_evidence_checked"]
    )

    print(
        "Verified Evidence:",
        report["verified_evidence"]
    )

    print(
        "Rejected Evidence:",
        report["rejected_evidence_count"]
    )

    print(
        "Duplicate Entries Removed:",
        report["duplicate_entries_removed"]
    )

    print(
        "Verification Rate:",
        report["verification_rate"]
    )

    print(
        "All Quotations Verified:",
        report["all_quotations_verified"]
    )

    print(
        "Unique Resume Skills:",
        report["unique_resume_skills"]
    )

    print(
        "Verified Job Requirements:",
        report["verified_job_requirements"]
    )

    print("\n--- CATEGORY STATISTICS ---")

    for category, statistics in report[
        "category_statistics"
    ].items():

        print(
            f"{category}: "
            f"Checked={statistics['checked']} | "
            f"Verified={statistics['verified']} | "
            f"Rejected={statistics['rejected']}"
        )

    print("\n--- MISMATCH SUMMARY ---")

    if not report["diagnostic_summary"]:

        print("No evidence mismatches detected.")

    else:

        for diagnostic, count in report[
            "diagnostic_summary"
        ].items():

            print(f"{diagnostic}: {count}")

    if report["rejected_evidence"]:

        print("\n--- REJECTED EVIDENCE DETAILS ---")

        for number, item in enumerate(
            report["rejected_evidence"],
            start=1
        ):

            print(f"\nRejected Item {number}")

            print(
                "Source:",
                item["source"]
            )

            print(
                "Category:",
                item["category"]
            )

            print(
                "Original Item Index:",
                item["item_index"]
            )

            print(
                "Diagnostic Type:",
                item["diagnostic_type"]
            )

            print(
                "Evidence Characters:",
                item["evidence_character_count"]
            )

            print(
                "Evidence Words:",
                item["evidence_word_count"]
            )

            print(
                "Source Characters:",
                item["source_character_count"]
            )

    print("\n" + "=" * 60)


# ==========================================
# 12. MAIN EVIDENCE VALIDATION ENGINE
# ==========================================

def validate_extraction_evidence(
    extraction: dict,
    resume_text: str,
    job_description: str
) -> dict:

    # --------------------------------------
    # Validate input data.
    # --------------------------------------

    if not isinstance(extraction, dict):

        raise TypeError(
            "Extraction must be a dictionary."
        )

    if not isinstance(resume_text, str):

        raise TypeError(
            "Resume text must be a string."
        )

    if not isinstance(job_description, str):

        raise TypeError(
            "Job description must be a string."
        )

    if not resume_text.strip():

        raise ValueError(
            "Resume text cannot be empty."
        )

    if not job_description.strip():

        raise ValueError(
            "Job description cannot be empty."
        )

    # --------------------------------------
    # Validate the AI extraction schema.
    # --------------------------------------

    validated_schema = (
        AIExtractionResponse.model_validate(
            {
                "resume": extraction["resume"],

                "job_description":
                    extraction["job_description"]
            }
        )
    )

    # --------------------------------------
    # Prepare privacy-filtered source text.
    # --------------------------------------

    safe_resume = redact_personal_information(
        resume_text
    )["redacted_text"]

    safe_job_description = (
        redact_personal_information(
            job_description
        )["redacted_text"]
    )

    # Preserve the original extraction.

    result = deepcopy(extraction)

    result.update(
        validated_schema.model_dump()
    )

    total_evidence_checked = 0

    verified_evidence = 0

    duplicate_entries_removed = 0

    rejected_evidence = []

    category_statistics = {}

    # --------------------------------------
    # Validate resume evidence.
    # --------------------------------------

    resume_categories = [
        "skills",
        "projects",
        "education",
        "experience"
    ]

    for category in resume_categories:

        original_items = result["resume"][category]

        verified_items = []

        category_key = f"resume.{category}"

        category_statistics[category_key] = {
            "checked": 0,
            "verified": 0,
            "rejected": 0
        }

        seen_items = set()

        for item_index, item in enumerate(
            original_items
        ):

            total_evidence_checked += 1

            category_statistics[
                category_key
            ]["checked"] += 1

            evidence = item["evidence"]

            if not evidence_exists(
                evidence,
                safe_resume
            ):

                rejected_evidence.append(
                    build_rejection_record(
                        source_name="Resume",

                        category=category,

                        item_index=item_index,

                        evidence=evidence,

                        source_text=safe_resume
                    )
                )

                category_statistics[
                    category_key
                ]["rejected"] += 1

                continue

            verified_evidence += 1

            category_statistics[
                category_key
            ]["verified"] += 1

            # Remove duplicate skill evidence.

            if category == "skills":

                duplicate_key = (
                    normalize_skill_name(
                        item["skill_name"]
                    ),

                    item["evidence_type"],

                    normalize_evidence(
                        evidence
                    )
                )

                if duplicate_key in seen_items:

                    duplicate_entries_removed += 1

                    continue

                seen_items.add(duplicate_key)

            verified_items.append(item)

        result["resume"][category] = verified_items

    # --------------------------------------
    # Validate job description evidence.
    # --------------------------------------

    original_requirements = result[
        "job_description"
    ]["requirements"]

    verified_requirements = []

    seen_requirements = set()

    category_key = "job_description.requirements"

    category_statistics[category_key] = {
        "checked": 0,
        "verified": 0,
        "rejected": 0
    }

    for item_index, item in enumerate(
        original_requirements
    ):

        total_evidence_checked += 1

        category_statistics[
            category_key
        ]["checked"] += 1

        evidence = item["evidence"]

        if not evidence_exists(
            evidence,
            safe_job_description
        ):

            rejected_evidence.append(
                build_rejection_record(
                    source_name="Job Description",

                    category="requirements",

                    item_index=item_index,

                    evidence=evidence,

                    source_text=safe_job_description
                )
            )

            category_statistics[
                category_key
            ]["rejected"] += 1

            continue

        verified_evidence += 1

        category_statistics[
            category_key
        ]["verified"] += 1

        duplicate_key = (
            normalize_skill_name(
                item["requirement"]
            ),

            item["category"],

            item["priority"],

            normalize_evidence(evidence)
        )

        if duplicate_key in seen_requirements:

            duplicate_entries_removed += 1

            continue

        seen_requirements.add(duplicate_key)

        verified_requirements.append(item)

    result["job_description"][
        "requirements"
    ] = verified_requirements

    # --------------------------------------
    # Calculate validation metrics.
    # --------------------------------------

    rejected_evidence_count = len(
        rejected_evidence
    )

    if total_evidence_checked > 0:

        verification_rate = round(
            verified_evidence
            / total_evidence_checked
            * 100,
            2
        )

    else:

        verification_rate = 0.0

    unique_resume_skills = len(
        {
            normalize_skill_name(
                item["skill_name"]
            )

            for item in result["resume"]["skills"]
        }
    )

    diagnostic_summary = dict(
        Counter(
            item["diagnostic_type"]

            for item in rejected_evidence
        )
    )

    # --------------------------------------
    # Build final validation report.
    # --------------------------------------

    evidence_report = {

        "total_evidence_checked":
            total_evidence_checked,

        "verified_evidence":
            verified_evidence,

        "rejected_evidence_count":
            rejected_evidence_count,

        "duplicate_entries_removed":
            duplicate_entries_removed,

        "verification_rate":
            verification_rate,

        "all_quotations_verified": (
            total_evidence_checked > 0
            and rejected_evidence_count == 0
        ),

        "unique_resume_skills":
            unique_resume_skills,

        "verified_job_requirements":
            len(verified_requirements),

        "rejected_evidence":
            rejected_evidence,

        "category_statistics":
            category_statistics,

        "diagnostic_summary":
            diagnostic_summary,

        "validation_version":
            "2.1",

        "validation_method": (
            "Strict NFC and whitespace-normalized "
            "substring matching with source "
            "boundary protection"
        ),

        "diagnostic_checks_only":
            True,

        "source_boundary_protection":
            True
    }

    result["evidence_validation"] = (
        evidence_report
    )

    print_evidence_validation_report(
        evidence_report
    )

    return result
