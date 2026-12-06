
import unicodedata

from copy import deepcopy
from time import perf_counter
from collections import Counter

from utils.evidence_validator import (
    evidence_exists,
    validate_extraction_evidence
)

from utils.privacy_filter import (
    redact_personal_information
)

from utils.evidence_safety import (
    validate_recovery_safety,
    has_safe_source_boundaries
)


# ==========================================
# 1. RECOVERY CONFIGURATION
# ==========================================

RECOVERY_VERSION = "2.0"

MIN_RECOVERY_CHARACTERS = 5

LOCAL_RECOVERY_TYPES = {
    "case_mismatch",
    "punctuation_mismatch",
    "unicode_compatibility_mismatch",
    "invisible_character_mismatch",
    "combined_formatting_mismatch"
}

RESUME_CATEGORIES = {
    "skills",
    "projects",
    "education",
    "experience"
}


# ==========================================
# 2. NORMALIZE TEXT WITH SOURCE POSITIONS
# ==========================================

def normalize_with_positions(
    text: str,
    diagnostic_type: str
) -> tuple[str, list]:

    normalized_characters = []
    source_positions = []

    use_compatibility = diagnostic_type in {
        "unicode_compatibility_mismatch",
        "combined_formatting_mismatch"
    }

    use_casefold = diagnostic_type in {
        "case_mismatch",
        "combined_formatting_mismatch"
    }

    remove_invisible = diagnostic_type in {
        "invisible_character_mismatch",
        "combined_formatting_mismatch"
    }

    remove_punctuation = diagnostic_type in {
        "punctuation_mismatch",
        "combined_formatting_mismatch"
    }

    normalization_form = (
        "NFKC"
        if use_compatibility
        else "NFC"
    )

    index = 0

    while index < len(text):

        start = index

        index += 1

        while (
            index < len(text)
            and unicodedata.category(
                text[index]
            ).startswith("M")
        ):

            index += 1

        original_segment = text[start:index]

        segment = unicodedata.normalize(
            normalization_form,
            original_segment
        )

        if use_casefold:

            segment = segment.casefold()

        for character in segment:

            category = unicodedata.category(
                character
            )

            if (
                remove_invisible
                and category == "Cf"
            ):

                continue

            if (
                remove_punctuation
                and category.startswith("P")
            ):

                continue

            if character.isspace():

                if not normalized_characters:

                    continue

                if normalized_characters[-1] == " ":

                    previous_start, _ = (
                        source_positions[-1]
                    )

                    source_positions[-1] = (
                        previous_start,
                        index
                    )

                    continue

                character = " "

            normalized_characters.append(
                character
            )

            source_positions.append(
                (start, index)
            )

    while (
        normalized_characters
        and normalized_characters[-1] == " "
    ):

        normalized_characters.pop()

        source_positions.pop()

    return (
        "".join(normalized_characters),
        source_positions
    )


# ==========================================
# 3. FIND ALL MATCH POSITIONS
# ==========================================

def find_all_matches(
    text: str,
    query: str
) -> list:

    if not text or not query:

        return []

    matches = []

    start = 0

    while True:

        position = text.find(
            query,
            start
        )

        if position == -1:

            break

        matches.append(position)

        start = position + 1

    return matches


# ==========================================
# 4. CHECK NORMALIZED MATCH BOUNDARIES
# ==========================================

def has_valid_boundaries(
    source: str,
    query: str,
    start: int,
    end: int
) -> bool:

    if (
        start > 0
        and query[0].isalnum()
        and source[start - 1].isalnum()
    ):

        return False

    if (
        end < len(source)
        and query[-1].isalnum()
        and source[end].isalnum()
    ):

        return False

    return True


# ==========================================
# 5. HANDLE SENTENCE-ENDING PUNCTUATION
# ==========================================

def remove_terminal_period(text: str) -> str:

    text = text.rstrip()

    if not text.endswith("."):

        return text

    if len(text) < 2:

        return text

    # Do not remove decimal punctuation,
    # repeated periods or technical symbols.

    if not text[-2].isalpha():

        return text

    return text[:-1]


# ==========================================
# 6. VALIDATE LOCAL RECOVERY SAFETY
# ==========================================

def check_local_recovery_safety(
    original_evidence: str,
    recovered_quotation: str
) -> dict:

    safety_result = validate_recovery_safety(
        original_evidence,
        recovered_quotation
    )

    if safety_result["safe"]:

        return safety_result

    # Allow a missing sentence-ending period
    # only when the remaining text passes
    # every existing safety check.

    original_without_period = (
        remove_terminal_period(
            original_evidence
        )
    )

    recovered_without_period = (
        remove_terminal_period(
            recovered_quotation
        )
    )

    if (
        original_without_period != original_evidence
        or recovered_without_period != recovered_quotation
    ):

        terminal_check = validate_recovery_safety(
            original_without_period,
            recovered_without_period
        )

        if terminal_check["safe"]:

            return {
                "safe": True,
                "reason":
                    "sentence_punctuation_safety_passed"
            }

    return safety_result


# ==========================================
# 7. RECOVER EXACT SOURCE QUOTATION
# ==========================================

def recover_source_quotation(
    evidence: str,
    source_text: str,
    diagnostic_type: str
) -> dict:

    if (
        not isinstance(evidence, str)
        or not isinstance(source_text, str)
        or not evidence.strip()
        or not source_text.strip()
    ):

        return {
            "recovered": False,
            "quotation": None,
            "reason": "invalid_input"
        }

    # --------------------------------------
    # Layer 1: Strict verification.
    # --------------------------------------

    if evidence_exists(
        evidence,
        source_text
    ):

        return {
            "recovered": True,
            "quotation": evidence,
            "reason": "already_verified"
        }

    if diagnostic_type not in LOCAL_RECOVERY_TYPES:

        return {
            "recovered": False,
            "quotation": None,
            "reason": "requires_ai_recovery"
        }

    # --------------------------------------
    # Layer 2: Normalize candidate text.
    # --------------------------------------

    normalized_evidence, _ = (
        normalize_with_positions(
            evidence,
            diagnostic_type
        )
    )

    normalized_source, source_positions = (
        normalize_with_positions(
            source_text,
            diagnostic_type
        )
    )

    if (
        len(normalized_evidence)
        < MIN_RECOVERY_CHARACTERS
    ):

        return {
            "recovered": False,
            "quotation": None,
            "reason": "evidence_too_short"
        }

    # --------------------------------------
    # Layer 3: Find matching source spans.
    # --------------------------------------

    matches = find_all_matches(
        normalized_source,
        normalized_evidence
    )

    valid_matches = []

    for match_start in matches:

        match_end = (
            match_start
            + len(normalized_evidence)
        )

        if not has_valid_boundaries(
            normalized_source,
            normalized_evidence,
            match_start,
            match_end
        ):

            continue

        valid_matches.append(
            (match_start, match_end)
        )

    if not valid_matches:

        return {
            "recovered": False,
            "quotation": None,
            "reason": "no_source_match"
        }

    # Reject ambiguous source matches.

    if len(valid_matches) != 1:

        return {
            "recovered": False,
            "quotation": None,
            "reason": "ambiguous_source_match"
        }

    match_start, match_end = valid_matches[0]

    original_start = source_positions[
        match_start
    ][0]

    original_end = source_positions[
        match_end - 1
    ][1]

    # --------------------------------------
    # Layer 4: Original source boundaries.
    # --------------------------------------

    if not has_safe_source_boundaries(
        source_text,
        original_start,
        original_end
    ):

        return {
            "recovered": False,
            "quotation": None,
            "reason": "unsafe_source_boundary"
        }

    recovered_quotation = source_text[
        original_start:original_end
    ]

    # --------------------------------------
    # Layer 5: Verify normalized alignment.
    # --------------------------------------

    normalized_recovered, _ = (
        normalize_with_positions(
            recovered_quotation,
            diagnostic_type
        )
    )

    if normalized_recovered != normalized_evidence:

        return {
            "recovered": False,
            "quotation": None,
            "reason": "recovered_span_mismatch"
        }

    # --------------------------------------
    # Layer 6: Meaning-sensitive safety.
    # --------------------------------------

    safety_result = check_local_recovery_safety(
        original_evidence=evidence,
        recovered_quotation=recovered_quotation
    )

    if not safety_result["safe"]:

        return {
            "recovered": False,
            "quotation": None,
            "reason": safety_result["reason"]
        }

    # --------------------------------------
    # Layer 7: Final strict revalidation.
    # --------------------------------------

    if not evidence_exists(
        recovered_quotation,
        source_text
    ):

        return {
            "recovered": False,
            "quotation": None,
            "reason": "strict_revalidation_failed"
        }

    return {
        "recovered": True,
        "quotation": recovered_quotation,
        "reason": "exact_source_span_recovered"
    }


# ==========================================
# 8. LOCATE ORIGINAL EXTRACTION ITEM
# ==========================================

def get_original_item(
    extraction: dict,
    rejection: dict
):

    source = rejection["source"]

    category = rejection["category"]

    index = rejection["item_index"]

    if (
        type(index) is not int
        or index < 0
    ):

        raise ValueError(
            "Invalid evidence item index."
        )

    if source == "Resume":

        if category not in RESUME_CATEGORIES:

            raise ValueError(
                "Invalid resume evidence category."
            )

        return extraction[
            "resume"
        ][category][index]

    if source == "Job Description":

        if category != "requirements":

            raise ValueError(
                "Invalid job requirement category."
            )

        return extraction[
            "job_description"
        ]["requirements"][index]

    raise ValueError(
        "Unknown evidence source."
    )


# ==========================================
# 9. PRIVACY-SAFE RECOVERY REPORT
# ==========================================

def print_recovery_report(
    report: dict
) -> None:

    print("\n" + "=" * 60)

    print("HIREIQ LOCAL EVIDENCE RECOVERY REPORT")

    print("=" * 60)

    print(
        "Recovery Version:",
        report["recovery_version"]
    )

    print(
        "Initial Rejected Quotations:",
        report["initial_rejected_count"]
    )

    print(
        "Locally Recovered Quotations:",
        report["locally_recovered_count"]
    )

    print(
        "Remaining Rejected Quotations:",
        report["remaining_rejected_count"]
    )

    print(
        "Recovery Rate:",
        report["local_recovery_rate"]
    )

    print(
        "Final Verification Rate:",
        report["final_verification_rate"]
    )

    print(
        "Safety Protection Enabled:",
        report["safety_protection_enabled"]
    )

    print(
        "Requires Further Recovery:",
        report["requires_further_recovery"]
    )

    print(
        "All Quotations Verified:",
        report["all_quotations_verified"]
    )

    print(
        "Processing Time:",
        report["processing_time"],
        "seconds"
    )

    print(
        "AI API Calls:",
        report["ai_api_calls"]
    )

    print("\n--- RECOVERY OUTCOMES ---")

    for reason, count in report[
        "recovery_outcomes"
    ].items():

        print(f"{reason}: {count}")

    print("=" * 60)


# ==========================================
# 10. MAIN LOCAL RECOVERY ENGINE
# ==========================================

def recover_extraction_evidence(
    extraction: dict,
    resume_text: str,
    job_description: str
) -> dict:

    start_time = perf_counter()

    # --------------------------------------
    # Validate the original extraction.
    # --------------------------------------

    initial_validation = (
        validate_extraction_evidence(
            extraction=extraction,
            resume_text=resume_text,
            job_description=job_description
        )
    )

    initial_report = initial_validation[
        "evidence_validation"
    ]

    # --------------------------------------
    # Prepare privacy-filtered documents.
    # --------------------------------------

    safe_resume = redact_personal_information(
        resume_text
    )["redacted_text"]

    safe_job_description = (
        redact_personal_information(
            job_description
        )["redacted_text"]
    )

    # Preserve all original extraction items.

    recovered_extraction = deepcopy(
        extraction
    )

    rejected_items = initial_report[
        "rejected_evidence"
    ]

    recovered_count = 0

    recovery_records = []

    # --------------------------------------
    # Attempt safe local quotation recovery.
    # --------------------------------------

    for rejection in rejected_items:

        item = get_original_item(
            recovered_extraction,
            rejection
        )

        source_text = (
            safe_resume
            if rejection["source"] == "Resume"
            else safe_job_description
        )

        recovery = recover_source_quotation(
            evidence=item["evidence"],

            source_text=source_text,

            diagnostic_type=rejection[
                "diagnostic_type"
            ]
        )

        if recovery["recovered"]:

            item["evidence"] = recovery[
                "quotation"
            ]

            recovered_count += 1

        recovery_records.append(
            {
                "source": rejection["source"],

                "category": rejection["category"],

                "item_index": rejection[
                    "item_index"
                ],

                "diagnostic_type": rejection[
                    "diagnostic_type"
                ],

                "recovered": recovery[
                    "recovered"
                ],

                "reason": recovery["reason"]
            }
        )

    # --------------------------------------
    # Strictly revalidate all quotations.
    # --------------------------------------

    final_validation = (
        validate_extraction_evidence(
            extraction=recovered_extraction,

            resume_text=safe_resume,

            job_description=safe_job_description
        )
    )

    final_report = final_validation[
        "evidence_validation"
    ]

    initial_rejected_count = initial_report[
        "rejected_evidence_count"
    ]

    remaining_rejected_count = final_report[
        "rejected_evidence_count"
    ]

    if initial_rejected_count > 0:

        recovery_rate = round(
            recovered_count
            / initial_rejected_count
            * 100,
            2
        )

    else:

        recovery_rate = None

    recovery_outcomes = dict(
        Counter(
            record["reason"]
            for record in recovery_records
        )
    )

    # --------------------------------------
    # Build recovery metadata.
    # --------------------------------------

    recovery_report = {

        "recovery_version":
            RECOVERY_VERSION,

        "initial_rejected_count":
            initial_rejected_count,

        "locally_recovered_count":
            recovered_count,

        "remaining_rejected_count":
            remaining_rejected_count,

        "local_recovery_rate":
            recovery_rate,

        "initial_verification_rate":
            initial_report["verification_rate"],

        "final_verification_rate":
            final_report["verification_rate"],

        "requires_further_recovery":
            remaining_rejected_count > 0,

        "all_quotations_verified":
            final_report["all_quotations_verified"],

        "safety_protection_enabled":
            True,

        "recovery_outcomes":
            recovery_outcomes,

        "recovery_records":
            recovery_records,

        "ai_api_calls":
            0,

        "processing_time":
            round(
                perf_counter() - start_time,
                4
            )
    }

    print_recovery_report(
        recovery_report
    )

    return {

        "recovered_extraction":
            recovered_extraction,

        "validated_extraction":
            final_validation,

        "evidence_validation":
            final_report,

        "recovery_metadata":
            recovery_report
    }
