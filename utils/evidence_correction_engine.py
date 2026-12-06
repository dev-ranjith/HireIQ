
import logging

from copy import deepcopy
from time import perf_counter
from collections import Counter

from pydantic import ValidationError

from utils.ai_client import get_ai_client

from utils.groq_model_manager import (
    generate_with_fallback
)

from utils.evidence_validator import (
    evidence_exists,
    validate_extraction_evidence
)

from utils.evidence_recovery import (
    get_original_item
)

from utils.privacy_filter import (
    redact_personal_information
)

from utils.evidence_correction_schema import (
    EvidenceCorrectionResponse
)

from utils.evidence_correction_prompts import (
    build_evidence_correction_messages
)

from utils.evidence_semantic_validator import (
    validate_semantic_evidence
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

CORRECTION_VERSION = "2.0"

logger = logging.getLogger(__name__)


# ==========================================
# 2. PREPARE UNRESOLVED EVIDENCE ITEMS
# ==========================================

def prepare_correction_items(
    extraction: dict,
    rejected_evidence: list[dict]
) -> dict:

    grouped_items = {
        "Resume": [],
        "Job Description": []
    }

    correction_mapping = {}

    for number, rejection in enumerate(
        rejected_evidence,
        start=1
    ):

        correction_id = f"E{number}"

        original_item = deepcopy(
            get_original_item(
                extraction,
                rejection
            )
        )

        source = rejection["source"]

        if source not in grouped_items:

            raise ValueError(
                "Invalid evidence source."
            )

        original_evidence = original_item.pop(
            "evidence"
        )

        correction_item = {

            "correction_id":
                correction_id,

            "category":
                rejection["category"],

            "original_claim":
                original_item,

            "rejected_quotation":
                original_evidence,

            "diagnostic_type":
                rejection["diagnostic_type"]
        }

        grouped_items[source].append(
            correction_item
        )

        correction_mapping[correction_id] = (
            deepcopy(rejection)
        )

    return {

        "grouped_items":
            grouped_items,

        "correction_mapping":
            correction_mapping
    }


# ==========================================
# 3. RECURSIVE PRIVACY FILTER
# ==========================================

def sanitize_correction_data(value):

    if isinstance(value, str):

        return redact_personal_information(
            value
        )["redacted_text"]

    if isinstance(value, list):

        return [
            sanitize_correction_data(item)
            for item in value
        ]

    if isinstance(value, dict):

        return {
            key: sanitize_correction_data(item)
            for key, item in value.items()
        }

    return value


# ==========================================
# 4. CORRECTION ID VALIDATION
# ==========================================

def validate_correction_ids(
    requested_items: list[dict],
    returned_corrections: list[dict]
) -> None:

    expected_ids = {

        item["correction_id"]

        for item in requested_items
    }

    returned_ids = [

        item["correction_id"]

        for item in returned_corrections
    ]

    if len(returned_ids) != len(
        set(returned_ids)
    ):

        raise ValueError(
            "Duplicate AI correction IDs."
        )

    if expected_ids != set(returned_ids):

        raise ValueError(
            "AI correction IDs do not match "
            "the requested evidence items."
        )


# ==========================================
# 5. REQUEST STRUCTURED AI CORRECTIONS
# ==========================================

def request_ai_corrections(
    client,
    source_type: str,
    source_text: str,
    unresolved_items: list[dict]
) -> tuple[list[dict], str]:

    safe_source = redact_personal_information(
        source_text
    )["redacted_text"]

    safe_items = sanitize_correction_data(
        unresolved_items
    )

    messages = build_evidence_correction_messages(

        source_type=source_type,

        source_text=safe_source,

        unresolved_items=safe_items
    )

    response_format = {

        "type": "json_schema",

        "json_schema": {

            "name":
                "hireiq_evidence_correction",

            "strict":
                True,

            "schema":
                EvidenceCorrectionResponse
                .model_json_schema()
        }
    }

    response_text, used_model = (
        generate_with_fallback(

            client=client,

            messages=messages,

            response_format=response_format
        )
    )

    if (
        not isinstance(response_text, str)
        or not response_text.strip()
    ):

        raise ValueError(
            "AI returned an empty correction response."
        )

    try:

        validated_response = (
            EvidenceCorrectionResponse
            .model_validate_json(response_text)
        )

    except ValidationError as error:

        logger.warning(
            "Evidence correction schema validation "
            "failed. Error count: %s",
            error.error_count()
        )

        raise ValueError(
            "AI returned an invalid evidence "
            "correction response."
        ) from None

    corrections = [

        item.model_dump()

        for item in validated_response.corrections
    ]

    validate_correction_ids(

        requested_items=unresolved_items,

        returned_corrections=corrections
    )

    return corrections, used_model


# ==========================================
# 6. PREPARE SEMANTIC VALIDATION ITEMS
# ==========================================

def prepare_semantic_items(
    extraction: dict,
    corrections: list[dict],
    correction_mapping: dict,
    source_type: str,
    source_text: str
) -> list[dict]:

    semantic_items = []

    for correction in corrections:

        correction_id = correction[
            "correction_id"
        ]

        if correction_id not in correction_mapping:

            raise ValueError(
                "Unknown evidence correction ID."
            )

        rejection = correction_mapping[
            correction_id
        ]

        if rejection["source"] != source_type:

            raise ValueError(
                "Correction source mismatch."
            )

        quotation = correction[
            "corrected_evidence"
        ]

        # Null corrections cannot be verified.

        if quotation is None:

            continue

        # Reject fabricated quotations locally.

        if not evidence_exists(
            quotation,
            source_text
        ):

            continue

        original_claim = deepcopy(
            get_original_item(
                extraction,
                rejection
            )
        )

        original_claim.pop(
            "evidence",
            None
        )

        semantic_items.append(
            {

                "correction_id":
                    correction_id,

                "category":
                    rejection["category"],

                "original_claim":
                    original_claim,

                "corrected_evidence":
                    quotation
            }
        )

    return semantic_items


# ==========================================
# 7. APPLY SEMANTICALLY VERIFIED CORRECTIONS
# ==========================================

def apply_ai_corrections(
    extraction: dict,
    corrections: list[dict],
    correction_mapping: dict,
    source_type: str,
    source_text: str
) -> dict:

    corrected_extraction = deepcopy(
        extraction
    )

    correction_records = []

    accepted_count = 0

    semantic_rejected_count = 0

    semantic_validation_batches = 0

    semantic_model = None

    semantic_decisions = {}

    # --------------------------------------
    # Prepare eligible semantic items.
    # --------------------------------------

    semantic_items = prepare_semantic_items(

        extraction=extraction,

        corrections=corrections,

        correction_mapping=correction_mapping,

        source_type=source_type,

        source_text=source_text
    )

    # --------------------------------------
    # Perform semantic validation only
    # when eligible quotations exist.
    # --------------------------------------

    if semantic_items:

        semantic_report = validate_semantic_evidence(

            source_type=source_type,

            source_text=source_text,

            evidence_items=semantic_items
        )

        semantic_validation_batches = (
            semantic_report["ai_validation_batches"]
        )

        semantic_model = semantic_report[
            "model_used"
        ]

        returned_decisions = semantic_report[
            "decisions"
        ]

        semantic_decisions = {

            item["correction_id"]: item

            for item in returned_decisions
        }

        expected_ids = {

            item["correction_id"]

            for item in semantic_items
        }

        if (
            len(returned_decisions)
            != len(semantic_decisions)

            or set(semantic_decisions)
            != expected_ids
        ):

            raise ValueError(
                "Incomplete or invalid semantic "
                "validation decisions."
            )

    # --------------------------------------
    # Apply only fully supported corrections.
    # --------------------------------------

    for correction in corrections:

        correction_id = correction[
            "correction_id"
        ]

        rejection = correction_mapping[
            correction_id
        ]

        quotation = correction[
            "corrected_evidence"
        ]

        accepted = False

        semantic_verdict = None

        semantic_verified = False

        if quotation is None:

            reason = (
                "insufficient_source_evidence"
            )

        elif not evidence_exists(
            quotation,
            source_text
        ):

            reason = (
                "unsupported_ai_quotation"
            )

        else:

            decision = semantic_decisions.get(
                correction_id
            )

            if decision is None:

                reason = (
                    "semantic_verification_missing"
                )

                semantic_rejected_count += 1

            else:

                semantic_verdict = decision[
                    "verdict"
                ]

                semantic_verified = (

                    semantic_verdict == "Supported"

                    and decision["accepted"] is True
                )

                if not semantic_verified:

                    reason = (
                        "semantic_verification_rejected"
                    )

                    semantic_rejected_count += 1

                else:

                    original_item = get_original_item(

                        corrected_extraction,

                        rejection
                    )

                    # Modify only the quotation.

                    original_item["evidence"] = (
                        quotation
                    )

                    accepted = True

                    accepted_count += 1

                    reason = (
                        "source_and_semantic_verified"
                    )

        correction_records.append(
            {

                "correction_id":
                    correction_id,

                "source":
                    source_type,

                "category":
                    rejection["category"],

                "item_index":
                    rejection["item_index"],

                "accepted":
                    accepted,

                "reason":
                    reason,

                "semantic_verdict":
                    semantic_verdict,

                "semantic_verified":
                    semantic_verified
            }
        )

    return {

        "corrected_extraction":
            corrected_extraction,

        "accepted_count":
            accepted_count,

        "correction_records":
            correction_records,

        "semantic_checked_count":
            len(semantic_items),

        "semantic_rejected_count":
            semantic_rejected_count,

        "semantic_validation_batches":
            semantic_validation_batches,

        "semantic_model":
            semantic_model
    }


# ==========================================
# 8. PRINT PRIVACY-SAFE REPORT
# ==========================================

def print_ai_correction_report(
    report: dict
) -> None:

    print("\n" + "=" * 60)

    print("HIREIQ AI EVIDENCE CORRECTION REPORT")

    print("=" * 60)

    print(
        "Correction Version:",
        report["correction_version"]
    )

    print(
        "Initially Unresolved:",
        report["initial_unresolved_count"]
    )

    print(
        "AI Corrected Quotations:",
        report["ai_corrected_count"]
    )

    print(
        "Remaining Unresolved:",
        report["remaining_unresolved_count"]
    )

    print(
        "Correction Rate:",
        report["ai_correction_rate"]
    )

    print(
        "Final Verification Rate:",
        report["final_verification_rate"]
    )

    print(
        "All Quotations Verified:",
        report["all_quotations_verified"]
    )

    print(
        "AI Correction Batches:",
        report["ai_correction_batches"]
    )

    print(
        "Semantic Validation Enabled:",
        report["semantic_validation_enabled"]
    )

    print(
        "Semantic Evidence Checked:",
        report["semantic_checked_count"]
    )

    print(
        "Semantic Rejections:",
        report["semantic_rejected_count"]
    )

    print(
        "Semantic Validation Batches:",
        report["semantic_validation_batches"]
    )

    print(
        "Total Logical AI Batches:",
        report["total_ai_batches"]
    )

    print(
        "Correction Models:",
        report["models_used"]
    )

    print(
        "Semantic Models:",
        report["semantic_models_used"]
    )

    print(
        "Processing Time:",
        report["processing_time"],
        "seconds"
    )

    print("\n--- CORRECTION OUTCOMES ---")

    for reason, count in report[
        "correction_outcomes"
    ].items():

        print(f"{reason}: {count}")

    print("=" * 60)


# ==========================================
# 9. MAIN AI EVIDENCE CORRECTION ENGINE
# ==========================================

def correct_extraction_evidence_with_ai(
    extraction: dict,
    resume_text: str,
    job_description: str
) -> dict:

    start_time = perf_counter()

    # --------------------------------------
    # Validate original extraction.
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

    rejected_evidence = initial_report[
        "rejected_evidence"
    ]

    initial_unresolved_count = len(
        rejected_evidence
    )

    corrected_extraction = deepcopy(
        extraction
    )

    correction_records = []

    models_used = []

    semantic_models_used = []

    ai_correction_batches = 0

    ai_corrected_count = 0

    semantic_checked_count = 0

    semantic_rejected_count = 0

    semantic_validation_batches = 0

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

    source_documents = {

        "Resume":
            safe_resume,

        "Job Description":
            safe_job_description
    }

    # --------------------------------------
    # Skip AI if no correction is needed.
    # --------------------------------------

    if initial_unresolved_count > 0:

        prepared_items = prepare_correction_items(

            extraction=corrected_extraction,

            rejected_evidence=rejected_evidence
        )

        grouped_items = prepared_items[
            "grouped_items"
        ]

        correction_mapping = prepared_items[
            "correction_mapping"
        ]

        client = get_ai_client()

        # ----------------------------------
        # Process documents independently.
        # ----------------------------------

        for source_type, unresolved_items in (
            grouped_items.items()
        ):

            if not unresolved_items:

                continue

            source_text = source_documents[
                source_type
            ]

            print(
                f"\nCorrecting {len(unresolved_items)} "
                f"unresolved items from {source_type}."
            )

            ai_correction_batches += 1

            corrections, used_model = (
                request_ai_corrections(

                    client=client,

                    source_type=source_type,

                    source_text=source_text,

                    unresolved_items=unresolved_items
                )
            )

            if used_model not in models_used:

                models_used.append(
                    used_model
                )

            applied_result = apply_ai_corrections(

                extraction=corrected_extraction,

                corrections=corrections,

                correction_mapping=correction_mapping,

                source_type=source_type,

                source_text=source_text
            )

            corrected_extraction = applied_result[
                "corrected_extraction"
            ]

            ai_corrected_count += applied_result[
                "accepted_count"
            ]

            semantic_checked_count += applied_result[
                "semantic_checked_count"
            ]

            semantic_rejected_count += applied_result[
                "semantic_rejected_count"
            ]

            semantic_validation_batches += applied_result[
                "semantic_validation_batches"
            ]

            semantic_model = applied_result[
                "semantic_model"
            ]

            if (
                semantic_model

                and semantic_model
                not in semantic_models_used
            ):

                semantic_models_used.append(
                    semantic_model
                )

            correction_records.extend(
                applied_result["correction_records"]
            )

    # --------------------------------------
    # Final strict evidence revalidation.
    # --------------------------------------

    final_validation = (
        validate_extraction_evidence(

            extraction=corrected_extraction,

            resume_text=resume_text,

            job_description=job_description
        )
    )

    final_report = final_validation[
        "evidence_validation"
    ]

    remaining_unresolved_count = final_report[
        "rejected_evidence_count"
    ]

    correction_rate = (

        round(
            ai_corrected_count
            / initial_unresolved_count
            * 100,
            2
        )

        if initial_unresolved_count > 0

        else None
    )

    total_ai_batches = (

        ai_correction_batches

        + semantic_validation_batches
    )

    # --------------------------------------
    # Build final correction metadata.
    # --------------------------------------

    correction_report = {

        "correction_version":
            CORRECTION_VERSION,

        "correction_required":
            initial_unresolved_count > 0,

        "initial_unresolved_count":
            initial_unresolved_count,

        "ai_corrected_count":
            ai_corrected_count,

        "remaining_unresolved_count":
            remaining_unresolved_count,

        "ai_correction_rate":
            correction_rate,

        "initial_verification_rate":
            initial_report["verification_rate"],

        "final_verification_rate":
            final_report["verification_rate"],

        "all_quotations_verified":
            final_report["all_quotations_verified"],

        "requires_further_recovery":
            remaining_unresolved_count > 0,

        "ai_correction_batches":
            ai_correction_batches,

        "semantic_validation_enabled":
            True,

        "semantic_checked_count":
            semantic_checked_count,

        "semantic_rejected_count":
            semantic_rejected_count,

        "semantic_validation_batches":
            semantic_validation_batches,

        "total_ai_batches":
            total_ai_batches,

        "models_used":
            models_used,

        "semantic_models_used":
            semantic_models_used,

        "correction_records":
            correction_records,

        "correction_outcomes":
            dict(
                Counter(
                    item["reason"]
                    for item in correction_records
                )
            ),

        "processing_time":
            round(
                perf_counter() - start_time,
                4
            )
    }

    print_ai_correction_report(
        correction_report
    )

    return {

        "corrected_extraction":
            corrected_extraction,

        "validated_extraction":
            final_validation,

        "evidence_validation":
            final_report,

        "correction_metadata":
            correction_report
    }
