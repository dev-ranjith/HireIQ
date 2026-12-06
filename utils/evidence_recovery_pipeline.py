
from copy import deepcopy
from time import perf_counter

from utils.evidence_recovery import (
    recover_extraction_evidence
)

from utils.evidence_correction_engine import (
    correct_extraction_evidence_with_ai
)

from utils.evidence_validator import (
    validate_extraction_evidence
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

RECOVERY_PIPELINE_VERSION = "1.0"


# ==========================================
# 2. INPUT VALIDATION
# ==========================================

def validate_pipeline_inputs(
    extraction: dict,
    resume_text: str,
    job_description: str
) -> None:

    if not isinstance(extraction, dict):

        raise ValueError(
            "Extraction must be a dictionary."
        )

    if not extraction:

        raise ValueError(
            "Extraction cannot be empty."
        )

    if (
        "resume" not in extraction
        or "job_description" not in extraction
    ):

        raise ValueError(
            "Extraction must contain resume "
            "and job description data."
        )

    if (
        not isinstance(resume_text, str)
        or not resume_text.strip()
    ):

        raise ValueError(
            "Resume text cannot be empty."
        )

    if (
        not isinstance(job_description, str)
        or not job_description.strip()
    ):

        raise ValueError(
            "Job description cannot be empty."
        )


# ==========================================
# 3. PRINT PIPELINE REPORT
# ==========================================

def print_recovery_pipeline_report(
    report: dict
) -> None:

    print("\n" + "=" * 60)

    print("HIREIQ UNIFIED EVIDENCE RECOVERY REPORT")

    print("=" * 60)

    print(
        "Pipeline Version:",
        report["pipeline_version"]
    )

    print(
        "Initial Evidence Checked:",
        report["initial_evidence_checked"]
    )

    print(
        "Initially Rejected:",
        report["initial_rejected_count"]
    )

    print(
        "Initial Verification Rate:",
        report["initial_verification_rate"]
    )

    print(
        "Locally Recovered:",
        report["locally_recovered_count"]
    )

    print(
        "AI Corrected:",
        report["ai_corrected_count"]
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
        "Remaining Rejected:",
        report["remaining_rejected_count"]
    )

    print(
        "Final Verification Rate:",
        report["final_verification_rate"]
    )

    print(
        "Verification Improvement:",
        report["verification_improvement"],
        "percentage points"
    )

    print(
        "Total Recovered:",
        report["total_recovered_count"]
    )

    print(
        "Overall Recovery Rate:",
        report["overall_recovery_rate"]
    )

    print(
        "AI Correction Batches:",
        report["ai_correction_batches"]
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
        "Local Recovery Time:",
        report["local_recovery_time"],
        "seconds"
    )

    print(
        "AI Correction Time:",
        report["ai_correction_time"],
        "seconds"
    )

    print(
        "Total Processing Time:",
        report["processing_time"],
        "seconds"
    )

    print(
        "All Quotations Verified:",
        report["all_quotations_verified"]
    )

    print(
        "Ready for AI Evaluation:",
        report["ready_for_evaluation"]
    )

    print(
        "Pipeline Status:",
        report["pipeline_status"]
    )

    print("=" * 60)


# ==========================================
# 4. MAIN UNIFIED RECOVERY PIPELINE
# ==========================================

def recover_and_validate_evidence(
    extraction: dict,
    resume_text: str,
    job_description: str
) -> dict:

    start_time = perf_counter()

    validate_pipeline_inputs(
        extraction=extraction,
        resume_text=resume_text,
        job_description=job_description
    )

    working_extraction = deepcopy(
        extraction
    )

    print("\n" + "=" * 60)

    print("HIREIQ EVIDENCE RECOVERY PIPELINE")

    print("=" * 60)

    # --------------------------------------
    # STAGE 1:
    # Initial validation and local recovery.
    # --------------------------------------

    print("\n--- STAGE 1: LOCAL EVIDENCE RECOVERY ---")

    local_start = perf_counter()

    local_result = recover_extraction_evidence(

        extraction=working_extraction,

        resume_text=resume_text,

        job_description=job_description
    )

    local_recovery_time = round(
        perf_counter() - local_start,
        4
    )

    local_metadata = local_result[
        "recovery_metadata"
    ]

    # IMPORTANT:
    # Use the unfiltered recovered extraction.
    # Unresolved evidence must remain available
    # for targeted AI correction.

    working_extraction = local_result[
        "recovered_extraction"
    ]

    local_evidence_report = local_result[
        "evidence_validation"
    ]

    initial_rejected_count = local_metadata[
        "initial_rejected_count"
    ]

    initial_verification_rate = local_metadata[
        "initial_verification_rate"
    ]

    locally_recovered_count = local_metadata[
        "locally_recovered_count"
    ]

    initial_evidence_checked = (
        local_evidence_report[
            "total_evidence_checked"
        ]
    )

    remaining_after_local = local_metadata[
        "remaining_rejected_count"
    ]

    # --------------------------------------
    # Initialize optional AI correction data.
    # --------------------------------------

    ai_corrected_count = 0

    semantic_checked_count = 0

    semantic_rejected_count = 0

    ai_correction_batches = 0

    semantic_validation_batches = 0

    ai_correction_time = 0.0

    correction_metadata = None

    correction_models = []

    semantic_models = []

    # --------------------------------------
    # STAGE 2:
    # Targeted AI correction.
    # --------------------------------------

    if remaining_after_local > 0:

        print(
            "\n--- STAGE 2: "
            "TARGETED AI EVIDENCE CORRECTION ---"
        )

        print(
            "Unresolved evidence after local recovery:",
            remaining_after_local
        )

        correction_start = perf_counter()

        correction_result = (
            correct_extraction_evidence_with_ai(

                extraction=working_extraction,

                resume_text=resume_text,

                job_description=job_description
            )
        )

        ai_correction_time = round(
            perf_counter() - correction_start,
            4
        )

        # Preserve the unfiltered extraction
        # until final strict validation.

        working_extraction = correction_result[
            "corrected_extraction"
        ]

        correction_metadata = correction_result[
            "correction_metadata"
        ]

        ai_corrected_count = correction_metadata[
            "ai_corrected_count"
        ]

        semantic_checked_count = correction_metadata[
            "semantic_checked_count"
        ]

        semantic_rejected_count = correction_metadata[
            "semantic_rejected_count"
        ]

        ai_correction_batches = correction_metadata[
            "ai_correction_batches"
        ]

        semantic_validation_batches = (
            correction_metadata[
                "semantic_validation_batches"
            ]
        )

        correction_models = correction_metadata[
            "models_used"
        ]

        semantic_models = correction_metadata[
            "semantic_models_used"
        ]

    else:

        print(
            "\n--- STAGE 2: "
            "AI CORRECTION SKIPPED ---"
        )

        print(
            "No unresolved quotations remain "
            "after local validation and recovery."
        )

    # --------------------------------------
    # STAGE 3:
    # Final strict evidence validation.
    # --------------------------------------

    print(
        "\n--- STAGE 3: "
        "FINAL STRICT EVIDENCE VALIDATION ---"
    )

    final_extraction = (
        validate_extraction_evidence(

            extraction=working_extraction,

            resume_text=resume_text,

            job_description=job_description
        )
    )

    final_report = final_extraction[
        "evidence_validation"
    ]

    remaining_rejected_count = final_report[
        "rejected_evidence_count"
    ]

    final_verification_rate = final_report[
        "verification_rate"
    ]

    all_quotations_verified = final_report[
        "all_quotations_verified"
    ]

    # --------------------------------------
    # STAGE 4:
    # Calculate recovery metrics.
    # --------------------------------------

    total_recovered_count = (

        initial_rejected_count

        - remaining_rejected_count
    )

    overall_recovery_rate = (

        round(
            total_recovered_count
            / initial_rejected_count
            * 100,
            2
        )

        if initial_rejected_count > 0

        else None
    )

    verification_improvement = round(

        final_verification_rate

        - initial_verification_rate,

        2
    )

    total_ai_batches = (

        ai_correction_batches

        + semantic_validation_batches
    )

    # --------------------------------------
    # STAGE 5:
    # Final evaluation readiness gate.
    # --------------------------------------

    ready_for_evaluation = (

        all_quotations_verified is True

        and remaining_rejected_count == 0

        and final_report[
            "total_evidence_checked"
        ] > 0

        and final_report[
            "verified_job_requirements"
        ] > 0
    )

    if ready_for_evaluation:

        pipeline_status = "READY_FOR_EVALUATION"

    elif remaining_rejected_count > 0:

        pipeline_status = "UNRESOLVED_EVIDENCE"

    else:

        pipeline_status = "INSUFFICIENT_EVIDENCE"

    # --------------------------------------
    # STAGE 6:
    # Build unified pipeline metadata.
    # --------------------------------------

    pipeline_metadata = {

        "pipeline_version":
            RECOVERY_PIPELINE_VERSION,

        "initial_evidence_checked":
            initial_evidence_checked,

        "initial_rejected_count":
            initial_rejected_count,

        "initial_verification_rate":
            initial_verification_rate,

        "locally_recovered_count":
            locally_recovered_count,

        "remaining_after_local":
            remaining_after_local,

        "ai_correction_required":
            remaining_after_local > 0,

        "ai_corrected_count":
            ai_corrected_count,

        "semantic_checked_count":
            semantic_checked_count,

        "semantic_rejected_count":
            semantic_rejected_count,

        "remaining_rejected_count":
            remaining_rejected_count,

        "total_recovered_count":
            total_recovered_count,

        "overall_recovery_rate":
            overall_recovery_rate,

        "final_verification_rate":
            final_verification_rate,

        "verification_improvement":
            verification_improvement,

        "all_quotations_verified":
            all_quotations_verified,

        "ready_for_evaluation":
            ready_for_evaluation,

        "pipeline_status":
            pipeline_status,

        "ai_correction_batches":
            ai_correction_batches,

        "semantic_validation_batches":
            semantic_validation_batches,

        "total_ai_batches":
            total_ai_batches,

        "correction_models":
            correction_models,

        "semantic_models":
            semantic_models,

        "local_recovery_time":
            local_recovery_time,

        "ai_correction_time":
            ai_correction_time,

        "processing_time":
            round(
                perf_counter() - start_time,
                4
            )
    }

    print_recovery_pipeline_report(
        pipeline_metadata
    )

    # --------------------------------------
    # STAGE 7:
    # Return unified recovery results.
    # --------------------------------------

    return {

        "recovered_extraction":
            working_extraction,

        "validated_extraction":
            final_extraction,

        "evidence_validation":
            final_report,

        "local_recovery_metadata":
            local_metadata,

        "ai_correction_metadata":
            correction_metadata,

        "recovery_pipeline_metadata":
            pipeline_metadata
    }
