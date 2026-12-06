
from time import perf_counter

import pymupdf

from utils.pdf_parser import extract_pdf_text
from utils.ai_pipeline import analyze_with_pipeline

from utils.privacy_review import (
    prepare_privacy_review,
    validate_privacy_consent
)


# ==========================================
# APPLICATION LIMITS
# ==========================================

MAX_FILE_SIZE = 5 * 1024 * 1024

MAX_PDF_PAGES = 20

MIN_RESUME_LENGTH = 30
MAX_RESUME_LENGTH = 50000

MIN_JD_LENGTH = 30
MAX_JD_LENGTH = 20000


# ==========================================
# VALIDATE DOCUMENT LENGTHS
# ==========================================

def validate_document_lengths(
    resume_text: str,
    job_description: str
):

    resume_length = len(resume_text.strip())

    jd_length = len(job_description.strip())

    if resume_length < MIN_RESUME_LENGTH:

        raise ValueError(
            "Resume must contain at least "
            "30 readable characters."
        )

    if resume_length > MAX_RESUME_LENGTH:

        raise ValueError(
            "Resume text exceeds the "
            "50,000 character limit."
        )

    if jd_length < MIN_JD_LENGTH:

        raise ValueError(
            "Job description must contain "
            "at least 30 characters."
        )

    if jd_length > MAX_JD_LENGTH:

        raise ValueError(
            "Job description exceeds the "
            "20,000 character limit."
        )


# ==========================================
# PHASE 1: PREPARE DOCUMENTS FOR REVIEW
# ==========================================

def prepare_resume_analysis(
    pdf_bytes: bytes,
    job_description: str
) -> dict:

    start_time = perf_counter()

    # Validate uploaded file

    if not pdf_bytes:

        raise ValueError(
            "Please upload your resume."
        )

    if len(pdf_bytes) > MAX_FILE_SIZE:

        raise ValueError(
            "Resume file must be 5 MB or smaller."
        )

    # Validate job description

    job_description = job_description.strip()

    if len(job_description) < MIN_JD_LENGTH:

        raise ValueError(
            "Please enter a detailed job description."
        )

    if len(job_description) > MAX_JD_LENGTH:

        raise ValueError(
            "Job description exceeds the character limit."
        )

    # Validate PDF structure and page count

    try:

        with pymupdf.open(
            stream=pdf_bytes,
            filetype="pdf"
        ) as document:

            if not document.is_pdf:

                raise ValueError(
                    "Please upload a valid PDF file."
                )

            if document.needs_pass:

                raise ValueError(
                    "Password-protected PDFs "
                    "are not supported."
                )

            page_count = len(document)

            if page_count == 0:

                raise ValueError(
                    "The PDF contains no pages."
                )

            if page_count > MAX_PDF_PAGES:

                raise ValueError(
                    "Resume must contain "
                    "20 pages or fewer."
                )

    except pymupdf.FileDataError:

        raise ValueError(
            "Invalid or damaged PDF file."
        ) from None

    # Extract resume text locally

    resume_text = extract_pdf_text(
        pdf_bytes
    )

    # Validate extracted document lengths

    validate_document_lengths(
        resume_text,
        job_description
    )

    # Prepare documents for manual privacy review

    review_result = prepare_privacy_review(
        resume_text,
        job_description
    )

    # Add document metadata

    review_result["page_count"] = page_count

    review_result["file_size_mb"] = round(
        len(pdf_bytes) / (1024 * 1024),
        3
    )

    review_result["preparation_time"] = round(
        perf_counter() - start_time,
        3
    )

    return review_result


# ==========================================
# PHASE 2: ANALYZE REVIEWED DOCUMENTS
# ==========================================

def analyze_reviewed_resume(
    reviewed_resume: str,
    reviewed_job_description: str,
    review_confirmed: bool,
    non_personal_confirmed: bool,
    consent_given: bool
) -> dict:

    start_time = perf_counter()

    # Enforce privacy review and consent

    validated_documents = validate_privacy_consent(
        reviewed_resume=reviewed_resume,
        reviewed_job_description=(
            reviewed_job_description
        ),
        review_confirmed=review_confirmed,
        non_personal_confirmed=(
            non_personal_confirmed
        ),
        consent_given=consent_given
    )

    resume_text = validated_documents[
        "resume_text"
    ]

    job_description = validated_documents[
        "job_description"
    ]

    # Validate edited documents again

    validate_document_lengths(
        resume_text,
        job_description
    )

    # Generate analysis using AI Pipeline 2.1

    result = analyze_with_pipeline(
        resume_text,
        job_description
    )

    # Add application metadata

    result["analysis_method"] = (
        "Multi-Stage Evidence-Grounded AI Analysis"
    )

    result["privacy_review_completed"] = True

    result["user_consent_confirmed"] = True

    result["total_analysis_time"] = round(
        perf_counter() - start_time,
        3
    )

    return result
