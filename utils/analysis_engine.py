
from time import perf_counter

from utils.pdf_parser import extract_pdf_text
from utils.matching_engine import calculate_match
from utils.recommendation_engine import generate_recommendations


# Application limits
MAX_FILE_SIZE = 5 * 1024 * 1024
MIN_JD_LENGTH = 30
MAX_JD_LENGTH = 20000


def analyze_resume(
    pdf_bytes: bytes,
    job_description: str
) -> dict:
    """
    Execute the complete HireIQ resume analysis pipeline.
    """

    start_time = perf_counter()

    # Step 1: Validate resume
    if not pdf_bytes:
        raise ValueError("Please upload a resume.")

    if len(pdf_bytes) > MAX_FILE_SIZE:
        raise ValueError("Resume file must be 5 MB or smaller.")

    # Step 2: Validate job description
    job_description = job_description.strip()

    if len(job_description) < MIN_JD_LENGTH:
        raise ValueError(
            "Please enter a detailed job description "
            "with at least 30 characters."
        )

    if len(job_description) > MAX_JD_LENGTH:
        raise ValueError(
            "Job description must not exceed 20,000 characters."
        )

    # Step 3: Extract resume text
    resume_text = extract_pdf_text(pdf_bytes)

    # Step 4: Calculate matching scores
    result = calculate_match(
        resume_text,
        job_description
    )

    # Step 5: Generate personalized recommendations
    recommendations = generate_recommendations(result)

    # Step 6: Calculate processing time
    processing_time = round(
        perf_counter() - start_time,
        4
    )

    # Step 7: Return complete analysis
    return {
        **result,
        "recommendations": recommendations,
        "processing_time": processing_time,
        "resume_word_count": len(resume_text.split()),
        "job_description_word_count": len(
            job_description.split()
        )
    }
