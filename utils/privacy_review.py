
from utils.privacy_filter import redact_personal_information


PRIVACY_NOTICE = """
HireIQ uses AI to analyze your resume and job description.

We automatically remove detected personal information
before sending text to Groq for AI analysis.

Automatic filtering may not detect every personal detail.

Review your information and remove unnecessary
personal or confidential details before continuing.

Only upload documents you are authorized to share.
"""


def prepare_privacy_review(
    resume_text: str,
    job_description: str
) -> dict:

    if not resume_text.strip():
        raise ValueError("Resume text is empty.")

    if not job_description.strip():
        raise ValueError("Job description is empty.")

    resume_result = redact_personal_information(
        resume_text
    )

    jd_result = redact_personal_information(
        job_description
    )

    return {
        "reviewed_resume":
            resume_result["redacted_text"],

        "reviewed_job_description":
            jd_result["redacted_text"],

        "resume_redactions":
            resume_result["total_redactions"],

        "job_description_redactions":
            jd_result["total_redactions"],

        "total_redactions":
            resume_result["total_redactions"]
            + jd_result["total_redactions"],

        "privacy_notice":
            PRIVACY_NOTICE
    }


def validate_privacy_consent(
    reviewed_resume: str,
    reviewed_job_description: str,
    review_confirmed: bool,
    non_personal_confirmed: bool,
    consent_given: bool
) -> dict:

    if not reviewed_resume.strip():
        raise ValueError("Resume cannot be empty.")

    if not reviewed_job_description.strip():
        raise ValueError(
            "Job description cannot be empty."
        )

    if not review_confirmed:
        raise ValueError(
            "Please review your information."
        )

    if not non_personal_confirmed:
        raise ValueError(
            "Please confirm that unnecessary personal "
            "and confidential details have been removed."
        )

    if not consent_given:
        raise ValueError(
            "Please consent to AI processing."
        )

    resume_check = redact_personal_information(
        reviewed_resume
    )

    jd_check = redact_personal_information(
        reviewed_job_description
    )

    if (
        resume_check["total_redactions"] > 0
        or jd_check["total_redactions"] > 0
    ):

        raise ValueError(
            "Potential personal information detected. "
            "Please remove it before continuing."
        )

    return {
        "resume_text":
            reviewed_resume.strip(),

        "job_description":
            reviewed_job_description.strip(),

        "review_confirmed":
            True,

        "non_personal_confirmed":
            True,

        "consent_given":
            True
    }
