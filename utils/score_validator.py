
from copy import deepcopy

from utils.ai_schema import AIAnalysisResponse
from utils.ai_extraction_schema import AIExtractionResponse


# ==========================================
# 1. EXPERIENCE SCORE APPLICABILITY
# ==========================================

def determine_experience_applicability(
    extraction: dict
) -> dict:

    resume = extraction["resume"]

    job_description = extraction["job_description"]

    documented_experience = resume["experience"]

    accepts_freshers = job_description[
        "accepts_freshers"
    ]

    requirements = job_description["requirements"]

    required_experience = [
        item for item in requirements
        if item["category"] == "Experience"
        and item["priority"] == "Required"
    ]

    preferred_experience = [
        item for item in requirements
        if item["category"] == "Experience"
        and item["priority"] == "Preferred"
    ]

    unspecified_experience = [
        item for item in requirements
        if item["category"] == "Experience"
        and item["priority"] == "Unspecified"
    ]

    # Mandatory requirements take precedence
    # over general fresher eligibility.

    if required_experience:

        return {
            "experience_applicable": True,

            "reason": (
                "The job contains explicit mandatory "
                "experience requirements. Missing candidate "
                "experience must be evaluated, not excluded."
            )
        }

    if accepts_freshers is False:

        return {
            "experience_applicable": True,

            "reason": (
                "The job does not accept candidates "
                "without the required experience."
            )
        }

    if documented_experience:

        return {
            "experience_applicable": True,

            "reason": (
                "The resume contains documented "
                "work experience."
            )
        }

    if preferred_experience:

        return {
            "experience_applicable": True,

            "reason": (
                "Experience is preferred but not mandatory. "
                "Its absence must not be treated as "
                "failure of a mandatory requirement."
            )
        }

    if unspecified_experience:

        return {
            "experience_applicable": None,

            "reason": (
                "The job mentions experience but does "
                "not clearly specify its priority."
            )
        }

    if accepts_freshers is True:

        return {
            "experience_applicable": False,

            "reason": (
                "The job accepts freshers and no mandatory "
                "experience requirement was identified."
            )
        }

    experience_requirement = job_description.get(
        "experience_requirement"
    )

    if experience_requirement:

        return {
            "experience_applicable": None,

            "reason": (
                "Experience information exists but its "
                "applicability requires further AI assessment."
            )
        }

    return {
        "experience_applicable": None,

        "reason": (
            "Experience applicability cannot be "
            "conclusively determined."
        )
    }


# ==========================================
# 2. VALIDATE AI SCORE APPLICABILITY
# ==========================================

def validate_score_applicability(
    analysis: dict,
    extraction: dict
) -> dict:

    if not isinstance(analysis, dict):

        raise ValueError(
            "Analysis must be a dictionary."
        )

    if not isinstance(extraction, dict):

        raise ValueError(
            "Extraction must be a dictionary."
        )


    # ======================================
    # 3. VALIDATE INPUT STRUCTURES
    # ======================================

    analysis_fields = {
        field: analysis[field]

        for field in AIAnalysisResponse.model_fields

        if field in analysis
    }

    AIAnalysisResponse.model_validate(
        analysis_fields
    )

    AIExtractionResponse.model_validate({
        "resume": extraction.get("resume"),

        "job_description": extraction.get(
            "job_description"
        )
    })


    # ======================================
    # 4. PRESERVE ORIGINAL ANALYSIS
    # ======================================

    validated_analysis = deepcopy(analysis)

    applicability = (
        determine_experience_applicability(
            extraction
        )
    )

    experience_applicable = applicability[
        "experience_applicable"
    ]

    original_experience_score = (
        validated_analysis["experience_score"]
    )

    issues = []


    # ======================================
    # 5. DETECT INVALID EXPERIENCE SCORING
    # ======================================

    if (
        experience_applicable is False
        and original_experience_score is not None
    ):

        issues.append({
            "field": "experience_score",

            "issue": (
                "An experience score was generated "
                "when experience was not applicable."
            ),

            "expected_value": None,

            "actual_value": original_experience_score
        })



    if (
        experience_applicable is True
        and original_experience_score is None
    ):

        issues.append({
            "field": "experience_score",

            "issue": (
                "Experience is applicable to this job, "
                "but the AI returned a null score. "
                "Evaluate documented experience against "
                "the job requirements. Missing evidence "
                "must not be treated as non-applicability. "
                "Reassess the overall match score and "
                "score reasoning accordingly."
            ),

            "expected_value": (
                "An evidence-based numeric score "
                "between 0 and 100"
            ),

            "actual_value": None
        })


    # ======================================
    # 6. VALIDATION REPORT
    # ======================================

    validation_report = {
        "validation_passed": len(issues) == 0,

        "experience_applicable":
            experience_applicable,

        "experience_applicability_reason":
            applicability["reason"],

        "issues_detected": len(issues),

        "issues": issues,

        "scores_modified": False
    }

    validated_analysis[
        "score_validation"
    ] = validation_report

    return validated_analysis
