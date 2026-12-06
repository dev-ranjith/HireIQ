
from utils.similarity import calculate_similarity
from utils.skill_analyzer import analyze_skills


SKILL_WEIGHT = 0.7
TEXT_WEIGHT = 0.3


def calculate_match(
    resume_text: str,
    job_description: str
) -> dict:
    """Calculate the overall resume-to-job match score."""

    # Calculate textual similarity
    text_score = calculate_similarity(
        resume_text,
        job_description
    )

    # Perform skill gap analysis
    skill_analysis = analyze_skills(
        resume_text,
        job_description
    )

    skill_score = skill_analysis["skill_score"]

    # Calculate weighted match score
    if skill_score is not None:
        match_score = (
            skill_score * SKILL_WEIGHT
            + text_score * TEXT_WEIGHT
        )
        scoring_method = "Weighted matching"

    else:
        match_score = text_score
        scoring_method = "Text similarity only"

    # Round the final score
    match_score = round(match_score, 2)

    # Return combined analysis
    return {
        **skill_analysis,
        "text_similarity": text_score,
        "match_score": match_score,
        "scoring_method": scoring_method
    }
