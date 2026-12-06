
from utils.skill_extractor import extract_skills


def analyze_skills(
    resume_text: str,
    job_description: str
) -> dict:
    """Analyze matching, missing and additional skills."""

    # Extract skills from both documents
    resume_skills = set(extract_skills(resume_text))
    job_skills = set(extract_skills(job_description))

    # Identify matching skills
    matching_skills = resume_skills & job_skills

    # Identify missing skills
    missing_skills = job_skills - resume_skills

    # Identify additional skills
    additional_skills = resume_skills - job_skills

    # Calculate skill coverage percentage
    if job_skills:
        skill_score = (
            len(matching_skills) / len(job_skills)
        ) * 100
    else:
        skill_score = None

    # Return structured results
    return {
        "resume_skills": sorted(resume_skills),
        "job_skills": sorted(job_skills),
        "matching_skills": sorted(matching_skills),
        "missing_skills": sorted(missing_skills),
        "additional_skills": sorted(additional_skills),
        "total_resume_skills": len(resume_skills),
        "total_job_skills": len(job_skills),
        "skill_score": (
            round(skill_score, 2)
            if skill_score is not None
            else None
        )
    }
