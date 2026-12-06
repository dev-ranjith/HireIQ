
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    StringConstraints
)


# ==========================================
# 1. COMMON DATA TYPES
# ==========================================

NonEmptyText = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1
    )
]


# ==========================================
# 2. CANDIDATE SKILL EVIDENCE
# ==========================================

class SkillEvidence(BaseModel):

    model_config = ConfigDict(extra="forbid")

    skill_name: NonEmptyText

    evidence: NonEmptyText

    evidence_type: Literal[
        "Explicitly Listed",
        "Project",
        "Professional Experience",
        "Internship",
        "Coursework",
        "Certification"
    ]


# ==========================================
# 3. PROJECT EVIDENCE
# ==========================================

class ProjectEvidence(BaseModel):

    model_config = ConfigDict(extra="forbid")

    project_name: NonEmptyText

    description: NonEmptyText

    technologies: list[NonEmptyText]

    evidence: NonEmptyText


# ==========================================
# 4. EDUCATION EVIDENCE
# ==========================================

class EducationEvidence(BaseModel):

    model_config = ConfigDict(extra="forbid")

    qualification: NonEmptyText

    field_of_study: NonEmptyText | None

    evidence: NonEmptyText


# ==========================================
# 5. EXPERIENCE EVIDENCE
# ==========================================

class ExperienceEvidence(BaseModel):

    model_config = ConfigDict(extra="forbid")

    role: NonEmptyText

    experience_type: Literal[
        "Professional",
        "Internship",
        "Freelance",
        "Volunteer",
        "Other"
    ]

    duration: NonEmptyText | None

    responsibilities: list[NonEmptyText]

    evidence: NonEmptyText


# ==========================================
# 6. JOB REQUIREMENT EVIDENCE
# ==========================================

class JobRequirement(BaseModel):

    model_config = ConfigDict(extra="forbid")

    requirement: NonEmptyText

    category: Literal[
        "Skill",
        "Experience",
        "Education",
        "Certification",
        "Responsibility",
        "Other"
    ]

    priority: Literal[
        "Required",
        "Preferred",
        "Unspecified"
    ]

    evidence: NonEmptyText


# ==========================================
# 7. RESUME EXTRACTION SCHEMA
# ==========================================

class ResumeExtraction(BaseModel):

    model_config = ConfigDict(extra="forbid")

    skills: list[SkillEvidence]

    projects: list[ProjectEvidence]

    education: list[EducationEvidence]

    experience: list[ExperienceEvidence]

    certifications: list[NonEmptyText]

    achievements: list[NonEmptyText]

    career_level: Literal[
        "Fresher",
        "Entry Level",
        "Experienced",
        "Unknown"
    ]


# ==========================================
# 8. JOB DESCRIPTION EXTRACTION SCHEMA
# ==========================================

class JobDescriptionExtraction(BaseModel):

    model_config = ConfigDict(extra="forbid")

    target_role: NonEmptyText

    requirements: list[JobRequirement]

    experience_requirement: NonEmptyText | None

    education_requirement: NonEmptyText | None

    accepts_freshers: bool | None

    responsibilities: list[NonEmptyText]


# ==========================================
# 9. INDEPENDENT RESUME AI RESPONSE
# ==========================================

class ResumeAIResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    resume: ResumeExtraction


# ==========================================
# 10. INDEPENDENT JOB DESCRIPTION RESPONSE
# ==========================================

class JobDescriptionAIResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    job_description: JobDescriptionExtraction


# ==========================================
# 11. COMPLETE AI EXTRACTION RESPONSE
# ==========================================

class AIExtractionResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    resume: ResumeExtraction

    job_description: JobDescriptionExtraction
