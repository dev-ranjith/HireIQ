
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator
)


SOURCE_SCHEMA_VERSION = "1.0"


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

ResumeSourceID = Annotated[
    str,
    StringConstraints(
        pattern=r"^RES[0-9]{4,}$"
    )
]

JDSourceID = Annotated[
    str,
    StringConstraints(
        pattern=r"^JD[0-9]{4,}$"
    )
]


# ==========================================
# 2. BASE SOURCE REFERENCE MODELS
# ==========================================

class ResumeSourceReference(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    source_ids: Annotated[
        list[ResumeSourceID],
        Field(min_length=1)
    ]

    @field_validator("source_ids")
    @classmethod
    def validate_unique_ids(cls, value):

        if len(value) != len(set(value)):

            raise ValueError(
                "Duplicate resume source IDs."
            )

        return value


class JDSourceReference(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    source_ids: Annotated[
        list[JDSourceID],
        Field(min_length=1)
    ]

    @field_validator("source_ids")
    @classmethod
    def validate_unique_ids(cls, value):

        if len(value) != len(set(value)):

            raise ValueError(
                "Duplicate job description source IDs."
            )

        return value


# ==========================================
# 3. RESUME SKILL EXTRACTION
# ==========================================

class SourceSkillEvidence(ResumeSourceReference):

    skill_name: NonEmptyText

    evidence_type: Literal[
        "Explicitly Listed",
        "Project",
        "Professional Experience",
        "Internship",
        "Coursework",
        "Certification"
    ]


# ==========================================
# 4. PROJECT EXTRACTION
# ==========================================

class SourceProjectEvidence(ResumeSourceReference):

    project_name: NonEmptyText

    description: NonEmptyText

    technologies: list[NonEmptyText]


# ==========================================
# 5. EDUCATION EXTRACTION
# ==========================================

class SourceEducationEvidence(ResumeSourceReference):

    qualification: NonEmptyText

    field_of_study: NonEmptyText | None


# ==========================================
# 6. EXPERIENCE EXTRACTION
# ==========================================

class SourceExperienceEvidence(ResumeSourceReference):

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


# ==========================================
# 7. JOB REQUIREMENT EXTRACTION
# ==========================================

class SourceJobRequirement(JDSourceReference):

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


# ==========================================
# 8. COMPLETE RESUME EXTRACTION
# ==========================================

class SourceResumeExtraction(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    skills: list[SourceSkillEvidence]

    projects: list[SourceProjectEvidence]

    education: list[SourceEducationEvidence]

    experience: list[SourceExperienceEvidence]

    certifications: list[NonEmptyText]

    achievements: list[NonEmptyText]

    career_level: Literal[
        "Fresher",
        "Entry Level",
        "Experienced",
        "Unknown"
    ]


# ==========================================
# 9. COMPLETE JD EXTRACTION
# ==========================================

class SourceJDExtraction(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    target_role: NonEmptyText

    requirements: list[SourceJobRequirement]

    experience_requirement: NonEmptyText | None

    education_requirement: NonEmptyText | None

    accepts_freshers: bool | None

    responsibilities: list[NonEmptyText]


# ==========================================
# 10. INDEPENDENT AI RESPONSE MODELS
# ==========================================

class SourceResumeAIResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    resume: SourceResumeExtraction


class SourceJDAIResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    job_description: SourceJDExtraction


# ==========================================
# 11. COMBINED AI RESPONSE MODEL
# ==========================================

class SourceAIExtractionResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    resume: SourceResumeExtraction

    job_description: SourceJDExtraction
