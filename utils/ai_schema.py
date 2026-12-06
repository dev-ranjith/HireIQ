
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    StringConstraints
)


# Non-empty text fields
NonEmptyText = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1
    )
]


# Scores must be between 0 and 100
Score = Annotated[
    float,
    Field(ge=0, le=100, strict=True)
]


class ProjectAnalysis(BaseModel):

    model_config = ConfigDict(extra="forbid")

    project_name: NonEmptyText

    relevance: Literal[
        "High",
        "Moderate",
        "Low"
    ]

    evidence: NonEmptyText



class PartialSkillMatch(BaseModel):

    model_config = ConfigDict(extra="forbid")

    requirement: NonEmptyText
    documented_evidence: NonEmptyText
    remaining_gap: NonEmptyText


class AIAnalysisResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    # Candidate information
    target_role: NonEmptyText
    candidate_summary: NonEmptyText

    # AI-generated scores
    overall_match_score: Score
    technical_skill_score: Score
    experience_score: Score | None
    project_relevance_score: Score | None
    education_score: Score | None
    resume_quality_score: Score

    # Skill intelligence
    matching_skills: list[NonEmptyText]
    partially_matched_skills: list[PartialSkillMatch]
    missing_required_skills: list[NonEmptyText]
    missing_preferred_skills: list[NonEmptyText]
    missing_unspecified_skills: list[NonEmptyText]
    additional_skills: list[NonEmptyText]
    transferable_skills: list[NonEmptyText]

    # Candidate evaluation
    strengths: list[NonEmptyText]
    weaknesses: list[NonEmptyText]

    # Project and experience analysis
    project_analysis: list[ProjectAnalysis]
    experience_analysis: NonEmptyText

    # Personalized career guidance
    resume_improvements: list[NonEmptyText]
    recommendations: list[NonEmptyText]
    learning_roadmap: list[NonEmptyText]

    # Interview preparation
    interview_questions: list[NonEmptyText]

    # Final assessment
    score_reasoning: NonEmptyText
    final_verdict: NonEmptyText
