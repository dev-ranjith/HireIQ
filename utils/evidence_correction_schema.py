
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    StringConstraints,
    model_validator
)


# ==========================================
# 1. COMMON FIELD TYPES
# ==========================================

NonEmptyText = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1
    )
]

CorrectionID = Annotated[
    str,
    StringConstraints(
        pattern=r"^E[0-9]{1,6}$"
    )
]


# ==========================================
# 2. INDIVIDUAL EVIDENCE CORRECTION
# ==========================================

class EvidenceCorrection(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    correction_id: CorrectionID

    corrected_evidence: NonEmptyText | None


# ==========================================
# 3. COMPLETE AI CORRECTION RESPONSE
# ==========================================

class EvidenceCorrectionResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    corrections: list[EvidenceCorrection]

    @model_validator(mode="after")
    def validate_unique_correction_ids(self):

        correction_ids = [
            item.correction_id
            for item in self.corrections
        ]

        if len(correction_ids) != len(
            set(correction_ids)
        ):

            raise ValueError(
                "Duplicate correction IDs are not allowed."
            )

        return self
