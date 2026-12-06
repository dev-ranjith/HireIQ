
import json
import re
from pathlib import Path
from functools import lru_cache
from utils.preprocessing import clean_text


# Locate database files
BASE_DIR = Path(__file__).resolve().parent.parent

SKILLS_PATH = BASE_DIR / "data" / "skills.json"
ALIASES_PATH = BASE_DIR / "data" / "skill_aliases.json"


@lru_cache(maxsize=1)
def load_skills() -> dict:
    """Load the main skills database."""

    with open(SKILLS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


@lru_cache(maxsize=1)
def load_aliases() -> dict:
    """Load the skill aliases database."""

    with open(ALIASES_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


@lru_cache(maxsize=1)
def build_skill_mapping() -> dict:
    """Map skill variations to standard skill names."""

    skill_mapping = {}

    # Load original skills
    for skills in load_skills().values():

        for skill in skills:
            skill_mapping[clean_text(skill)] = skill

    # Add aliases and canonical skill names
    for standard_skill, aliases in load_aliases().items():

        skill_mapping[clean_text(standard_skill)] = standard_skill

        for alias in aliases:
            skill_mapping[clean_text(alias)] = standard_skill

    return skill_mapping


def extract_skills(text: str) -> list[str]:
    """Extract and normalize known skills from text."""

    cleaned_text = clean_text(text)
    skill_mapping = build_skill_mapping()

    detected_skills = set()

    # Avoid ambiguous standalone terms for the MVP
    ambiguous_terms = {"c", "r", "go", "ts", "dl", "express"}

    for variation, standard_skill in skill_mapping.items():

        if variation in ambiguous_terms:
            continue

        pattern = (
            r"(?<![\w+#])"
            + re.escape(variation)
            + r"(?![\w+#])"
        )

        if re.search(pattern, cleaned_text):
            detected_skills.add(standard_skill)

    return sorted(detected_skills)
