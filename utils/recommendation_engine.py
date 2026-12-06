
# Skill-specific learning recommendations
SKILL_RECOMMENDATIONS = {
    "Python": "Practice Python functions, OOP and exception handling.",
    "SQL": "Practice joins, subqueries and aggregate functions.",
    "NumPy": "Learn arrays, indexing and matrix operations.",
    "Pandas": "Practice DataFrames, data cleaning and analysis.",
    "Scikit-learn": "Build and evaluate a machine learning model.",
    "Machine Learning": "Learn regression, classification and model evaluation.",
    "Deep Learning": "Study neural networks and build a basic model.",
    "NLP": "Learn tokenization, text preprocessing and TF-IDF.",
    "Natural Language Processing": "Practice text classification and information extraction.",
    "TensorFlow": "Build a basic neural network using TensorFlow.",
    "PyTorch": "Practice tensors and neural network training.",
    "Docker": "Learn Dockerfiles, images and containers.",
    "Git": "Practice commits, branches and merging.",
    "GitHub": "Publish projects with clear README documentation.",
    "AWS": "Learn cloud computing, EC2, S3 and IAM fundamentals.",
    "FastAPI": "Build a REST API using Python and FastAPI.",
    "React": "Learn components, props, state and hooks.",
    "JavaScript": "Practice functions, DOM manipulation and async programming.",
    "MongoDB": "Learn CRUD operations and document-based databases.",
    "Streamlit": "Build an interactive data or AI dashboard.",
    "Power BI": "Create dashboards and practice data visualization.",
    "RAG": "Build a document retrieval and question-answering system.",
    "LangChain": "Practice prompt templates and LLM application workflows.",
    "Communication": "Practice explaining technical projects clearly."
}


def generate_recommendations(result: dict) -> list[str]:
    """Generate personalized resume improvement suggestions."""

    recommendations = []

    missing_skills = result["missing_skills"]
    matching_skills = result["matching_skills"]
    text_score = result["text_similarity"]

    # Recommend improvements for missing skills
    for skill in missing_skills:

        suggestion = SKILL_RECOMMENDATIONS.get(
            skill,
            f"Study {skill} and build a practical project to demonstrate it."
        )

        recommendations.append(
            f"{skill}: {suggestion}"
        )

    # Recommend highlighting existing skills
    if matching_skills:
        skills = ", ".join(matching_skills)

        recommendations.append(
            f"Highlight relevant skills with project evidence: {skills}."
        )

    # Recommend improving resume relevance
    if text_score < 30:
        recommendations.append(
            "Tailor your resume to the job description using "
            "relevant keywords that accurately reflect your experience."
        )

    # Handle unavailable skill coverage
    if result["skill_score"] is None:
        recommendations.append(
            "Use a more detailed job description containing "
            "specific technical requirements."
        )

    elif not missing_skills:
        recommendations.append(
            "All detected job skills are mentioned in your resume. "
            "Strengthen them with measurable achievements and projects."
        )

    # General resume improvement
    recommendations.append(
        "Include measurable project outcomes and relevant "
        "achievements wherever possible."
    )

    return recommendations
