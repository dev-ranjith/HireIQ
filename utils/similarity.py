
from sklearn.metrics.pairwise import cosine_similarity
from utils.vectorizer import vectorize_text


def calculate_similarity(
    resume_text: str,
    job_description: str
) -> float:
    """Calculate resume-to-job text similarity."""

    # Convert text into TF-IDF vectors
    tfidf_matrix = vectorize_text(
        resume_text,
        job_description
    )

    # Calculate cosine similarity
    similarity = cosine_similarity(
        tfidf_matrix[0:1],
        tfidf_matrix[1:2]
    )[0][0]

    # Convert similarity into percentage
    score = float(similarity) * 100

    # Keep score between 0 and 100
    score = max(0.0, min(100.0, score))

    return round(score, 2)
