
from sklearn.feature_extraction.text import TfidfVectorizer
from utils.preprocessing import clean_text


def vectorize_text(resume_text: str, job_description: str):
    """Convert resume and job description into TF-IDF vectors."""

    documents = [
        clean_text(resume_text),
        clean_text(job_description)
    ]

    if not all(documents):
        raise ValueError(
            "Resume and job description must contain text."
        )

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        token_pattern=r"(?u)\.?[a-zA-Z0-9_][\w+#]*(?:[.-][\w+#]+)*"
    )

    tfidf_matrix = vectorizer.fit_transform(documents)

    return tfidf_matrix
