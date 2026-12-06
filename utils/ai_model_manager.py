
import time
import logging

from google.genai import errors


# Models with published free-tier pricing
AI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite"
]

MAX_ATTEMPTS = 2

RETRYABLE_ERRORS = {
    408, 500, 502, 503, 504
}

FALLBACK_ERRORS = {
    404, 429
}

logger = logging.getLogger(__name__)


def generate_with_fallback(
    client,
    contents,
    config=None
):

    for model_name in AI_MODELS:

        for attempt in range(MAX_ATTEMPTS):

            try:

                print(
                    f"Trying AI model: {model_name} "
                    f"| Attempt {attempt + 1}"
                )

                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config
                )

                if not response.text:
                    print("Empty response. Trying next model.")
                    break

                print(f"AI model successful: {model_name}")

                return response, model_name

            except errors.APIError as error:

                status_code = error.code

                logger.warning(
                    "Model %s returned HTTP %s",
                    model_name,
                    status_code
                )

                if status_code in FALLBACK_ERRORS:
                    print("Switching to next AI model...")
                    break

                if status_code in RETRYABLE_ERRORS:

                    if attempt < MAX_ATTEMPTS - 1:

                        wait_time = 2 ** (attempt + 1)

                        print(
                            f"Temporary server error. "
                            f"Retrying in {wait_time} seconds..."
                        )

                        time.sleep(wait_time)

                    else:
                        print("Switching to next AI model...")

                    continue

                # Authentication or invalid request errors
                raise

    raise RuntimeError(
        "AI services are temporarily unavailable "
        "or the free usage limit has been reached. "
        "Please try again later."
    )
