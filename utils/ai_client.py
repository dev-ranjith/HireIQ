
import os

from dotenv import load_dotenv
from groq import Groq


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()


# ==========================================
# 2. AI CLIENT CONFIGURATION
# ==========================================

REQUEST_TIMEOUT = 60.0

SDK_MAX_RETRIES = 0


# ==========================================
# 3. CREATE SHARED GROQ CLIENT
# ==========================================

def get_ai_client() -> Groq:

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key or not api_key.strip():

        raise ValueError(
            "Groq API key not configured."
        )

    return Groq(
        api_key=api_key.strip(),
        timeout=REQUEST_TIMEOUT,
        max_retries=SDK_MAX_RETRIES
    )
