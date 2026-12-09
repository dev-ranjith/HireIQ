import time
import threading
import math
import logging
import re

from groq import APIConnectionError, APIStatusError

from utils.token_budget import (
    calculate_adaptive_token_budget,
    print_token_budget,
    DEFAULT_COMPLETION_TOKENS,
    MIN_COMPLETION_TOKENS,
    MAX_COMPLETION_TOKENS
)


logger = logging.getLogger(__name__)


# ==========================================
# 1. MODEL CONFIGURATION
# ==========================================

AI_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b"
]


# ==========================================
# TASK-SPECIFIC MODEL CONFIGURATION
# ==========================================

TASK_ROUTING_VERSION = "7.6"

GPT_OSS_LARGE = "openai/gpt-oss-120b"
GPT_OSS_SMALL = "openai/gpt-oss-20b"
QWEN_MODEL = "qwen/qwen3.8-27b"

# Enable only after provider and model terms
# have been verified for the intended use.

QWEN_JD_ENABLED = False

JD_EXTRACTION_SCHEMAS = {
    "hireiq_jd_extraction",
    "hireiq_jd_extraction_audit"
}

RESUME_EXTRACTION_SCHEMAS = {
    "hireiq_resume_extraction",
    "hireiq_resume_extraction_audit"
}


MAX_ATTEMPTS = 2

MAX_RETRY_WAIT = 65

MAX_TOTAL_RETRY_WAIT = 65

RETRYABLE_ERRORS = {
    408,
    500,
    502,
    503,
    504
}


# ==========================================
# 2. REASONING CONFIGURATION
# ==========================================

EXTRACTION_SCHEMAS = {
    "hireiq_resume_extraction",
    "hireiq_jd_extraction",
    "hireiq_extraction"
}

EXTRACTION_REASONING_EFFORT = "low"

EVALUATION_REASONING_EFFORT = "low"


# ==========================================
# 3. CUSTOM AI ERRORS
# ==========================================

class AIRequestTooLargeError(ValueError):
    pass


class AIIncompleteResponseError(RuntimeError):
    pass


# ==========================================
# 4. DETERMINE REASONING EFFORT
# ==========================================

class AIRateLimitError(RuntimeError):
    pass


class AIStructuredResponseError(RuntimeError):
    pass






def get_reasoning_effort(response_format):

    schema_name = response_format.get(
        "json_schema", {}
    ).get("name", "")

    if schema_name in EXTRACTION_SCHEMAS:

        return EXTRACTION_REASONING_EFFORT

    return EVALUATION_REASONING_EFFORT


# ==========================================
# 5. EXTRACT SAFE PROVIDER ERROR CODE
# ==========================================

def get_error_code(error):

    body = getattr(
        error,
        "body",
        None
    )

    if isinstance(body, dict):

        error_data = body.get(
            "error",
            body
        )

        if isinstance(error_data, dict):

            code = error_data.get("code")

            if (
                isinstance(code, str)
                and re.fullmatch(
                    r"[a-zA-Z0-9_-]{1,80}",
                    code
                )
            ):

                return code

    return None


# ==========================================
# 6. EXTRACT RETRY DELAY
# ==========================================



def diagnose_schema_violations(error, response_format):

    import json
    from jsonschema import Draft202012Validator

    if get_error_code(error) != "json_validate_failed":
        return

    print("\n--- EXACT SCHEMA DIAGNOSTICS ---")

    try:

        body = getattr(error, "body", None)

        if not isinstance(body, dict):
            print("Provider error body unavailable.")
            return

        details = body.get("error", body)

        if not isinstance(details, dict):
            return

        failed = details.get("failed_generation")

        if not isinstance(failed, str):
            print("Failed generation unavailable.")
            return

        try:
            generated = json.loads(failed)
        except json.JSONDecodeError:
            print("Local JSON parsing: FAILED")
            return

        schema_config = response_format.get(
            "json_schema", {}
        )

        schema = schema_config.get("schema")

        if not isinstance(schema, dict):
            print("Requested schema unavailable.")
            return

        print(
            "Schema Name:",
            schema_config.get("name", "Unknown")
        )

        Draft202012Validator.check_schema(schema)

        validator = Draft202012Validator(schema)

        errors = list(
            validator.iter_errors(generated)
        )

        print("Local JSON Parsing: PASSED")
        print("Schema Violations:", len(errors))

        if not errors:

            print("Local Schema Validation: PASSED")
            print(
                "Provider rejected a locally valid response."
            )

            return

        print("Local Schema Validation: FAILED")

        def safe_schema_path(parts):

            return ".".join(
                str(part)
                if isinstance(part, int)
                or part in {
                    "properties", "items", "$defs",
                    "anyOf", "oneOf", "allOf",
                    "required", "additionalProperties",
                    "type", "enum", "minimum",
                    "maximum", "minLength",
                    "minItems", "maxItems"
                }
                or part in schema.get("properties", {})
                or part in schema.get("$defs", {})
                else "[nested-field]"
                for part in parts
            ) or "$"

        def report_error(item, depth=0):

            indent = "  " * depth

            print(
                indent + "Schema Path:",
                safe_schema_path(
                    item.absolute_schema_path
                )
            )

            print(
                indent + "Violated Rule:",
                item.validator
            )

            print(
                indent + "Received Type:",
                type(item.instance).__name__
            )

            if (
                item.validator == "required"
                and isinstance(item.instance, dict)
            ):

                missing = [
                    field
                    for field in item.validator_value
                    if field not in item.instance
                ]

                print(
                    indent + "Missing Required Fields:",
                    ", ".join(missing)
                )

            elif (
                item.validator == "additionalProperties"
                and isinstance(item.instance, dict)
            ):

                expected = item.schema.get(
                    "properties", {}
                )

                unexpected = [
                    field
                    for field in item.instance
                    if field not in expected
                ]

                print(
                    indent + "Unexpected Property Count:",
                    len(unexpected)
                )

            elif item.validator == "type":

                print(
                    indent + "Expected Type:",
                    item.validator_value
                )

            elif item.validator == "enum":

                print(
                    indent + "Allowed Value Count:",
                    len(item.validator_value)
                )

            if depth < 2:

                for child in item.context[:5]:

                    report_error(child, depth + 1)

        for index, error_item in enumerate(
            errors[:20], start=1
        ):

            print("\nViolation:", index)

            report_error(error_item)

        if len(errors) > 20:

            print(
                "Additional Violations:",
                len(errors) - 20
            )

    except Exception as diagnostic_error:

        print(
            "Schema diagnostic unavailable:",
            type(diagnostic_error).__name__
        )

    finally:

        print("--- END EXACT SCHEMA DIAGNOSTICS ---")



def is_daily_quota_error(error):

    body = getattr(error, "body", None)

    if not isinstance(body, dict):
        return False

    details = body.get("error", body)

    if not isinstance(details, dict):
        return False

    message = details.get("message", "")

    if not isinstance(message, str):
        return False

    return bool(re.search(
        r"tokens per day|requests per day|\bTPD\b|\bRPD\b",
        message,
        re.IGNORECASE
    ))


def print_provider_diagnostics(error):

    import json

    print("\n--- PROVIDER ERROR DIAGNOSTICS ---")

    response = getattr(error, "response", None)

    allowed_headers = (
        "retry-after",
        "x-ratelimit-limit-requests",
        "x-ratelimit-limit-tokens",
        "x-ratelimit-remaining-requests",
        "x-ratelimit-remaining-tokens",
        "x-ratelimit-reset-requests",
        "x-ratelimit-reset-tokens"
    )

    if response is not None:

        for name in allowed_headers:

            value = response.headers.get(name)

            if value is not None:

                if re.fullmatch(
                    r"[0-9a-zA-Z. +:-]{1,80}",
                    str(value)
                ):
                    print(f"{name}: {value}")

    body = getattr(error, "body", None)

    if not isinstance(body, dict):
        print("Structured error body: Unavailable")
        return

    details = body.get("error", body)

    if not isinstance(details, dict):
        return

    message = details.get("message", "")

    if not isinstance(message, str):
        message = ""

    normalized = message.lower()

    if error.status_code == 429:

        quota_match = re.search(
            r"tokens per day|tokens per minute|"
            r"requests per day|requests per minute|"
            r"\bTPD\b|\bTPM\b|\bRPD\b|\bRPM\b",
            message,
            re.IGNORECASE
        )

        print(
            "Provider quota category:",
            quota_match.group(0)
            if quota_match else "Not identified"
        )

        for label in ("Limit", "Used", "Requested"):

            match = re.search(
                rf"\b{label}\s*:?\s*([0-9,]+)",
                message,
                re.IGNORECASE
            )

            if match:
                print(f"{label}: {match.group(1)}")

    if get_error_code(error) == "json_validate_failed":

        failed = details.get("failed_generation")

        print(
            "Failed generation available:",
            isinstance(failed, str)
        )

        if isinstance(failed, str):

            print("Generated character count:", len(failed))

            try:

                parsed = json.loads(failed)

                print("JSON syntax: VALID")

                print(
                    "JSON root type:",
                    type(parsed).__name__
                )

            except json.JSONDecodeError as exc:

                print("JSON syntax: INVALID")
                print("Error position:", exc.pos)
                print("Error line:", exc.lineno)
                print("Error column:", exc.colno)

        indicators = {
            "Missing required field": "required",
            "Unexpected property": "additional",
            "Invalid enum value": "enum",
            "Schema mismatch": "schema",
            "Invalid field type": "type",
            "Incomplete generation": "incomplete"
        }

        for label, keyword in indicators.items():

            if keyword in normalized:
                print("Possible error indicator:", label)

    print("--- END PROVIDER DIAGNOSTICS ---")


def get_retry_delay(error, attempt):

    default_delay = 2 ** (attempt + 1)

    response = getattr(
        error,
        "response",
        None
    )

    if response is None:

        return default_delay

    retry_after = response.headers.get(
        "retry-after"
    )

    if retry_after:

        try:

            delay = float(retry_after)

            if math.isfinite(delay):

                return max(1, delay)

        except (ValueError, TypeError):

            pass

    return default_delay


# ==========================================
# 7. CONTROL RETRY WAITING
# ==========================================

def wait_before_retry(delay):

    if delay > MAX_RETRY_WAIT:

        print(
            "Retry delay exceeds allowed wait. "
            "Switching model..."
        )

        return False

    print(
        f"Retrying in {delay:.1f} seconds..."
    )

    time.sleep(delay)

    return True


# ==========================================
# 8. PRIVACY-SAFE USAGE REPORT
# ==========================================

def print_actual_usage(response):

    usage = getattr(
        response,
        "usage",
        None
    )

    if usage is None:

        return

    prompt_tokens = getattr(
        usage,
        "prompt_tokens",
        None
    )

    completion_tokens = getattr(
        usage,
        "completion_tokens",
        None
    )

    total_tokens = getattr(
        usage,
        "total_tokens",
        None
    )

    print("\n--- ACTUAL AI TOKEN USAGE ---")

    print(
        "Prompt Tokens:",
        prompt_tokens
    )

    print(
        "Completion Tokens:",
        completion_tokens
    )

    print(
        "Total Tokens:",
        total_tokens
    )

    completion_details = getattr(
        usage,
        "completion_tokens_details",
        None
    )

    if completion_details is not None:

        reasoning_tokens = getattr(
            completion_details,
            "reasoning_tokens",
            None
        )

        if reasoning_tokens is not None:

            print(
                "Reasoning Tokens:",
                reasoning_tokens
            )

            if (
                isinstance(completion_tokens, int)
                and isinstance(reasoning_tokens, int)
                and completion_tokens > 0
                and 0 <= reasoning_tokens <= completion_tokens
            ):

                non_reasoning_tokens = (
                    completion_tokens
                    - reasoning_tokens
                )

                reasoning_percentage = round(
                    reasoning_tokens
                    / completion_tokens
                    * 100,
                    2
                )

                print(
                    "Non-Reasoning Completion Tokens:",
                    non_reasoning_tokens
                )

                print(
                    "Reasoning Token Percentage:",
                    reasoning_percentage,
                    "%"
                )


# ==========================================
# 9. BUILD RECOVERY MESSAGES
# ==========================================



def build_recovery_messages(messages, error=None, response_format=None):
    import json
    from jsonschema import Draft202012Validator

    instructions = [
        "Return valid JSON matching the supplied schema.",
        "Include every required field.",
        "Preserve original reference IDs exactly.",
        "Do not invent IDs or evidence.",
        "Respect field types, enums and nullable fields.",
        "Use concise descriptions. Return JSON only."
    ]
    if error is not None and response_format is not None:
        try:
            body = getattr(error, "body", None)
            if isinstance(body, dict):
                details = body.get("error", body)
                failed = details.get("failed_generation")
                schema = response_format.get("json_schema", {}).get("schema")
                if isinstance(failed, str) and isinstance(schema, dict):
                    generated = json.loads(failed)
                    violations = Draft202012Validator(schema).iter_errors(generated)
                    from itertools import islice
                    for violation in islice(violations, 10):
                        # Use schema paths, not untrusted generated field names.
                        path = json.dumps(list(violation.absolute_schema_path))
                        if violation.validator == "type":
                            instructions.append(
                                f"At schema path {path}, use JSON type "
                                f"{violation.validator_value}. Numeric scores must be numbers, not strings."
                            )
                        elif violation.validator == "enum":
                            instructions.append(
                                f"At schema path {path}, use only allowed enum values. "
                                "Classify using the original requirement IDs, never invented IDs."
                            )
                        else:
                            instructions.append(
                                f"Correct the {violation.validator} violation at schema path {path}."
                            )
        except Exception as recovery_error:
            logger.warning("Targeted recovery unavailable: %s", type(recovery_error).__name__)
    return list(messages) + [{"role": "user", "content": "\n".join(instructions)}]


# ==========================================
# 10. GENERATE AI RESPONSE WITH FALLBACK
# ==========================================


# ==========================================
# PERFORMANCE-OPTIMIZED MODEL ROUTING
# ==========================================

FAST_EVALUATION_SCHEMAS = {
    "hireiq_technical_evaluation",
    "hireiq_candidate_assessment",
    "hireiq_candidate_guidance"
}

COMPLETION_CAPS = {
    "hireiq_combined_evaluation": 1792,
    "hireiq_technical_evaluation": 1536,
    "hireiq_candidate_evaluation": 2048,
    "hireiq_candidate_assessment": 2048,
    "hireiq_candidate_guidance": 1536,
    "hireiq_final_synthesis": 3072,
    "hireiq_resume_extraction": 2048,
    "hireiq_jd_extraction": 2048,
    "hireiq_resume_extraction_audit": 1024,
    "hireiq_jd_extraction_audit": 1024,
    "hireiq_targeted_score_correction": 1024,
}


def get_schema_name(response_format):

    return response_format.get(
        "json_schema", {}
    ).get("name", "")


MODEL_COOLDOWNS = {}

QUOTA_LOCK = threading.RLock()

MAX_IMMEDIATE_RETRY_WAIT = 8



# ==========================================
# PROACTIVE TOKEN QUOTA SCHEDULER
# ==========================================

TOKEN_WINDOW_SECONDS = 60

LOCAL_TOKEN_LIMIT = 7600

MODEL_TOKEN_HISTORY = {}


def prune_token_history(model_name):

    now = time.monotonic()

    history = MODEL_TOKEN_HISTORY.setdefault(
        model_name, []
    )

    history[:] = [
        entry for entry in history
        if entry["pending"]
        or now - entry["timestamp"] < TOKEN_WINDOW_SECONDS
    ]

    return history


def get_quota_wait(model_name, requested_tokens):

    with QUOTA_LOCK:

        history = prune_token_history(model_name)

        used_tokens = sum(
            entry["tokens"] for entry in history
        )

        cooldown = get_model_cooldown(model_name)

        if requested_tokens > LOCAL_TOKEN_LIMIT:
            return float("inf")

        if used_tokens + requested_tokens <= LOCAL_TOKEN_LIMIT:
            return cooldown

        remaining = used_tokens

        now = time.monotonic()

        completed = sorted(
            (
                entry for entry in history
                if not entry["pending"]
            ),
            key=lambda entry: entry["timestamp"]
        )

        for entry in completed:

            remaining -= entry["tokens"]

            if remaining + requested_tokens <= LOCAL_TOKEN_LIMIT:

                return max(
                    cooldown,
                    0.1,
                    TOKEN_WINDOW_SECONDS
                    - (now - entry["timestamp"])
                    + 0.2
                )

        return max(cooldown, 1.0)


def reserve_model_tokens(model_name, requested_tokens):

    with QUOTA_LOCK:

        if get_quota_wait(model_name, requested_tokens) > 0:
            return None

        history = prune_token_history(model_name)

        reservation = {
            "timestamp": time.monotonic(),
            "tokens": requested_tokens,
            "pending": True
        }

        history.append(reservation)

        print(
            "Quota reservation:",
            model_name,
            requested_tokens,
            "tokens"
        )

        print(
            "Local rolling token usage:",
            sum(entry["tokens"] for entry in history),
            "/",
            LOCAL_TOKEN_LIMIT
        )

        return reservation


def settle_model_tokens(reservation, response=None):

    with QUOTA_LOCK:

        usage = getattr(response, "usage", None)

        actual_tokens = getattr(
            usage, "total_tokens", None
        )

        if (
            isinstance(actual_tokens, int)
            and actual_tokens > 0
        ):

            reservation["tokens"] = actual_tokens

        reservation["pending"] = False

        reservation["timestamp"] = time.monotonic()

        print(
            "Quota reservation settled:",
            reservation["tokens"],
            "tokens"
        )


def execute_scheduled_request(
    client,
    model_name,
    reservation,
    **kwargs
):

    response = None

    try:

        # Qwen passed extraction tests without
        # an explicit reasoning_effort parameter.

        if model_name == QWEN_MODEL:
            kwargs.pop("reasoning_effort", None)

        kwargs.setdefault("timeout", 30.0)

        raw_response = (
            client.chat.completions.with_raw_response.create(
                model=model_name,
                **kwargs
            )
        )

        response = raw_response.parse()

        try:

            headers = raw_response.headers

            print("\n--- PROVIDER QUOTA SNAPSHOT ---")
            print("Model:", model_name)

            allowed_headers = (
                "x-ratelimit-limit-requests",
                "x-ratelimit-limit-tokens",
                "x-ratelimit-remaining-requests",
                "x-ratelimit-remaining-tokens",
                "x-ratelimit-reset-requests",
                "x-ratelimit-reset-tokens"
            )

            for name in allowed_headers:

                value = headers.get(name)

                if value is not None:

                    if re.fullmatch(
                        r"[0-9a-zA-Z. +:-]{1,80}",
                        str(value)
                    ):
                        print(f"{name}: {value}")

            print("--- END PROVIDER QUOTA SNAPSHOT ---")

        except Exception:

            print("Provider quota snapshot unavailable.")

        return response

    except APIStatusError as error:
        if error.status_code == 429:
            with QUOTA_LOCK:
                reservation["tokens"] = 0
            print("Rejected quota reservation released.")
        raise

    finally:

        settle_model_tokens(
            reservation,
            response
        )


def register_model_cooldown(model_name, delay):

    with QUOTA_LOCK:

        retry_at = time.monotonic() + delay

        MODEL_COOLDOWNS[model_name] = max(
            MODEL_COOLDOWNS.get(model_name, 0),
            retry_at
        )


def get_model_cooldown(model_name):

    with QUOTA_LOCK:

        return max(
            0.0,
            MODEL_COOLDOWNS.get(model_name, 0)
            - time.monotonic()
        )


def get_model_order(response_format):

    schema_name = get_schema_name(response_format)

    if schema_name in JD_EXTRACTION_SCHEMAS:

        preferred = []

        if QWEN_JD_ENABLED:
            preferred.append(QWEN_MODEL)

        preferred.extend([
            GPT_OSS_SMALL,
            GPT_OSS_LARGE
        ])

    elif schema_name in RESUME_EXTRACTION_SCHEMAS:

        preferred = [
            GPT_OSS_SMALL,
            GPT_OSS_LARGE
        ]

    elif schema_name in FAST_EVALUATION_SCHEMAS:

        preferred = [
            GPT_OSS_SMALL,
            GPT_OSS_LARGE
        ]

    else:

        preferred = [
            GPT_OSS_LARGE,
            GPT_OSS_SMALL
        ]

    return sorted(
        preferred,
        key=get_model_cooldown
    )


def get_completion_allowance(
    response_format,
    available_tokens,
    attempt
):

    schema_name = get_schema_name(
        response_format
    )

    cap = COMPLETION_CAPS.get(schema_name)

    if cap is None:

        return available_tokens

    if attempt > 0:
        cap = min(MAX_COMPLETION_TOKENS, cap + 512)

    return min(
        available_tokens,
        cap
    )


def generate_with_fallback(
    client,
    messages,
    response_format
):

    oversized_models = set()

    incomplete_models = set()

    attempted_models = set()

    failure_reasons = {}

    failure_history = set()

    total_retry_wait = 0.0

    def bounded_retry_wait(delay):

        nonlocal total_retry_wait

        delay = max(0.0, float(delay))

        remaining_wait = (
            MAX_TOTAL_RETRY_WAIT - total_retry_wait
        )

        if delay > remaining_wait:

            print(
                "Cumulative retry waiting budget exceeded."
            )

            return False

        if not wait_before_retry(delay):
            return False

        total_retry_wait += delay

        print(
            "Total Retry Waiting:",
            round(total_retry_wait, 2),
            "seconds"
        )

        return True

    def record_failure(model_name, reason):

        failure_reasons[model_name] = reason

        failure_history.add(reason)


    # --------------------------------------
    # Determine task-specific reasoning
    # --------------------------------------

    reasoning_effort = get_reasoning_effort(
        response_format
    )

    eligible_models = get_model_order(response_format)

    combined_evaluation = (
        get_schema_name(response_format)
        == "hireiq_combined_evaluation"
    )

    for model_name in eligible_models:

        retry_messages = list(messages)

        attempted_models.add(model_name)

        for attempt in range(MAX_ATTEMPTS):

            cooldown = get_model_cooldown(model_name)

            if cooldown > 0:

                alternatives = [
                    name for name in eligible_models
                    if name not in attempted_models
                    and get_model_cooldown(name) <= 0
                ]

                if alternatives:

                    print(
                        "Model cooling down:",
                        model_name,
                        round(cooldown, 1),
                        "seconds. Trying alternative."
                    )

                    record_failure(model_name, 'rate_limit')

                    break

                if cooldown > MAX_RETRY_WAIT:

                    record_failure(model_name, 'rate_limit')

                    break

                print(
                    "Waiting for available AI capacity:",
                    round(cooldown, 1),
                    "seconds."
                )

                if not bounded_retry_wait(cooldown):

                    record_failure(
                        model_name,
                        "rate_limit"
                    )

                    break



            # ==================================
            # 11. CALCULATE ADAPTIVE TOKEN BUDGET
            # ==================================

            budget = calculate_adaptive_token_budget(
                model_name=model_name,

                messages=retry_messages,

                response_format=response_format
            )

            print_token_budget(budget)

            completion_allowance = budget[
                "completion_token_allowance"
            ]


            # ==================================
            # 12. PREFLIGHT BUDGET VALIDATION
            # ==================================

            if not budget["safe_to_attempt"]:

                print(
                    "Request cannot fit within "
                    "the configured estimated budget."
                )

                print(
                    "Available Completion Tokens:",
                    completion_allowance
                )

                print(
                    "Minimum Completion Tokens:",
                    MIN_COMPLETION_TOKENS
                )

                oversized_models.add(model_name)

                record_failure(model_name, 'estimated_budget_exceeded')

                break


            completion_allowance = get_completion_allowance(
                response_format=response_format,
                available_tokens=completion_allowance,
                attempt=attempt
            )

            if completion_allowance < DEFAULT_COMPLETION_TOKENS:

                print(
                    "WARNING: Completion allowance "
                    "is below the previous default."
                )

                print(
                    "The response may require "
                    "document decomposition."
                )


            # ==================================
            # 13. ADAPTIVE COMPLETION DIAGNOSTICS
            # ==================================

            print("\n--- ADAPTIVE AI ALLOCATION ---")

            print(
                "Previous Fixed Completion:",
                DEFAULT_COMPLETION_TOKENS
            )

            print(
                "Allocated Completion:",
                completion_allowance
            )

            print(
                "Maximum Configured Completion:",
                MAX_COMPLETION_TOKENS
            )

            print(
                "Completion Difference:",
                completion_allowance
                - DEFAULT_COMPLETION_TOKENS
            )

            print(
                "Reasoning Effort:",
                reasoning_effort
            )


            # ==================================
            # 14. SEND AI REQUEST
            # ==================================

            requested_tokens = (
                budget["estimated_input_tokens"]
                + completion_allowance
            )

            reservation = None

            while reservation is None:

                reservation = reserve_model_tokens(
                    model_name,
                    requested_tokens
                )

                if reservation is not None:
                    break

                quota_wait = get_quota_wait(
                    model_name,
                    requested_tokens
                )

                alternatives = [
                    name for name in eligible_models
                    if name not in attempted_models
                    and get_quota_wait(
                        name,
                        requested_tokens
                    ) <= 0
                ]

                if alternatives:

                    print(
                        "Proactive quota routing: "
                        "Switching to available model."
                    )

                    break


                if not math.isfinite(quota_wait):
                    break

                print(
                    "Proactive quota waiting:",
                    round(quota_wait, 2),
                    "seconds"
                )

                if not bounded_retry_wait(
                    max(0.1, quota_wait)
                ):
                    break

            if reservation is None:

                record_failure(
                    model_name,
                    "rate_limit"
                )

                break

            try:

                print(
                    f"Trying AI model: {model_name} "
                    f"| Attempt {attempt + 1}"
                )

                response = (
                    execute_scheduled_request(
                        client=client,
                        model_name=model_name,
                        reservation=reservation,

                        messages=retry_messages,

                        temperature=0.0,

                        reasoning_effort=(
                            reasoning_effort
                        ),

                        max_completion_tokens=(
                            completion_allowance
                        ),

                        response_format=response_format
                    )
                )

                print_actual_usage(response)


                # ==============================
                # 15. VALIDATE RESPONSE CHOICES
                # ==============================

                if not response.choices:

                    print(
                        "AI returned no response choices."
                    )

                    record_failure(model_name, 'empty_choices')

                    if attempt < MAX_ATTEMPTS - 1:

                        if not bounded_retry_wait(2):
                            break

                    continue


                choice = response.choices[0]

                finish_reason = choice.finish_reason

                content = choice.message.content


                # ==============================
                # 16. COMPLETION LIMIT HANDLING
                # ==============================

                if finish_reason == "length":

                    print(
                        "AI reached the completion "
                        "token limit."
                    )

                    print(
                        "Allocated Completion:",
                        completion_allowance
                    )

                    incomplete_models.add(
                        model_name
                    )

                    record_failure(model_name, 'completion_limit_reached')

                    if attempt < MAX_ATTEMPTS - 1:

                        retry_messages = (
                            build_recovery_messages(
                                messages
                            )
                        )

                        if not bounded_retry_wait(2):
                            break

                        continue

                    print(
                        "Completion recovery failed. "
                        "Switching model..."
                    )

                    break


                # ==============================
                # 17. OTHER INCOMPLETE RESPONSES
                # ==============================

                if finish_reason != "stop":

                    print(
                        "AI returned an incomplete response."
                    )

                    record_failure(model_name, 'unexpected_finish_reason')

                    if attempt < MAX_ATTEMPTS - 1:

                        retry_messages = (
                            build_recovery_messages(
                                messages
                            )
                        )

                        if not bounded_retry_wait(2):
                            break

                        continue

                    break


                # ==============================
                # 18. VALIDATE RESPONSE CONTENT
                # ==============================

                if (
                    not isinstance(content, str)
                    or not content.strip()
                ):

                    print(
                        "AI returned empty content."
                    )

                    record_failure(model_name, 'empty_content')

                    if attempt < MAX_ATTEMPTS - 1:

                        retry_messages = (
                            build_recovery_messages(
                                messages
                            )
                        )

                        if not bounded_retry_wait(2):
                            break

                    continue


                # ==============================
                # 19. SUCCESSFUL RESPONSE
                # ==============================

                print(
                    f"AI model successful: {model_name}"
                )

                return content, model_name


            # ==================================
            # 20. CONNECTION ERROR HANDLING
            # ==================================

            except APIConnectionError:

                logger.warning(
                    "AI connection failed for %s",
                    model_name
                )

                record_failure(model_name, 'connection_error')

                if attempt < MAX_ATTEMPTS - 1:

                    if not bounded_retry_wait(
                        2 ** (attempt + 1)
                    ):
                        break

                continue


            # ==================================
            # 21. PROVIDER ERROR HANDLING
            # ==================================

            except APIStatusError as error:

                print_provider_diagnostics(error)
                diagnose_schema_violations(error, response_format)

                status_code = error.status_code

                error_code = get_error_code(
                    error
                )

                logger.warning(
                    "Model %s returned HTTP %s",
                    model_name,
                    status_code
                )

                print(
                    "Provider Error Code:",
                    error_code or "Not provided"
                )


                # ==============================
                # 22. HTTP 413: REQUEST TOO LARGE
                # ==============================

                if status_code == 413:

                    print(
                        "AI request exceeds a "
                        "provider request limit."
                    )

                    oversized_models.add(
                        model_name
                    )

                    record_failure(model_name, 'provider_request_limit')

                    print(
                        "Trying next available model..."
                    )

                    break


                # ==============================
                # 23. HTTP 429: RATE LIMIT
                # ==============================

                if status_code == 429:

                    record_failure(model_name, 'rate_limit')

                    delay = get_retry_delay(
                        error,
                        attempt
                    )

                    register_model_cooldown(
                        model_name,
                        delay
                    )

                    print(
                        "Provider retry interval:",
                        delay,
                        "seconds"
                    )

                    if is_daily_quota_error(error):

                        record_failure(
                            model_name,
                            "daily_quota_exhausted"
                        )

                        print(
                            "Daily API quota exhausted. "
                            "Skipping immediate retry."
                        )

                        break

                    alternatives = [
                        name for name in eligible_models
                        if name not in attempted_models
                        and get_model_cooldown(name) <= 0
                    ]

                    if (
                        combined_evaluation
                        and delay > MAX_IMMEDIATE_RETRY_WAIT
                    ):

                        print(
                            "Combined evaluation rate limited. "
                            "Checking alternate model."
                        )

                        break

                    if (
                        alternatives
                        and delay > MAX_IMMEDIATE_RETRY_WAIT
                    ):

                        print(
                            "Quota-aware routing: "
                            "Skipping long wait."
                        )

                        print(
                            "Switching to available "
                            "alternative model."
                        )

                        break

                    if (
                        attempt < MAX_ATTEMPTS - 1
                        and delay <= MAX_RETRY_WAIT
                    ):

                        if bounded_retry_wait(delay):
                            continue

                    print(
                        "Switching to alternate model."
                    )

                    break


                # ==============================
                # 24. INVALID JSON RECOVERY
                # ==============================

                if (
                    status_code == 400

                    and error_code
                    == "json_validate_failed"
                ):

                    print(
                        "AI generated invalid "
                        "or incomplete JSON."
                    )

                    record_failure(model_name, 'json_validation_failed')

                    if attempt < MAX_ATTEMPTS - 1:

                        retry_messages = (
                            build_recovery_messages(
                                messages, error=error, response_format=response_format
                            )
                        )

                        if not bounded_retry_wait(2):
                            break

                        continue

                    print(
                        "JSON recovery failed. "
                        "Switching model..."
                    )

                    break


                # ==============================
                # 25. MODEL UNAVAILABLE
                # ==============================

                if status_code == 404:

                    print(
                        "Model unavailable. "
                        "Switching model..."
                    )

                    record_failure(model_name, 'model_unavailable')

                    break


                # ==============================
                # 26. TEMPORARY SERVER ERRORS
                # ==============================

                if status_code in RETRYABLE_ERRORS:

                    record_failure(model_name, 'temporary_server_error')

                    if attempt < MAX_ATTEMPTS - 1:

                        delay = get_retry_delay(
                            error,
                            attempt
                        )

                        if bounded_retry_wait(delay):

                            continue

                    break


                # ==============================
                # 27. AUTHENTICATION ERRORS
                # ==============================

                if status_code in {401, 403}:

                    raise RuntimeError(
                        "AI service authentication "
                        "or permission error. "
                        "Check the API configuration."
                    ) from None


                # ==============================
                # 28. OTHER PROVIDER ERRORS
                # ==============================

                raise RuntimeError(
                    "AI service rejected the "
                    f"request (HTTP {status_code}). "
                    "Please try again later."
                ) from None


    # ======================================
    # 29. PRIVACY-SAFE FAILURE SUMMARY
    # ======================================

    print("\n--- AI REQUEST FAILURE SUMMARY ---")

    for model_name, reason in failure_reasons.items():

        print(
            f"{model_name}: {reason}"
        )


    # ======================================
    # 30. REQUEST SIZE FAILURE
    # ======================================

    if (
        attempted_models

        and attempted_models.issubset(
            oversized_models
        )
    ):

        raise AIRequestTooLargeError(
            "The AI request exceeds the configured "
            "or provider request budget. "
            "Please use shorter documents "
            "and try again."
        ) from None


    # ======================================
    # 31. INCOMPLETE RESPONSE FAILURE
    # ======================================

    if (
        incomplete_models

        and attempted_models.issubset(
            incomplete_models | oversized_models
        )
    ):

        raise AIIncompleteResponseError(
            "The AI could not complete the analysis "
            "within the available completion budget. "
            "The document may require decomposition."
        ) from None


    # ======================================
    # 32. SAFE FINAL FAILURE
    # ======================================

    reasons = failure_history

    print(
        "Complete Failure History:",
        ", ".join(sorted(reasons))
    )


    if "daily_quota_exhausted" in reasons:

        raise AIRateLimitError(
            "AI service daily capacity is currently limited. "
            "Please try again later."
        ) from None

    if reasons & {
        "json_validation_failed",
        "completion_limit_reached",
        "unexpected_finish_reason",
        "empty_content",
        "empty_choices"
    }:

        raise AIStructuredResponseError(
            "The AI could not generate a complete "
            "structured response."
        ) from None

    if "rate_limit" in reasons and combined_evaluation:

        raise AIStructuredResponseError(
            "Combined evaluation capacity unavailable."
        ) from None

    if "rate_limit" in reasons:

        raise AIRateLimitError(
            "AI service capacity is temporarily exhausted. "
            "Please try again shortly."
        ) from None

    raise RuntimeError(
        "AI services are temporarily unavailable, "
        "the usage limit has been reached, or "
        "a valid response could not be generated. "
        "Please try again later."
    ) from None
