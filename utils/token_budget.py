
import json
import math
import tiktoken

TOKENIZER = tiktoken.get_encoding("o200k_harmony")


# ==========================================
# 1. TOKEN BUDGET CONFIGURATION
# ==========================================

MODEL_TOKEN_LIMITS = {
    "openai/gpt-oss-120b": 8000,
    "openai/gpt-oss-20b": 8000
}

DEFAULT_TOKEN_LIMIT = 8000

SAFETY_MARGIN = 800

MIN_COMPLETION_TOKENS = 1024

DEFAULT_COMPLETION_TOKENS = 3072

MAX_COMPLETION_TOKENS = 5120

ESTIMATED_BYTES_PER_TOKEN = 3

MESSAGE_OVERHEAD_TOKENS = 100


# ==========================================
# 2. ESTIMATE TEXT TOKENS
# ==========================================


def estimate_text_tokens(text: str) -> int:

    if not isinstance(text, str):
        raise TypeError(
            "Token estimation requires text."
        )

    if not text:
        return 0

    return len(
        TOKENIZER.encode_ordinary(text)
    )


# ==========================================
# ESTIMATE COMPLETE REQUEST INPUT
# ==========================================

def estimate_request_tokens(
    messages: list,
    response_format: dict | None = None
) -> dict:

    if not isinstance(messages, list):

        raise TypeError(
            "Messages must be a list."
        )

    serialized_messages = json.dumps(
        messages,
        ensure_ascii=False,
        separators=(",", ":")
    )

    message_tokens = estimate_text_tokens(
        serialized_messages
    )

    schema_tokens = 0

    if response_format is not None:

        serialized_schema = json.dumps(
            response_format,
            ensure_ascii=False,
            separators=(",", ":")
        )

        schema_tokens = estimate_text_tokens(
            serialized_schema
        )

    estimated_input_tokens = (
        message_tokens
        + schema_tokens
        + MESSAGE_OVERHEAD_TOKENS
    )

    return {
        "estimated_message_tokens":
            message_tokens,

        "estimated_schema_tokens":
            schema_tokens,

        "estimated_overhead_tokens":
            MESSAGE_OVERHEAD_TOKENS,

        "estimated_input_tokens":
            estimated_input_tokens,

        "estimation_method":
            "GPT-OSS Harmony tokenizer estimate"
    }


# ==========================================
# 4. ADAPTIVE COMPLETION ALLOCATION
# ==========================================

def calculate_adaptive_completion(
    model_name: str,
    estimated_input_tokens: int,
    preferred_completion_tokens: int = MAX_COMPLETION_TOKENS
) -> dict:

    if (
        type(estimated_input_tokens) is not int
        or estimated_input_tokens < 0
    ):

        raise ValueError(
            "Estimated input tokens must be "
            "a non-negative integer."
        )

    if (
        type(preferred_completion_tokens) is not int
        or preferred_completion_tokens <= 0
    ):

        raise ValueError(
            "Preferred completion tokens must be "
            "a positive integer."
        )

    model_limit = MODEL_TOKEN_LIMITS.get(
        model_name,
        DEFAULT_TOKEN_LIMIT
    )

    usable_budget = (
        model_limit - SAFETY_MARGIN
    )

    available_completion_tokens = max(
        0,
        usable_budget - estimated_input_tokens
    )

    requested_completion_tokens = min(
        MAX_COMPLETION_TOKENS,
        max(
            MIN_COMPLETION_TOKENS,
            preferred_completion_tokens
        )
    )

    allocated_completion_tokens = min(
        requested_completion_tokens,
        available_completion_tokens
    )

    requires_chunking = (
        allocated_completion_tokens
        < MIN_COMPLETION_TOKENS
    )

    below_default_completion = (
        allocated_completion_tokens
        < DEFAULT_COMPLETION_TOKENS
    )

    if requires_chunking:

        allocation_status = (
            "INSUFFICIENT_COMPLETION_BUDGET"
        )

    elif below_default_completion:

        allocation_status = (
            "REDUCED_COMPLETION_BUDGET"
        )

    else:

        allocation_status = (
            "ADAPTIVE_BUDGET_AVAILABLE"
        )

    return {
        "available_completion_tokens":
            available_completion_tokens,

        "preferred_completion_tokens":
            preferred_completion_tokens,

        "requested_completion_tokens":
            requested_completion_tokens,

        "allocated_completion_tokens":
            allocated_completion_tokens,

        "minimum_completion_tokens":
            MIN_COMPLETION_TOKENS,

        "maximum_completion_tokens":
            MAX_COMPLETION_TOKENS,

        "requires_chunking":
            requires_chunking,

        "below_default_completion":
            below_default_completion,

        "allocation_status":
            allocation_status
    }


# ==========================================
# 5. CALCULATE COMPLETE TOKEN BUDGET
# ==========================================

def calculate_token_budget(
    model_name: str,
    messages: list,
    response_format: dict | None = None,
    completion_tokens: int | None = DEFAULT_COMPLETION_TOKENS
) -> dict:

    if completion_tokens is not None:

        if (
            type(completion_tokens) is not int
            or completion_tokens <= 0
        ):

            raise ValueError(
                "Completion token allowance "
                "must be a positive integer."
            )

    model_limit = MODEL_TOKEN_LIMITS.get(
        model_name,
        DEFAULT_TOKEN_LIMIT
    )

    usable_budget = (
        model_limit - SAFETY_MARGIN
    )

    request_estimate = estimate_request_tokens(
        messages=messages,
        response_format=response_format
    )

    estimated_input_tokens = request_estimate[
        "estimated_input_tokens"
    ]

    # --------------------------------------
    # Calculate adaptive allocation
    # --------------------------------------

    adaptive_allocation = (
        calculate_adaptive_completion(
            model_name=model_name,

            estimated_input_tokens=(
                estimated_input_tokens
            )
        )
    )

    # --------------------------------------
    # Select budgeting mode
    # --------------------------------------

    if completion_tokens is None:

        budget_mode = "Adaptive"

        selected_completion_tokens = (
            adaptive_allocation[
                "allocated_completion_tokens"
            ]
        )

    else:

        budget_mode = "Fixed"

        selected_completion_tokens = (
            completion_tokens
        )

    # --------------------------------------
    # Calculate estimated total usage
    # --------------------------------------

    estimated_total_tokens = (
        estimated_input_tokens
        + selected_completion_tokens
    )

    remaining_budget = (
        usable_budget
        - estimated_total_tokens
    )

    within_budget = (
        estimated_total_tokens <= usable_budget
        and selected_completion_tokens > 0
    )

    requires_chunking = adaptive_allocation[
        "requires_chunking"
    ]

    safe_to_attempt = (
        within_budget
        and selected_completion_tokens
        >= MIN_COMPLETION_TOKENS
    )

    return {
        "model_name":
            model_name,

        "model_tpm_limit":
            model_limit,

        "safety_margin":
            SAFETY_MARGIN,

        "usable_token_budget":
            usable_budget,

        "budget_mode":
            budget_mode,

        **request_estimate,

        "completion_token_allowance":
            selected_completion_tokens,

        "estimated_total_tokens":
            estimated_total_tokens,

        "remaining_budget":
            remaining_budget,

        "within_budget":
            within_budget,

        "budget_utilization_percent":
            round(
                estimated_total_tokens
                / usable_budget * 100,
                2
            ),

        "adaptive_allocation":
            adaptive_allocation,

        "requires_chunking":
            requires_chunking,

        "safe_to_attempt":
            safe_to_attempt
    }


# ==========================================
# 6. ADAPTIVE TOKEN BUDGET INTERFACE
# ==========================================

def calculate_adaptive_token_budget(
    model_name: str,
    messages: list,
    response_format: dict | None = None
) -> dict:

    return calculate_token_budget(
        model_name=model_name,

        messages=messages,

        response_format=response_format,

        completion_tokens=None
    )


# ==========================================
# 7. PRIVACY-SAFE TOKEN DIAGNOSTICS
# ==========================================

def print_token_budget(
    budget: dict
) -> None:

    print("\n" + "=" * 50)

    print("HIREIQ TOKEN BUDGET REPORT")

    print("=" * 50)

    print(
        "AI Model:",
        budget["model_name"]
    )

    print(
        "Budget Mode:",
        budget["budget_mode"]
    )

    print(
        "Model TPM Limit:",
        budget["model_tpm_limit"]
    )

    print(
        "Safety Margin:",
        budget["safety_margin"]
    )

    print(
        "Usable Token Budget:",
        budget["usable_token_budget"]
    )

    print(
        "Estimated Message Tokens:",
        budget["estimated_message_tokens"]
    )

    print(
        "Estimated Schema Tokens:",
        budget["estimated_schema_tokens"]
    )

    print(
        "Estimated Input Tokens:",
        budget["estimated_input_tokens"]
    )

    print(
        "Completion Token Allowance:",
        budget["completion_token_allowance"]
    )

    print(
        "Estimated Total Tokens:",
        budget["estimated_total_tokens"]
    )

    print(
        "Remaining Budget:",
        budget["remaining_budget"]
    )

    print(
        "Budget Utilization:",
        budget["budget_utilization_percent"],
        "%"
    )

    print(
        "Within Estimated Budget:",
        budget["within_budget"]
    )

    print(
        "Requires Chunking:",
        budget["requires_chunking"]
    )

    print(
        "Safe to Attempt (Estimated):",
        budget["safe_to_attempt"]
    )

    allocation = budget[
        "adaptive_allocation"
    ]

    print(
        "Available Completion Tokens:",
        allocation["available_completion_tokens"]
    )

    print(
        "Recommended Adaptive Completion:",
        allocation["allocated_completion_tokens"]
    )

    print(
        "Allocation Status:",
        allocation["allocation_status"]
    )

    print("=" * 50)
