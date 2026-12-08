import logging
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from agents import _require_chat_model, provider_logging_config


logger = logging.getLogger(__name__)
MAX_COMPARISON_OUTPUT_TOKENS = 700
MAX_GROQ_RETRIES = 2
MAX_RETRY_AFTER_SECONDS = 60
RETRY_BASE_SECONDS = 1


def _status_code(error):
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(getattr(error, "response", None), "status_code", None)
    return status


def _is_groq_model(model):
    identity = f"{type(model).__module__}.{type(model).__name__}".lower()
    return "groq" in identity


def _retry_after_seconds(error):
    responses = (getattr(error, "response", None), error)
    for response in responses:
        headers = getattr(response, "headers", None)
        if not headers:
            continue
        value = headers.get("Retry-After")
        if value is None:
            value = next(
                (
                    header_value
                    for header, header_value in headers.items()
                    if str(header).lower() == "retry-after"
                ),
                None,
            )
        if value is None:
            continue

        try:
            return max(float(value), 0)
        except (TypeError, ValueError):
            try:
                retry_time = parsedate_to_datetime(str(value))
                if retry_time.tzinfo is None:
                    retry_time = retry_time.replace(tzinfo=timezone.utc)
                return max((retry_time - datetime.now(timezone.utc)).total_seconds(), 0)
            except (TypeError, ValueError, OverflowError):
                logger.warning("Groq returned an invalid Retry-After header.")
                return None
    return None


def _disable_groq_sdk_retries(model):
    if not _is_groq_model(model):
        return model

    client_resource = getattr(model, "client", None)
    root_client = getattr(client_resource, "_client", None)
    with_options = getattr(root_client, "with_options", None)
    model_copy = getattr(model, "model_copy", None)
    if not callable(with_options) or not callable(model_copy):
        return model

    retry_disabled_client = with_options(max_retries=0)
    return model_copy(update={
        "client": retry_disabled_client.chat.completions,
        "max_retries": 0,
    })


def _invoke_groq_with_retry(model, prompt):
    model = _disable_groq_sdk_retries(model)
    for attempt in range(MAX_GROQ_RETRIES + 1):
        try:
            return model.invoke(
                prompt,
                config=provider_logging_config("research_comparison"),
                max_tokens=MAX_COMPARISON_OUTPUT_TOKENS,
            )
        except Exception as error:
            if (
                not _is_groq_model(model)
                or _status_code(error) != 429
                or attempt >= MAX_GROQ_RETRIES
            ):
                raise

            retry_after = _retry_after_seconds(error)
            if retry_after is not None:
                if retry_after > MAX_RETRY_AFTER_SECONDS:
                    logger.warning(
                        "Groq Retry-After exceeds the bounded comparison wait; "
                        "returning the HTTP 429 error without an early retry."
                    )
                    raise
                delay = retry_after
            else:
                delay = min(RETRY_BASE_SECONDS * (2 ** attempt), MAX_RETRY_AFTER_SECONDS)

            logger.warning(
                "Groq comparison request returned HTTP 429; retrying attempt %s/%s "
                "after %.1f seconds.",
                attempt + 2,
                MAX_GROQ_RETRIES + 1,
                delay,
            )
            time.sleep(delay)


def invoke_comparison_llm(prompt):
    configured_model = _require_chat_model()
    primary = getattr(configured_model, "runnable", configured_model)
    fallbacks = getattr(configured_model, "fallbacks", ())

    # Retry configured Groq fallbacks directly so a retry never reruns Mistral.
    try:
        return _invoke_groq_with_retry(primary, prompt)
    except Exception as primary_error:
        if not fallbacks:
            raise

        last_error = primary_error
        for fallback in fallbacks:
            try:
                return _invoke_groq_with_retry(fallback, prompt)
            except Exception as fallback_error:
                last_error = fallback_error

        raise last_error from primary_error
