import os
import logging
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from langchain.agents import create_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_mistralai import ChatMistralAI
from langchain_core.runnables import RunnableLambda
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import web_search, scrape_url
from dotenv import load_dotenv
from utils.report_context import compact_report

load_dotenv()

logger = logging.getLogger(__name__)

GROQ_MODEL_ID = "openai/gpt-oss-120b"
MAX_CRITIC_OUTPUT_TOKENS = 600
MAX_CRITIC_GROQ_RETRIES = 2
MAX_CRITIC_RETRY_WAIT_SECONDS = 60
MAX_CRITIC_EMPTY_RESPONSE_RETRIES = 1
CRITIC_RETRY_REPORT_MAX_CHARS = 3600
CRITIC_RETRY_EVIDENCE_MAX_CHARS = 1400
CRITIC_RETRY_SCRAPED_MAX_CHARS = 900


class LLMConfigurationError(RuntimeError):
    """Raised when no supported language-model provider is configured."""


def _http_status_code(error):
    if isinstance(error, str):
        match = re.search(
            r"\b(?:HTTP(?:\s+status)?|status(?:_code)?|Error code|response)"
            r"\s*[:= ]\s*(\d{3})\b",
            error,
            re.IGNORECASE,
        )
        return int(match.group(1)) if match else None

    pending = [error]
    seen = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))

        status = getattr(current, "status_code", None)
        if status is None:
            status = getattr(getattr(current, "response", None), "status_code", None)
        if status is not None:
            return status

        for nested in (
            getattr(current, "__cause__", None),
            getattr(current, "__context__", None),
        ):
            if isinstance(nested, BaseException):
                pending.append(nested)
    return None


def _retry_after_seconds(error):
    for candidate in (getattr(error, "response", None), error):
        headers = getattr(candidate, "headers", None)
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
                return max(
                    (retry_time - datetime.now(timezone.utc)).total_seconds(),
                    0,
                )
            except (TypeError, ValueError, OverflowError):
                logger.warning("Groq Critic returned an invalid Retry-After header.")

    message = " ".join(
        str(value)
        for value in (getattr(error, "body", None), error)
        if value is not None
    )
    match = re.search(
        r"(?:retry|try again)\s+(?:after|in)\s+"
        r"(\d+(?:\.\d+)?)\s*(?:s|sec(?:ond)?s?)\b",
        message,
        re.IGNORECASE,
    )
    return float(match.group(1)) if match else None


def _is_groq_model(model):
    identity = f"{type(model).__module__}.{type(model).__name__}".lower()
    return "groq" in identity


def _critic_response_text(response):
    content = getattr(response, "content", response)
    if isinstance(content, str):
        text = content
    elif isinstance(content, dict):
        value = content.get("text", content.get("output_text"))
        text = value if isinstance(value, str) else ""
    elif isinstance(content, list):
        text_parts = []
        for block in content:
            if isinstance(block, str):
                value = block
            elif isinstance(block, dict):
                value = block.get("text")
            else:
                value = getattr(block, "text", None)
            if isinstance(value, str):
                text_parts.append(value)
        text = "".join(text_parts)
    else:
        value = getattr(content, "text", None)
        text = value if isinstance(value, str) else ""

    if text.strip():
        return text.strip()

    for field in ("text", "output_text"):
        value = getattr(response, field, None)
        if isinstance(value, str) and value.strip():
            return value.strip()

    additional_kwargs = getattr(response, "additional_kwargs", None)
    if isinstance(additional_kwargs, dict):
        for field in ("text", "output_text"):
            value = additional_kwargs.get(field)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def _critic_response_is_empty(response):
    return not _critic_response_text(response)


def _critic_response_diagnostic(response):
    content = getattr(response, "content", response)
    return (
        type(response).__name__,
        type(content).__name__,
        _critic_response_is_empty(response),
    )


def _critic_section(prompt, heading, next_heading):
    start = prompt.find(heading)
    if start < 0:
        return ""
    start += len(heading)
    end = prompt.find(next_heading, start)
    return prompt[start:end if end >= 0 else None].strip()


def _limit_critic_text(value, limit):
    text = " ".join(str(value).split())
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[:limit]
    head_length = (limit - 3) // 2
    return f"{text[:head_length]}...{text[-(limit - head_length - 3):]}"


def _compact_critic_retry_input(value):
    messages = value.to_messages() if hasattr(value, "to_messages") else value
    messages = list(messages) if isinstance(messages, (list, tuple)) else []
    human_message = next(
        (
            message
            for message in reversed(messages)
            if getattr(message, "type", None) == "human"
        ),
        None,
    )
    human_content = getattr(human_message, "content", "")
    prompt = _critic_response_text(human_content)

    evidence_heading = "Compact Tavily Search Evidence (source title, URL, and excerpts):"
    scraped_heading = "Relevant Scraped Excerpts:"
    report_heading = "Report:"
    feedback_heading = "Return useful, concise feedback in this exact structure:"
    topic = _critic_section(prompt, "Topic:", f"\n\n{evidence_heading}")
    evidence = _critic_section(
        prompt,
        evidence_heading,
        f"\n\n{scraped_heading}",
    )
    scraped = _critic_section(
        prompt,
        scraped_heading,
        f"\n\n{report_heading}",
    )
    report = _critic_section(
        prompt,
        report_heading,
        f"\n\n{feedback_heading}",
    )

    if not topic and not report:
        prompt = "\n\n".join(
            _critic_response_text(getattr(message, "content", ""))
            for message in messages
        )
        return [
            SystemMessage(
                content=(
                    "Review the report only against the supplied evidence. "
                    "Give concise, constructive feedback on accuracy, omissions, "
                    "clarity, and source use without adding facts."
                )
            ),
            HumanMessage(content=_limit_critic_text(prompt, 4500)),
        ]

    compact_prompt = (
        f"Topic:\n{_limit_critic_text(topic, 300)}\n\n"
        f"Verified source evidence:\n"
        f"{_limit_critic_text(evidence, CRITIC_RETRY_EVIDENCE_MAX_CHARS)}\n\n"
        f"Relevant scraped evidence:\n"
        f"{_limit_critic_text(scraped, CRITIC_RETRY_SCRAPED_MAX_CHARS)}\n\n"
        f"Report:\n"
        f"{compact_report(report, max_chars=CRITIC_RETRY_REPORT_MAX_CHARS)}\n\n"
        "Return concise feedback with a score, factual consistency, unsupported "
        "claims, omissions, clarity/source usage, and prioritized revision "
        "instructions."
    )
    return [
        SystemMessage(
            content=(
                "Review only against the supplied evidence. Be concise, "
                "evidence-based, and constructive; do not add outside facts."
            )
        ),
        HumanMessage(content=compact_prompt),
    ]


def _groq_model_with_critic_retries(model, groq_errors):
    def invoke(value, config=None, **kwargs):
        current_value = value
        rate_limit_retries = 0
        empty_response_retries = 0
        while True:
            try:
                response = model.invoke(current_value, config=config, **kwargs)
            except Exception as error:
                groq_errors.append(error)
                if (
                    _http_status_code(error) != 429
                    or rate_limit_retries >= MAX_CRITIC_GROQ_RETRIES
                ):
                    raise

                delay = _retry_after_seconds(error)
                if delay is not None and delay > MAX_CRITIC_RETRY_WAIT_SECONDS:
                    logger.warning(
                        "Groq Critic Retry-After exceeds the bounded wait; "
                        "returning the HTTP 429 error without an early retry."
                    )
                    raise
                if delay is None:
                    delay = min(
                        2 ** rate_limit_retries,
                        MAX_CRITIC_RETRY_WAIT_SECONDS,
                    )
                logger.warning(
                    "Groq Critic request returned HTTP 429; retrying attempt "
                    "%s/%s after %.1f seconds.",
                    rate_limit_retries + 2,
                    MAX_CRITIC_GROQ_RETRIES + 1,
                    delay,
                )
                time.sleep(delay)
                rate_limit_retries += 1
                continue

            response_type, content_type, empty_response = (
                _critic_response_diagnostic(response)
            )
            logger.info(
                "critic_model_response provider=Groq response_type=%s "
                "content_type=%s empty_response=%s",
                response_type,
                content_type,
                empty_response,
            )
            if not empty_response or (
                empty_response_retries >= MAX_CRITIC_EMPTY_RESPONSE_RETRIES
            ):
                return response

            logger.warning(
                "Groq Critic returned an empty text response; retrying once "
                "with a compact prompt."
            )
            current_value = _compact_critic_retry_input(value)
            empty_response_retries += 1

    return RunnableLambda(invoke)


def _critic_model_with_groq_retries(groq_errors):
    model = _require_chat_model()
    primary = getattr(model, "runnable", None)
    fallbacks = getattr(model, "fallbacks", ())

    if primary is not None and fallbacks:
        retry_fallbacks = [
            _groq_model_with_critic_retries(fallback, groq_errors)
            if _is_groq_model(fallback)
            else fallback
            for fallback in fallbacks
        ]
        return primary.with_fallbacks(
            retry_fallbacks,
            exceptions_to_handle=getattr(
                model, "exceptions_to_handle", (Exception,)
            ),
            exception_key=getattr(model, "exception_key", None),
        )

    if _is_groq_model(model):
        return _groq_model_with_critic_retries(model, groq_errors)
    return model


def _invoke_critic_model(value, config=None):
    groq_errors = []
    model = _critic_model_with_groq_retries(groq_errors)
    try:
        return model.bind(max_tokens=MAX_CRITIC_OUTPUT_TOKENS).invoke(
            value,
            config=config,
        )
    except Exception:
        if groq_errors:
            raise groq_errors[-1] from None
        raise


def _exception_type_name(error):
    if isinstance(error, BaseException):
        return type(error).__name__
    match = re.match(r"([A-Za-z_][\w.]*)\(", str(error))
    return match.group(1).rsplit(".", 1)[-1] if match else type(error).__name__


def _sanitized_error(error):
    message = str(error)
    for name in ("MISTRAL_API_KEY", "GROQ_API_KEY", "TAVILY_API_KEY"):
        secret = os.getenv(name)
        if secret:
            message = message.replace(secret, "[REDACTED]")
    message = re.sub(
        r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,;]+",
        r"\1[REDACTED]",
        message,
    )
    return re.sub(r"\bgsk_[A-Za-z0-9_-]+\b", "[REDACTED]", message)


def _provider_from_serialized(serialized):
    identity = ".".join(str(part) for part in serialized.get("id", ())).lower()
    if "mistral" in identity:
        return "Mistral"
    if "groq" in identity:
        return "Groq"
    return None


class ProviderDiagnosticCallback(BaseCallbackHandler):
    def __init__(self, stage, primary_provider, groq_key_loaded, fallback_initialized):
        self.stage = stage
        self.primary_provider = primary_provider
        self.groq_key_loaded = groq_key_loaded
        self.fallback_initialized = fallback_initialized
        self.provider_by_run = {}

    def _fallback_attempted(self, provider):
        return (
            provider == "Groq"
            and self.primary_provider == "Mistral"
            and self.fallback_initialized
        )

    def on_chat_model_start(
        self,
        serialized,
        messages,
        *,
        run_id,
        parent_run_id=None,
        tags=None,
        metadata=None,
        **kwargs,
    ):
        _ = (messages, parent_run_id, tags, metadata, kwargs)
        provider = _provider_from_serialized(serialized)
        if provider is None:
            return

        self.provider_by_run[run_id] = provider
        logger.info(
            "llm_invocation stage=%s primary_provider=%s groq_api_key_loaded=%s "
            "groq_fallback_initialized=%s provider=%s groq_fallback_attempted=%s",
            self.stage,
            self.primary_provider,
            self.groq_key_loaded,
            self.fallback_initialized,
            provider,
            self._fallback_attempted(provider),
        )
        if self._fallback_attempted(provider):
            logger.info(
                "groq_fallback_attempt stage=%s primary_provider=%s "
                "fallback_provider=Groq",
                self.stage,
                self.primary_provider,
            )

    def on_llm_end(self, response, *, run_id, parent_run_id=None, **kwargs):
        _ = (response, parent_run_id, kwargs)
        provider = self.provider_by_run.pop(run_id, None)
        if provider is None:
            return
        logger.info(
            "llm_provider_succeeded stage=%s primary_provider=%s provider=%s "
            "groq_fallback_attempted=%s",
            self.stage,
            self.primary_provider,
            provider,
            self._fallback_attempted(provider),
        )
        if self._fallback_attempted(provider):
            logger.info(
                "groq_fallback_succeeded stage=%s fallback_provider=Groq status=success",
                self.stage,
            )

    def on_llm_error(self, error, *, run_id, parent_run_id=None, **kwargs):
        _ = (parent_run_id, kwargs)
        provider = self.provider_by_run.pop(run_id, None)
        if provider is None:
            return

        status = _http_status_code(error)
        logger.error(
            "llm_provider_failed stage=%s primary_provider=%s groq_api_key_loaded=%s "
            "groq_fallback_initialized=%s provider=%s mistral_http_402=%s "
            "groq_fallback_attempted=%s provider_http_status_code=%s "
            "groq_http_status_code=%s error_type=%s sanitized_error=%r",
            self.stage,
            self.primary_provider,
            self.groq_key_loaded,
            self.fallback_initialized,
            provider,
            provider == "Mistral" and status == 402,
            self._fallback_attempted(provider),
            status,
            status if provider == "Groq" else None,
            _exception_type_name(error),
            _sanitized_error(error),
        )
        if self._fallback_attempted(provider):
            logger.error(
                "groq_fallback_failed stage=%s fallback_provider=Groq "
                "http_status_code=%s error_type=%s sanitized_error=%r",
                self.stage,
                status,
                _exception_type_name(error),
                _sanitized_error(error),
            )


def provider_logging_config(stage):
    mistral_key_loaded = bool(os.getenv("MISTRAL_API_KEY"))
    groq_key_loaded = bool(os.getenv("GROQ_API_KEY"))
    primary_provider = "Mistral" if mistral_key_loaded else "Groq" if groq_key_loaded else "None"
    fallback_initialized = bool(getattr(_chat_model, "fallbacks", ()))
    callback = ProviderDiagnosticCallback(
        stage,
        primary_provider,
        groq_key_loaded,
        fallback_initialized,
    )
    return {
        "tags": [f"researchmind:{stage}"],
        "callbacks": [callback],
    }


def _create_chat_model():
    mistral_key = os.getenv("MISTRAL_API_KEY")
    groq_key = os.getenv("GROQ_API_KEY")
    mistral_key_loaded = bool(mistral_key)
    groq_key_loaded = bool(groq_key)

    groq_model = None
    if groq_key:
        try:
            from langchain_groq import ChatGroq
        except ImportError:
            raise RuntimeError(
                "GROQ_API_KEY is configured, but the langchain-groq dependency is missing."
            ) from None
        try:
            groq_model = ChatGroq(
                model=GROQ_MODEL_ID,
                temperature=0,
                api_key=groq_key,
            )
        except Exception as error:
            selection = (
                "Mistral primary; Groq fallback initialization failed"
                if mistral_key_loaded
                else "Groq primary initialization failed"
            )
            logger.error(
                "llm_startup_configuration mistral_api_key_loaded=%s "
                "groq_api_key_loaded=%s groq_fallback_model_initialized=False "
                "search_agent_provider_configuration=%r error_type=%s "
                "sanitized_error=%r",
                mistral_key_loaded,
                groq_key_loaded,
                selection,
                _exception_type_name(error),
                _sanitized_error(error),
            )
            raise

    if mistral_key:
        mistral_model = ChatMistralAI(
            model="ministral-14b-latest",
            temperature=0,
            api_key=mistral_key,
        )
        if groq_model is not None:
            logger.info(
                "llm_startup_configuration mistral_api_key_loaded=%s "
                "groq_api_key_loaded=%s groq_fallback_model_initialized=True "
                "search_agent_provider_configuration=%r",
                mistral_key_loaded,
                groq_key_loaded,
                "Mistral primary; Groq fallback",
            )
            return mistral_model.with_fallbacks([groq_model])
        logger.info(
            "llm_startup_configuration mistral_api_key_loaded=%s "
            "groq_api_key_loaded=%s groq_fallback_model_initialized=False "
            "search_agent_provider_configuration=%r",
            mistral_key_loaded,
            groq_key_loaded,
            "Mistral primary; no Groq fallback",
        )
        return mistral_model

    logger.info(
        "llm_startup_configuration mistral_api_key_loaded=%s "
        "groq_api_key_loaded=%s groq_fallback_model_initialized=False "
        "search_agent_provider_configuration=%r",
        mistral_key_loaded,
        groq_key_loaded,
        "Groq primary" if groq_model is not None else "unconfigured",
    )
    return groq_model


_chat_model = _create_chat_model()


def _require_chat_model():
    if _chat_model is None:
        raise LLMConfigurationError(
            "No LLM API key is configured. Set MISTRAL_API_KEY or GROQ_API_KEY in .env."
        )
    return _chat_model


def _invoke_chat_model(value, config=None):
    return _require_chat_model().invoke(value, config=config)


llm = RunnableLambda(_invoke_chat_model)


def provider_error_message(error):
    """Convert provider failures to safe, actionable messages."""
    pending = [error]
    seen = set()

    while pending:
        current = pending.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))

        if isinstance(current, LLMConfigurationError):
            return str(current)

        status = getattr(current, "status_code", None)
        if status is None:
            status = getattr(getattr(current, "response", None), "status_code", None)

        module = type(current).__module__.lower()
        error_code = str(getattr(current, "code", "")).lower()
        is_mistral_error = "mistral" in module
        if "billing_no_api_budget_configured" in error_code or (
            status == 402 and is_mistral_error
        ):
            return (
                "Mistral API billing is unavailable (HTTP 402). Activate a Mistral "
                "subscription or API budget, or configure GROQ_API_KEY for fallback."
            )
        if status == 402:
            return (
                "An external provider requires an active subscription or API budget "
                "(HTTP 402). Check that provider's billing settings."
            )
        if status == 429:
            return (
                "A provider rate limit was reached (HTTP 429). Please retry "
                "later or configure a working fallback provider."
            )

        error_type = type(current).__name__.lower()
        if isinstance(current, TimeoutError) or "timeout" in error_type:
            return "An external provider request timed out. Please try again."
        if isinstance(current, ConnectionError) or "connection" in error_type:
            return "Could not connect to an external provider. Check your network and try again."

        if any(provider in module for provider in ("mistral", "groq", "tavily")):
            if status is not None:
                return (
                    f"The external provider request failed (HTTP {status}). "
                    "Check provider configuration and availability."
                )
            return "The external provider request failed. Check provider configuration and availability."

        for nested in (
            getattr(current, "__cause__", None),
            getattr(current, "__context__", None),
        ):
            if isinstance(nested, BaseException):
                pending.append(nested)

        for attribute in ("exceptions", "__exceptions__"):
            nested_errors = getattr(current, attribute, ())
            if isinstance(nested_errors, (list, tuple)):
                pending.extend(
                    nested for nested in nested_errors
                    if isinstance(nested, BaseException)
                )

    return None

# 1st agent
def build_search_agent():
    return create_agent(
        model=_require_chat_model(),
        tools=[web_search]
    )

#2nd agent
def build_reader_agent():
    return create_agent(
        model=_require_chat_model(),
        tools=[scrape_url]
    )


#writer chain 

writer_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an expert research writer. Use only the supplied research material.
Do not invent facts, statistics, citations, source names, or URLs. If the material is limited,
say so explicitly. Write in Markdown and make every important claim traceable to the supplied sources."""),
    ("human", """Write a genuinely detailed research report on the topic below.

Topic: {topic}

Actual Tavily Search Results (JSON):
{research}

Detailed Scraped Content:
{scraped_content}

Use this structure exactly:
# Title
## Executive Summary
## Introduction
## Background / Context
## Key Findings
Include at least 5 numbered, detailed findings. Give each finding enough explanation to be useful,
including multiple paragraphs when the evidence supports it.
## Important Data / Evidence
Only include data actually present in the supplied material.
## Different Perspectives or Impacts
## Risks / Challenges
## Future Outlook
## Conclusion
## Sources
List each unique source actually present in the Tavily JSON as:
1. Source title — [URL](URL)
Never create a URL or use a source that is not in the JSON.

Target approximately 1000-1500 words when the evidence supports it. Do not pad the report with generic
information unrelated to the topic. Clearly identify gaps in the available research."""),
])

writer_chain = writer_prompt | llm | StrOutputParser()

#critic_chain 

critic_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a rigorous research critic. Use only the topic and compact source
evidence provided; do not introduce outside facts or sources. Review the complete report for
factual consistency, unsupported claims, important omissions, clarity, structure, source usage,
and possible hallucinations. Do not treat an omitted excerpt as proof that a claim is unsupported.
Be specific, evidence-based, and constructive."""),
    ("human", """Review the report against the supplied research.

Topic:
{topic}

Compact Tavily Search Evidence (source title, URL, and excerpts):
{research}

Relevant Scraped Excerpts:
{scraped_content}

Report:
{report}

Return useful, concise feedback in this exact structure:

Score: X/10

Factual Consistency:
- ...

Unsupported Claims or Hallucinations:
- ...

Missing Important Information:
- ...

Clarity and Structure:
- ...

Source Usage:
- ...

Prioritized Revision Instructions:
- ...
"""),
])

critic_llm = RunnableLambda(_invoke_critic_model)
critic_chain = critic_prompt | critic_llm

revision_prompt = ChatPromptTemplate.from_messages([
    ("system", """    You are a careful research-report editor. Revise the draft using only the
    draft and compact supporting evidence provided. Treat critic feedback as editorial guidance,
    not as evidence. Keep supported findings and citations already in the draft; do not add facts
    unless they are supported by the evidence excerpts. Remove or qualify unsupported claims,
    address supported omissions, improve clarity and structure, and preserve accurate details.
    Do not invent facts, statistics, citations, source names, or URLs. Return only the complete
    revised report as clean Markdown. Do not include critic feedback, editing notes, internal
    instructions, or a Sources section; verified sources will be appended separately."""),
    ("human", """Revise the draft research report.

Topic:
{topic}

    Compact Supporting Evidence:
    {research_evidence}

Draft Report:
{report}

Critic Feedback:
{feedback}

Return the complete final report in Markdown, based only on the supplied research material."""),
])

revision_chain = revision_prompt | llm | StrOutputParser()