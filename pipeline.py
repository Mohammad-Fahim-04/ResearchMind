import json
import logging
import re
import sys

logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s %(name)s: %(message)s",
)
logging.getLogger("agents").setLevel(logging.INFO)
logger = logging.getLogger(__name__)

from agents import (
    build_reader_agent,
    build_search_agent,
    writer_chain,
    critic_chain,
    revision_chain,
    provider_error_message,
    provider_logging_config,
)
from utils.chunker import chunk_text
from utils.embeddings import create_embeddings
from utils.report_context import compact_report
from utils.vector_store import close_client, store_embeddings

_REVISION_FEEDBACK_MAX_CHARS = 2400
_REVISION_SCRAPED_EVIDENCE_MAX_CHARS = 1800
_REVISION_SEARCH_SNIPPET_MAX_CHARS = 240
_CRITIC_REPORT_MAX_CHARS = 8000
_CRITIC_SEARCH_RESULT_LIMIT = 5
_CRITIC_SEARCH_SNIPPET_MAX_CHARS = 220


def _log_status(message):
    """Keep subprocess stdout reserved for the final JSON payload."""
    print(message, file=sys.stderr, flush=True)


def _parse_json_content(content):
    if isinstance(content, (dict, list)):
        return content
    if not isinstance(content, str):
        return None
    candidate = content.strip()
    if candidate.startswith("```"):
        candidate = candidate.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return None


def _extract_search_results(messages):
    for message in messages:
        if getattr(message, "name", None) != "web_search":
            continue

        parsed = _parse_json_content(getattr(message, "content", ""))
        if not isinstance(parsed, list) or not all(
            isinstance(item, dict) for item in parsed
        ):
            continue

        results = []
        seen_urls = set()
        for item in parsed:
            url = item.get("url")
            if url and url not in seen_urls:
                seen_urls.add(url)
                results.append({
                    "title": item.get("title", "Untitled source"),
                    "url": url,
                    "content": item.get("content", ""),
                })
        if results:
            return results

    raise ValueError("The search agent did not return results from the web_search tool.")


def _extract_tool_text(messages):
    for message in reversed(messages):
        if message.__class__.__name__ == "ToolMessage":
            return getattr(message, "content", "")
    return messages[-1].content


def _append_verified_sources(report, sources):
    source_lines = ["## Sources", ""]
    for index, source in enumerate(sources, start=1):
        title = source["title"].replace("[", "\\[").replace("]", "\\]")
        url = source["url"]
        source_lines.append(f"{index}. [{title}]({url})")
    source_section = "\n".join(source_lines)
    if "## Sources" in report:
        report = report.split("## Sources", 1)[0].rstrip()
    return f"{report}\n\n{source_section}"


def _response_text(response, stage=None):
    content = getattr(response, "content", response)

    if isinstance(content, str):
        text = content
    elif isinstance(content, dict):
        value = content.get("text", content.get("output_text"))
        text = value if isinstance(value, str) else None
    elif isinstance(content, list):
        text_parts = [
            part
            if isinstance(part, str)
            else part.get("text")
            if isinstance(part, dict)
            else getattr(part, "text", None)
            for part in content
        ]
        text = "".join(part for part in text_parts if isinstance(part, str))
    else:
        value = getattr(content, "text", None)
        text = value if isinstance(value, str) else None

    if not isinstance(text, str) or not text.strip():
        for field in ("text", "output_text"):
            value = getattr(response, field, None)
            if isinstance(value, str) and value.strip():
                text = value
                break

    if not isinstance(text, str) or not text.strip():
        additional_kwargs = getattr(response, "additional_kwargs", None)
        if isinstance(additional_kwargs, dict):
            for field in ("text", "output_text"):
                value = additional_kwargs.get(field)
                if isinstance(value, str) and value.strip():
                    text = value
                    break

    empty_response = not isinstance(text, str) or not text.strip()
    if stage is not None:
        logger.info(
            "llm_response_diagnostic stage=%s response_type=%s "
            "content_type=%s empty_response=%s",
            stage,
            type(response).__name__,
            type(content).__name__,
            empty_response,
        )

    if text is None:
        raise TypeError(
            f"Expected a text response or message with text content, got {type(content).__name__}."
        )

    text = text.strip()
    if not text:
        raise ValueError("The language model returned an empty text response.")
    return text


def _truncate_context_text(value, limit):
    text = " ".join(str(value).split())
    if len(text) <= limit:
        return text
    prefix = text[:limit - 3]
    truncated = prefix.rsplit(" ", 1)[0] or prefix
    return f"{truncated}..."


def _compact_critic_feedback(feedback):
    feedback = re.sub(r"\n\s*\n+", "\n", str(feedback).strip())
    if len(feedback) <= _REVISION_FEEDBACK_MAX_CHARS:
        return feedback

    section_names = (
        "Factual Consistency",
        "Unsupported Claims or Hallucinations",
        "Missing Important Information",
        "Clarity and Structure",
        "Source Usage",
        "Prioritized Revision Instructions",
    )
    sections = {}
    current_section = "General Feedback"
    for line in feedback.splitlines():
        heading = line.strip().rstrip(":")
        if heading in section_names:
            current_section = heading
            sections.setdefault(current_section, [])
        else:
            sections.setdefault(current_section, []).append(line.strip())

    ordered_names = ("Prioritized Revision Instructions",) + tuple(
        name for name in section_names if name != "Prioritized Revision Instructions"
    ) + ("General Feedback",)
    compacted = []
    for name in ordered_names:
        body = " ".join(part for part in sections.get(name, []) if part)
        if not body:
            continue
        limit = 650 if name == "Prioritized Revision Instructions" else 220
        compacted.append(f"{name}: {_truncate_context_text(body, limit)}")
    return _truncate_context_text(
        "\n".join(compacted), _REVISION_FEEDBACK_MAX_CHARS
    )


def _revision_query_terms(topic, feedback):
    stop_words = {
        "about", "after", "also", "and", "are", "but", "for", "from",
        "has", "have", "into", "its", "more", "not", "our", "that",
        "the", "their", "there", "these", "this", "was", "were", "with",
    }
    query_terms = {
        term.lower()
        for term in re.findall(r"[A-Za-z0-9%]+", f"{topic} {feedback}")
        if len(term) > 2 and term.lower() not in stop_words
    }
    return query_terms


def _rank_relevant_sentences(topic, feedback, content):
    text = " ".join(str(content).split())
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text)
        if sentence.strip()
    ]
    query_terms = _revision_query_terms(topic, feedback)
    ranked = []
    for index, sentence in enumerate(sentences):
        terms = {term.lower() for term in re.findall(r"[A-Za-z0-9%]+", sentence)}
        overlap = len(query_terms.intersection(terms))
        if not overlap:
            continue
        numeric_bonus = int(bool(re.search(r"\d", sentence)))
        ranked.append((overlap * 2 + numeric_bonus, -index, sentence))
    ranked.sort(reverse=True)
    return ranked


def _relevant_scraped_evidence(topic, feedback, scraped_content):
    ranked = _rank_relevant_sentences(topic, feedback, scraped_content)
    excerpts = []
    total_chars = 0
    for _, _, sentence in ranked:
        excerpt = _truncate_context_text(sentence, 360)
        separator_chars = 1 if excerpts else 0
        if total_chars + separator_chars + len(excerpt) > _REVISION_SCRAPED_EVIDENCE_MAX_CHARS:
            continue
        excerpts.append(excerpt)
        total_chars += separator_chars + len(excerpt)
        if len(excerpts) == 6:
            break
    return "\n".join(excerpts)


def _build_final_revision_input(topic, search_results, scraped_content, report, feedback):
    compact_feedback = _compact_critic_feedback(feedback)
    evidence_lines = []
    for index, source in enumerate(search_results[:5], start=1):
        snippets = _rank_relevant_sentences(
            topic, compact_feedback, source.get("content", "")
        )
        if not snippets:
            continue
        title = _truncate_context_text(source.get("title", "Untitled source"), 160)
        snippet = _truncate_context_text(
            snippets[0][2], _REVISION_SEARCH_SNIPPET_MAX_CHARS
        )
        if snippet:
            evidence_lines.append(f"Search result {index} - {title}: {snippet}")

    scraped_evidence = _relevant_scraped_evidence(
        topic, compact_feedback, scraped_content
    )
    if scraped_evidence:
        evidence_lines.append(f"Relevant scraped excerpts:\n{scraped_evidence}")

    compact_report = str(report).split("## Sources", 1)[0].strip()
    compact_report = re.sub(r"[ \t]+", " ", compact_report)
    compact_report = re.sub(r"\n{3,}", "\n\n", compact_report)
    return {
        "topic": topic,
        "research_evidence": "\n\n".join(evidence_lines),
        "report": compact_report,
        "feedback": compact_feedback,
    }


def _build_critic_input(topic, search_results, scraped_content, report):
    compact_search_results = []
    for source in search_results[:_CRITIC_SEARCH_RESULT_LIMIT]:
        content = str(source.get("content", ""))
        ranked_excerpts = _rank_relevant_sentences(topic, "", content)
        excerpts = [
            _truncate_context_text(sentence, _CRITIC_SEARCH_SNIPPET_MAX_CHARS)
            for _, _, sentence in ranked_excerpts[:2]
        ]
        if not excerpts and content:
            excerpts.append(
                _truncate_context_text(content, _CRITIC_SEARCH_SNIPPET_MAX_CHARS)
            )
        compact_search_results.append({
            "title": _truncate_context_text(source.get("title", "Untitled source"), 160),
            "url": source.get("url", ""),
            "excerpts": excerpts,
        })

    scraped_evidence = _relevant_scraped_evidence(topic, "", scraped_content)
    if not scraped_evidence:
        scraped_evidence = _truncate_context_text(
            scraped_content,
            _REVISION_SCRAPED_EVIDENCE_MAX_CHARS,
        )

    return {
        "topic": topic,
        "research": json.dumps(compact_search_results, ensure_ascii=False),
        "scraped_content": scraped_evidence,
        "report": compact_report(report, max_chars=_CRITIC_REPORT_MAX_CHARS),
    }


def _run_research_pipeline(topic: str, research_id: str | None = None) -> dict:

    state = {"topic": topic, "statuses": {"search": "RUNNING"}}

    #search agent working 
    _log_status("step 1 - search agent is working")

    search_agent = build_search_agent()
    search_result = search_agent.invoke({
        "messages" : [("user", f"Use the web_search tool for this topic: {topic}. Return the exact JSON array from the tool, with each item's title, url, and content. Do not summarize it or invent sources.")]
    }, config=provider_logging_config("search_agent"))
    state["search_results"] = _extract_search_results(search_result["messages"])
    state["statuses"]["search"] = "DONE"
    state["statuses"]["reader"] = "RUNNING"

    _log_status(f"step 1 complete - {len(state['search_results'])} sources found")

    #step 2 - reader agent 
    _log_status("step 2 - reader agent is scraping a top resource")

    reader_agent = build_reader_agent()
    reader_result = reader_agent.invoke({
        "messages": [("user",
            f"Based on the following search results about '{topic}', "
            f"pick the most relevant URL and scrape it for deeper content.\n\n"
            f"Search Results:\n{json.dumps(state['search_results'], indent=2)}"
        )]
    }, config=provider_logging_config("research_agent"))

    state["scraped_content"] = _extract_tool_text(reader_result["messages"])
    state["statuses"]["reader"] = "DONE"
    state["statuses"]["writer"] = "RUNNING"

    _log_status("step 2 complete - scraped content received")

    #step 3 - writer chain 

    _log_status("step 3 - writer is drafting the report")

    draft_report = _response_text(writer_chain.invoke({
        "topic" : topic,
        "research" : json.dumps(state["search_results"], indent=2),
        "scraped_content": state["scraped_content"],
    }, config=provider_logging_config("report_writer")))
    state["statuses"]["writer"] = "DONE"
    state["statuses"]["critic"] = "RUNNING"

    _log_status("step 3 complete - report drafted")

    #critic report 

    _log_status("step 4 - critic is reviewing the report")

    critic_response = critic_chain.invoke(
        _build_critic_input(
            topic,
            state["search_results"],
            state["scraped_content"],
            draft_report,
        ),
        config=provider_logging_config("critic_agent"),
    )
    state["feedback"] = _response_text(
        critic_response,
        stage="critic_agent",
    )
    state["statuses"]["critic"] = "DONE"

    _log_status("step 4 complete - critic feedback received")

    state["statuses"]["writer"] = "RUNNING"
    _log_status("step 5 - writer is revising the report")

    revised_report = _response_text(revision_chain.invoke(
        _build_final_revision_input(
            topic,
            state["search_results"],
            state["scraped_content"],
            draft_report,
            state["feedback"],
        ),
        config=provider_logging_config("final_report_writer"),
    ))
    state["report"] = _append_verified_sources(
        revised_report, state["search_results"]
    )
    state["statuses"]["writer"] = "DONE"

    _log_status("step 5 complete - final report revised")
    state["chunks"] = chunk_text(state["report"])
    _log_status(f"DIAGNOSTIC chunks length: {len(state['chunks'])}")
    embeddings = create_embeddings(state["chunks"])
    _log_status(f"DIAGNOSTIC embeddings length: {len(embeddings)}")
    stored_vectors = store_embeddings(embeddings, state["chunks"], research_id)
    _log_status(f"DIAGNOSTIC store_embeddings result: {stored_vectors}")

    return state


def run_research_pipeline(topic: str, research_id: str | None = None) -> dict:
    try:
        return _run_research_pipeline(topic, research_id)
    except Exception as error:
        safe_message = provider_error_message(error)
        if safe_message:
            raise RuntimeError(safe_message) from None
        raise
    finally:
        close_client()



if __name__ == "__main__":
    topic = input("\n Enter a research topic : ")
    run_research_pipeline(topic)
