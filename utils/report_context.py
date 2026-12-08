import re


_SECTION_PRIORITIES = (
    ("executive summary", 100),
    ("key finding", 90),
    ("important data", 85),
    ("evidence", 85),
    ("different perspectives", 75),
    ("impacts", 75),
    ("risks", 70),
    ("conclusion", 65),
    ("background", 50),
    ("introduction", 45),
    ("future outlook", 40),
)
COMPARISON_REPORT_MAX_CHARS = 2400


def _section_priority(section):
    match = re.match(r"\s*#{1,6}\s+(.+)", section)
    if not match:
        return 110

    heading = match.group(1).strip().lower()
    if heading == "title":
        return 110
    for label, priority in _SECTION_PRIORITIES:
        if label in heading:
            return priority
    return 30


def _trim_preserving_ends(text, limit):
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[:limit]
    head_length = (limit - 3) // 2
    tail_length = limit - head_length - 3
    return f"{text[:head_length]}...{text[-tail_length:]}"


def compact_report(report, max_chars=9000):
    text = str(report or "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(?mi)^#{1,6}\s+sources\b[\s\S]*$", "", text).strip()
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    if len(text) <= max_chars:
        return text

    sections = [
        section.strip()
        for section in re.split(r"(?m)(?=^#{1,6}\s)", text)
        if section.strip()
    ]
    if len(sections) <= 1:
        return _trim_preserving_ends(text, max_chars)

    ranked_sections = sorted(
        enumerate(sections),
        key=lambda item: (-_section_priority(item[1]), item[0]),
    )
    selected = {}
    used_chars = 0
    for index, section in ranked_sections:
        separator_chars = 2 if selected else 0
        available = max_chars - used_chars - separator_chars
        if available <= 0:
            break
        excerpt = _trim_preserving_ends(section, available)
        selected[index] = excerpt
        used_chars += separator_chars + len(excerpt)
        if len(excerpt) < len(section):
            break

    return "\n\n".join(selected[index] for index in sorted(selected))


def _comparison_report_excerpt(report, max_chars):
    text = str(report or "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(?mi)^#{1,6}\s+sources\b[\s\S]*$", "", text).strip()
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    sections = [
        section.strip()
        for section in re.split(r"(?m)(?=^#{1,6}\s)", text)
        if section.strip()
    ]
    if len(sections) <= 1:
        return _trim_preserving_ends(text, max_chars)

    relevant_sections = [
        (index, section)
        for index, section in enumerate(sections)
        if _section_priority(section) >= 65
    ]
    if not relevant_sections:
        return compact_report(text, max_chars=max_chars)

    ranked_sections = sorted(
        relevant_sections,
        key=lambda item: (-_section_priority(item[1]), item[0]),
    )
    selected = {}
    used_chars = 0
    for index, section in ranked_sections:
        separator_chars = 2 if selected else 0
        available = max_chars - used_chars - separator_chars
        if available <= 0:
            break
        excerpt = _trim_preserving_ends(section, available)
        selected[index] = excerpt
        used_chars += separator_chars + len(excerpt)
        if len(excerpt) < len(section):
            break

    return "\n\n".join(selected[index] for index in sorted(selected))


def compact_comparison_reports(research):
    return {
        key: {
            "topic": research[key]["topic"],
            "report": _comparison_report_excerpt(
                research[key].get("report", ""),
                COMPARISON_REPORT_MAX_CHARS,
            ),
        }
        for key in ("research1", "research2")
    }
