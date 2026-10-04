"""Markdown section pinning (R6.6): lets a user preserve one H2 section of
a generated document across regeneration, instead of the AI silently
overwriting hand-verified content (e.g. a manually corrected metrics table).

Sections are split on H2 (`## `) headings only — H1 is the document title
and any H3+ subheadings stay inside their parent H2's body, which keeps the
split unambiguous and matches how these documents are actually structured
(see docs/service.py's SYSTEM_PROMPTS, which all ask for `## `-level
sections)."""

Section = tuple[str | None, str]


def split_sections(content_md: str) -> list[Section]:
    """Splits into (heading, section_text) pairs. Content before the first
    H2 heading (the H1 title, any preamble) has heading=None and is never
    pinnable — there's nothing to name it by."""
    lines = content_md.splitlines(keepends=True)
    sections: list[tuple[str | None, list[str]]] = [(None, [])]
    for line in lines:
        if line.startswith("## "):
            sections.append((line[3:].strip(), [line]))
        else:
            sections[-1][1].append(line)
    return [(heading, "".join(body)) for heading, body in sections]


def section_headings(content_md: str) -> list[str]:
    """Every pinnable (H2) heading in a document, in order."""
    return [heading for heading, _ in split_sections(content_md) if heading is not None]


def apply_pinned_sections(
    new_content_md: str, prior_content_md: str, pinned_headings: list[str]
) -> str:
    """Splices the prior version's text for each pinned heading back into
    freshly generated markdown — the model has no notion of "leave this
    alone", so this is enforced mechanically after the fact. A pinned
    heading that no longer exists in the new content (the model renamed or
    dropped that section) is simply not restored; there's nowhere to splice
    it into that wouldn't be confusing."""
    if not pinned_headings:
        return new_content_md
    prior_sections = dict(split_sections(prior_content_md))
    return "".join(
        prior_sections[heading]
        if heading is not None and heading in pinned_headings and heading in prior_sections
        else body
        for heading, body in split_sections(new_content_md)
    )
