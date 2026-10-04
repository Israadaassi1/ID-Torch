"""Markdown section pinning (R6.6). Pure — no DB needed."""

from studio_api.docs.sections import (
    apply_pinned_sections,
    section_headings,
    split_sections,
)

DOC = """# Vision demo

Intro line.

## Datasets

Cats vs dogs, 1000 samples.

## Models

Cat classifier (image classification).

## Runs

4 runs, 2 succeeded.
"""


def test_split_sections_separates_preamble_from_each_h2() -> None:
    sections = split_sections(DOC)
    assert sections[0][0] is None
    assert "# Vision demo" in sections[0][1]
    assert "Intro line." in sections[0][1]
    assert [h for h, _ in sections[1:]] == ["Datasets", "Models", "Runs"]
    assert "Cats vs dogs, 1000 samples." in dict(sections)["Datasets"]


def test_section_headings_lists_only_h2_in_order() -> None:
    assert section_headings(DOC) == ["Datasets", "Models", "Runs"]


def test_section_headings_is_empty_for_a_document_with_no_h2() -> None:
    assert section_headings("# Just a title\n\nNo sections here.") == []


def test_apply_pinned_sections_is_a_noop_with_nothing_pinned() -> None:
    new_doc = DOC.replace("1000 samples", "2000 samples")
    assert apply_pinned_sections(new_doc, DOC, []) == new_doc


def test_apply_pinned_sections_restores_only_the_pinned_heading() -> None:
    new_doc = DOC.replace("1000 samples", "2000 samples").replace(
        "image classification", "computer vision"
    )
    result = apply_pinned_sections(new_doc, DOC, ["Datasets"])
    # Pinned section restored verbatim from the prior version...
    assert "1000 samples" in result
    assert "2000 samples" not in result
    # ...but the unpinned section still reflects the new content.
    assert "computer vision" in result
    assert "image classification" not in result


def test_apply_pinned_sections_restores_multiple_headings() -> None:
    new_doc = (
        DOC.replace("1000 samples", "2000 samples")
        .replace("image classification", "computer vision")
        .replace("2 succeeded", "3 succeeded")
    )
    result = apply_pinned_sections(new_doc, DOC, ["Datasets", "Runs"])
    assert "1000 samples" in result
    assert "computer vision" in result  # Models was not pinned
    assert "2 succeeded" in result
    assert "3 succeeded" not in result


def test_apply_pinned_sections_ignores_a_heading_the_new_content_no_longer_has() -> None:
    new_doc = "# Vision demo\n\n## Models\n\nCat classifier.\n"
    result = apply_pinned_sections(new_doc, DOC, ["Datasets"])
    assert result == new_doc


def test_pinning_a_heading_that_does_not_exist_in_the_prior_version_changes_nothing() -> None:
    new_doc = DOC + "\n## Deployments\n\ncat-model, healthy.\n"
    result = apply_pinned_sections(new_doc, DOC, ["Deployments"])
    assert result == new_doc
