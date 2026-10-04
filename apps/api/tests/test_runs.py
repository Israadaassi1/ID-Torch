"""Pure-logic tests for the runs router (FR-8.1, R2.4)."""

from studio_api.runs.router import _code_hash


def test_code_hash_extracts_the_digest_from_a_content_addressed_key() -> None:
    assert _code_hash("11111111-1111-1111-1111-111111111111/abc123def456.json") == "abc123def456"


def test_code_hash_tolerates_missing_or_empty_keys() -> None:
    assert _code_hash(None) is None
    assert _code_hash("") is None


def test_code_hash_is_lenient_about_shape() -> None:
    assert _code_hash("bare-hash.json") == "bare-hash"
    assert _code_hash("no-extension") == "no-extension"
