"""UUIDv7 primary keys (time-ordered → better index locality, docs/04-data-model.md)."""

import uuid

import uuid_utils


def uuid7() -> uuid.UUID:
    """Return a stdlib uuid.UUID generated with the UUIDv7 layout."""
    return uuid.UUID(bytes=uuid_utils.uuid7().bytes)
