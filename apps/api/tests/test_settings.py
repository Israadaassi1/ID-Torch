"""Settings validation: the public development JWT secret works in dev only."""

import pytest
from pydantic import ValidationError

from studio_api.settings import Settings

DEV_SECRET = Settings.model_fields["jwt_secret"].default


def test_development_accepts_the_public_secret() -> None:
    assert Settings(env="dev", jwt_secret=DEV_SECRET).jwt_secret == DEV_SECRET


@pytest.mark.parametrize("env", ["staging", "prod"])
def test_other_environments_refuse_the_public_secret(env: str) -> None:
    with pytest.raises(ValidationError, match="public development secret") as caught:
        Settings(env=env, jwt_secret=DEV_SECRET, smtp_password="must-not-be-printed")
    assert "must-not-be-printed" not in str(caught.value)


@pytest.mark.parametrize("env", ["staging", "prod"])
def test_other_environments_accept_their_own_secret(env: str) -> None:
    assert Settings(env=env, jwt_secret="x" * 32).env == env
