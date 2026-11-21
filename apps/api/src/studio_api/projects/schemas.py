import uuid
from datetime import datetime

from pydantic import BaseModel, EmailStr, Field

from studio_api.models import Role


class CreateProjectRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=2000)


class UpdateProjectRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=2000)
    archived: bool | None = None


class ProjectSettings(BaseModel):
    # FR-2.6 / FR-16.4 — already read by agent/orchestrator.py and
    # registry/router.py; this endpoint is the write path for both.
    auto_approve_agent: bool = False
    require_prod_approval: bool = False
    # NFR-7 quotas (studio_api/quotas.py) — None/unset means unlimited, the
    # behavior every existing project already had before this field existed.
    quota_ai_tokens_per_day: int | None = Field(default=None, gt=0)
    quota_storage_bytes: int | None = Field(default=None, gt=0)
    quota_training_minutes_per_day: int | None = Field(default=None, gt=0)


class UpdateProjectSettingsRequest(BaseModel):
    # Unset fields are left as they were — see update_project_settings's merge.
    auto_approve_agent: bool | None = None
    require_prod_approval: bool | None = None
    # A client sending `null` explicitly clears a quota back to unlimited —
    # unlike the two bool settings above, `None` here IS a meaningful,
    # settable value, not just "not provided". settings_updates() below
    # special-cases this model's three quota fields for that reason.
    quota_ai_tokens_per_day: int | None = Field(default=None, gt=0)
    quota_storage_bytes: int | None = Field(default=None, gt=0)
    quota_training_minutes_per_day: int | None = Field(default=None, gt=0)


class SettingsHistoryEntry(BaseModel):
    """FR-16.3: one project.settings_changed audit row, newest first."""

    changed_at: datetime
    changed_by: uuid.UUID | None
    changed_by_name: str | None
    changes: dict[str, bool | int | None]


QUOTA_SETTING_FIELDS = {
    "quota_ai_tokens_per_day",
    "quota_storage_bytes",
    "quota_training_minutes_per_day",
}


def settings_updates(body: UpdateProjectSettingsRequest) -> dict[str, bool | int | None]:
    """Which settings a partial-update request actually asked to change.
    Fields the client never sent are dropped by `exclude_unset`. For the two
    bool toggles, `None` is only the "not provided" sentinel (never a
    settable value) and is dropped too. For the three quota fields, `None`
    IS a settable value — it means "clear this quota back to unlimited" —
    so an explicit null there is kept, not dropped."""
    sent = body.model_dump(exclude_unset=True)
    return {k: v for k, v in sent.items() if v is not None or k in QUOTA_SETTING_FIELDS}


class DeleteProjectRequest(BaseModel):
    # FR-1.4: deletion requires typing the project name to confirm.
    confirm_name: str


class ProjectResponse(BaseModel):
    id: uuid.UUID
    name: str
    slug: str
    description: str | None
    role: Role
    archived_at: datetime | None
    created_at: datetime
    settings: ProjectSettings


class MemberResponse(BaseModel):
    user_id: uuid.UUID
    email: str
    name: str
    role: Role


class UpdateMemberRequest(BaseModel):
    role: Role


class CreateInvitationRequest(BaseModel):
    email: EmailStr
    role: Role = Role.editor


class InvitationResponse(BaseModel):
    id: uuid.UUID
    email: str
    role: Role
    expires_at: datetime
    # Returned once at creation so the inviter can share the link;
    # email delivery is wired in a later work package.
    token: str | None = None


class AcceptInvitationResponse(BaseModel):
    project_id: uuid.UUID
    role: Role


class CreateApiKeyRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class QuotaUsage(BaseModel):
    """One quota dimension's usage (NFR-7). `quota: None` means unlimited."""

    used: float
    quota: int | None


class UsageSummaryResponse(BaseModel):
    """Today's usage against each configured quota, for the project usage UI."""

    ai_tokens_per_day: QuotaUsage
    storage_bytes: QuotaUsage
    training_minutes_per_day: QuotaUsage


class ApiKeyResponse(BaseModel):
    id: uuid.UUID
    name: str
    created_at: datetime
    last_used_at: datetime | None
    revoked_at: datetime | None
    # Returned once, at creation only — never recoverable after (only the
    # hash is stored), same convention as InvitationResponse.token.
    key: str | None = None
