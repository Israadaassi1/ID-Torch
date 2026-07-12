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
