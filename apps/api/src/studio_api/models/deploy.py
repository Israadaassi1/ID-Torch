import enum
import uuid
from typing import Any

from sqlalchemy import DateTime, Enum, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from studio_api.db import Base
from studio_api.ids import uuid7
from studio_api.models.user import TimestampMixin


class DeployStatus(enum.StrEnum):
    building = "building"
    deploying = "deploying"
    healthy = "healthy"
    degraded = "degraded"
    stopped = "stopped"
    failed = "failed"


class BuildStatus(enum.StrEnum):
    queued = "queued"
    building = "building"
    testing = "testing"
    ready = "ready"
    failed = "failed"


class DeployTarget(enum.StrEnum):
    managed_cpu = "managed_cpu"
    download_bundle = "download_bundle"


deploy_status_enum = Enum(
    DeployStatus, name="deploy_status", values_callable=lambda e: [m.value for m in e]
)
build_status_enum = Enum(
    BuildStatus, name="build_status", values_callable=lambda e: [m.value for m in e]
)
deploy_target_enum = Enum(
    DeployTarget, name="deploy_target", values_callable=lambda e: [m.value for m in e]
)


class Deployment(TimestampMixin, Base):
    """A managed inference endpoint (FR-13).

    Serving seam: v1 serves predictions in-process from the exported
    TorchScript artifact (docs/02-architecture.md ADR-7 lists per-endpoint
    containers as the scale target; the build/serve interface is identical).
    """

    __tablename__ = "deployments"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid7)
    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    registry_version_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("registry_versions.id", ondelete="RESTRICT")
    )
    slug: Mapped[str] = mapped_column(String(80), unique=True)
    target: Mapped[DeployTarget] = mapped_column(
        deploy_target_enum, default=DeployTarget.managed_cpu
    )
    status: Mapped[DeployStatus] = mapped_column(
        deploy_status_enum, default=DeployStatus.building
    )
    config: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    # Blue/green: the build currently receiving traffic, and the prior one.
    active_build_id: Mapped[uuid.UUID | None] = mapped_column()
    previous_build_id: Mapped[uuid.UUID | None] = mapped_column()
    # R3.5: a cap on this endpoint's own serving traffic, independent of the
    # platform-wide rate limiter (ratelimit/middleware.py), which buckets by
    # caller identity (IP/user) rather than by deployment — so without this,
    # nothing bounds the *total* load one deployment's backing resources
    # take regardless of how many distinct callers or keys hit it. None
    # means no deployment-specific cap (platform defaults still apply).
    rate_limit_per_minute: Mapped[int | None] = mapped_column(Integer)

    @property
    def sampling_rate(self) -> float:
        """R6.4: what fraction of this endpoint's (non-error) predictions
        get logged — stored in `config` rather than its own column, since
        it's the first thing that column (declared but never read or
        written until now) is actually used for."""
        return float((self.config or {}).get("sampling_rate", 1.0))


class DeploymentBuild(TimestampMixin, Base):
    __tablename__ = "deployment_builds"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid7)
    deployment_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("deployments.id", ondelete="CASCADE"), index=True
    )
    registry_version_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("registry_versions.id", ondelete="RESTRICT")
    )
    status: Mapped[BuildStatus] = mapped_column(build_status_enum, default=BuildStatus.queued)
    torchscript_key: Mapped[str | None] = mapped_column(String(600))
    onnx_key: Mapped[str | None] = mapped_column(String(600))
    bundle_key: Mapped[str | None] = mapped_column(String(600))
    # R3.3: the TorchServe model archive for this build.
    mar_key: Mapped[str | None] = mapped_column(String(600))
    signature: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    smoke_report: Mapped[dict[str, Any] | None] = mapped_column(JSONB)  # parity, latency
    error: Mapped[str | None] = mapped_column(String(2000))


class EndpointKey(TimestampMixin, Base):
    __tablename__ = "endpoint_keys"
    __table_args__ = (UniqueConstraint("key_hash", name="uq_endpoint_keys_hash"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid7)
    deployment_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("deployments.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(120))
    key_hash: Mapped[str] = mapped_column(String(64))
    revoked_at: Mapped[Any | None] = mapped_column(DateTime(timezone=True))
