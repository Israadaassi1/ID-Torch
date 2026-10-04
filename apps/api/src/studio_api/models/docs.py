import enum
import uuid

from sqlalchemy import Enum, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from studio_api.db import Base
from studio_api.ids import uuid7
from studio_api.models.user import TimestampMixin


class DocKind(enum.StrEnum):
    readme = "readme"
    model_card = "model_card"
    experiment_report = "experiment_report"
    deploy_guide = "deploy_guide"
    api_reference = "api_reference"
    architecture_diagram = "architecture_diagram"


doc_kind_enum = Enum(DocKind, name="doc_kind", values_callable=lambda e: [m.value for m in e])


class Document(TimestampMixin, Base):
    """AI-generated project documentation (FR-15). Regenerable + versioned."""

    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid7)
    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    kind: Mapped[DocKind] = mapped_column(doc_kind_enum)
    target_id: Mapped[uuid.UUID | None] = mapped_column()  # model/run this doc is about
    title: Mapped[str] = mapped_column(String(200))
    content_md: Mapped[str] = mapped_column(Text)
    version: Mapped[int] = mapped_column(Integer, default=1)
    # R6.6: H2 section headings a user pinned so regeneration can't clobber
    # them. Carried forward to each new version by generate_document().
    pinned_sections: Mapped[list[str]] = mapped_column(JSONB, default=list)
