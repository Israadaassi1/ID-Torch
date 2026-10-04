from sqlalchemy import String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from studio_api.db import Base
from studio_api.models.user import TimestampMixin


class LayerExplainer(TimestampMixin, Base):
    """A persisted AI-generated layer explainer (R7.8) for a PyTorch `nn`
    layer type outside the curated Appendix A set. Curated explainers live in
    code (`studio_api.learning.explainers._CURATED`) and are never stored
    here, so every row is implicitly `source: "ai"`. Keyed by `layer_type`
    directly (not project-scoped): the explanation of `nn.Foo` doesn't vary
    by project, so one generation is reused everywhere instead of being
    regenerated, and lost, per project per restart."""

    __tablename__ = "layer_explainers"

    layer_type: Mapped[str] = mapped_column(String(80), primary_key=True)
    purpose: Mapped[str] = mapped_column(Text)
    operation: Mapped[str] = mapped_column(Text)
    operation_latex: Mapped[str | None] = mapped_column(Text)
    computational_cost: Mapped[str] = mapped_column(Text)
    alternatives: Mapped[list[str]] = mapped_column(JSONB, default=list)
    best_practices: Mapped[list[str]] = mapped_column(JSONB, default=list)
