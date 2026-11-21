"""Cross-split leakage check (R4.4, FR-3.4).

Runs when a user creates a split spec, not at ingest: at ingest there are
no splits to straddle yet. `profile_tabular` already reports *that* a
dataset has duplicate rows; this answers the question that actually costs
the user something — whether those duplicates end up on both sides of the
train/holdout boundary, which silently inflates every validation and test
metric the UI shows.

A job rather than part of `create_splits` because it has to read the
dataset file. `create_splits` is a request-path call that returns a new
version immediately; downloading and hashing a multi-gigabyte CSV there
would hold an HTTP request open for minutes. The finding is appended to the
new version's analysis instead, where the existing severity chips and the
AI dataset report both pick it up with no further wiring.

**Tabular only today.** The check buckets content key `i` with
`split_for_index(i, ...)`, so it needs the caller's key order to be the
trainer's index order. For a CSV that is free — both sides are one
`pd.read_csv` in file order. For an image zip it is not: the trainer sees
`sorted(class_dir)` then `sorted(file)` over a *re-extracted* tree
(`executor._fetch_dataset_images` flattens `<anything>/<class>/<file>` to
`<class>/<file>`, so same-named files in one class silently overwrite each
other), and reporting leaks against a different order would name the wrong
rows — worse than reporting nothing. That ordering contract is written down
here so the image half does not have to re-derive it.
"""

import tempfile
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.datasets import profilers
from studio_api.datasets.ingest import _sessions
from studio_api.datasets.splits import (
    STRATEGY_HASH,
    assign_splits,
    cross_split_leakage,
    leakage_severity,
)
from studio_api.jobs.runtime import JobContext, job_handler
from studio_api.models import Dataset, DatasetAnalysis, DatasetVersion, Modality
from studio_api.storage import service as storage

FINDING_KIND = "cross_split_leakage"


@job_handler("analysis.split_leakage")
async def check_split_leakage(ctx: JobContext) -> None:
    version_id = uuid.UUID(str(ctx.args["dataset_version_id"]))
    engine, sessions = _sessions()
    try:
        async with sessions() as session:
            version = await session.get(DatasetVersion, version_id)
            if version is None or not version.splits:
                return  # version deleted, or its split spec went away
            dataset = await session.get(Dataset, version.dataset_id)
            modality = dataset.modality if dataset is not None else None
            prefix = version.storage_prefix
            spec = dict(version.splits)

        if modality != Modality.tabular:
            return
        fractions = spec.get("fractions") or {}
        if not fractions:
            return
        seed = int(spec.get("seed", 0))
        strategy = str(spec.get("strategy") or STRATEGY_HASH)
        spec_label = spec.get("label_column")

        await ctx.report_progress(0.2)
        keys = await storage.list_keys("datasets", prefix)
        csv_keys = [k for k in keys if k.endswith(".csv")]
        if not csv_keys:
            return
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "data.csv"
            await storage.download_to("datasets", csv_keys[0], str(local))
            await ctx.report_progress(0.6)
            content_keys, labels, meta = profilers.tabular_content_keys(
                local, str(spec_label) if spec_label else None
            )

        finding = _build_finding(content_keys, meta, seed, fractions, strategy, labels)
        await ctx.report_progress(0.9)
        async with sessions() as session:
            await _record(session, version_id, ctx.job_id, finding)
    finally:
        await engine.dispose()


def _build_finding(
    content_keys: list[str],
    meta: dict[str, Any],
    seed: int,
    fractions: dict[str, float],
    strategy: str = STRATEGY_HASH,
    labels: list[str] | None = None,
) -> dict[str, Any] | None:
    """The one finding this check produces, or None when it has nothing to say."""
    if not content_keys:
        # Every column was a label or an identifier, so there is no content
        # to compare. Said out loud rather than passed over in silence: the
        # user would otherwise read the absence as "no leakage".
        return profilers.finding(
            FINDING_KIND,
            "info",
            "Could not check for rows shared across splits — every column is the "
            "label or a per-row identifier, leaving no content to compare.",
            columns_excluded=meta.get("columns_excluded", []),
        )
    # Against the version's *own* strategy: a stratified version's rows are
    # bucketed by label group, and checking those against hashed buckets
    # would report leaks for rows that were never split that way.
    try:
        assignment = assign_splits(len(content_keys), seed, fractions, strategy, labels)
    except ValueError as exc:
        return profilers.finding(
            FINDING_KIND,
            "info",
            f"Could not check for rows shared across splits: {exc}.",
            strategy=strategy,
        )
    report = cross_split_leakage(content_keys, seed, fractions, assignment=assignment)
    if report is None:
        return None  # no duplicate rows at all; nothing to report
    report["columns_used"] = meta.get("columns_used", [])
    report["columns_excluded"] = meta.get("columns_excluded", [])
    report["strategy"] = strategy
    leaked = int(report["leaked_rows"])
    if leaked:
        by_split = ", ".join(f"{count} in {name}" for name, count in report["by_split"].items())
        message = (
            f"{leaked} holdout rows are duplicates of rows in "
            f"'{report['train_split']}' ({by_split}) — validation and test metrics "
            "will read higher than the model earns. Deduplicate before training."
        )
    elif report["spanning_groups"]:
        message = (
            f"{report['spanning_groups']} groups of duplicate rows are split across "
            "holdout sets. No training rows are involved, so metrics are not inflated."
        )
    else:
        message = (
            f"{report['duplicate_groups']} groups of duplicate rows all stay within a "
            "single split, so no split sees a copy of another's rows."
        )
    return profilers.finding(FINDING_KIND, leakage_severity(report), message, **report)


async def _record(
    session: AsyncSession,
    version_id: uuid.UUID,
    job_id: uuid.UUID,
    finding: dict[str, Any] | None,
) -> None:
    """Append the finding to the version's analysis, replacing any earlier one.

    Replacing rather than appending is what makes this job idempotent: jobs
    run at least once (NFR-3), so a redelivery must not leave the user
    reading the same leakage warning twice."""
    analysis = await session.scalar(
        select(DatasetAnalysis).where(DatasetAnalysis.dataset_version_id == version_id)
    )
    if analysis is None:
        if finding is None:
            return
        session.add(
            DatasetAnalysis(
                dataset_version_id=version_id,
                job_id=job_id,
                summary={},
                findings=[finding],
            )
        )
        await session.commit()
        return
    kept = [f for f in (analysis.findings or []) if f.get("kind") != FINDING_KIND]
    # Reassigned, not mutated in place: `findings` is a JSONB column and
    # SQLAlchemy only notices a changed list if the attribute itself is set.
    analysis.findings = [*kept, finding] if finding else kept
    session.add(analysis)
    await session.commit()
