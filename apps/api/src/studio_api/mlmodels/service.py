"""Model authoring flows (FR-5.4): tri-modal edits over the canonical IR.

Every edit path — template, code save, IR save — produces a new
append-only ModelVersion with a content-addressed code snapshot and
(when the model is inside the IR) a shape report.
"""

import hashlib
import json
import uuid

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from studio_ir import (
    CostReport,
    IrValidationError,
    ModelIR,
    ShapeError,
    build_cost_report,
    build_shape_report,
    parse_model_code,
    render_model_code,
)
from studio_ir.shapes import ShapeReport

from studio_api.errors import ApiError
from studio_api.events.service import emit
from studio_api.mlmodels.templates import build_template
from studio_api.models import ActorType, MlModel, ModelTask, ModelVersion, VersionAuthor
from studio_api.storage import service as storage

MAX_FILE_BYTES = 512 * 1024
MAX_FILES = 50


async def _store_snapshot(project_id: uuid.UUID, files: dict[str, str]) -> str:
    canonical = json.dumps(files, sort_keys=True).encode()
    digest = hashlib.sha256(canonical).hexdigest()
    key = f"{project_id}/{digest}.json"
    await storage.put_json("code", key, files)
    return key


async def load_snapshot(key: str) -> dict[str, str]:
    import asyncio

    def _get() -> dict[str, str]:
        body = storage.s3().get_object(Bucket="code", Key=key)["Body"].read()
        loaded = json.loads(body)
        assert isinstance(loaded, dict)
        return loaded

    return await asyncio.to_thread(_get)


async def _next_version(session: AsyncSession, model_id: uuid.UUID) -> int:
    current = await session.scalar(
        select(func.max(ModelVersion.version)).where(ModelVersion.ml_model_id == model_id)
    )
    return (current or 0) + 1


def _report_for(ir: ModelIR) -> dict[str, object]:
    try:
        return build_shape_report(ir).model_dump()
    except (ShapeError, IrValidationError) as exc:
        raise ApiError("validation.failed", str(exc), 422) from exc


def _render_for(ir: ModelIR) -> str:
    """Codegen refuses an IR carrying an opaque custom-module node (R4.6):
    it records such a layer's name but never its body, so there is nothing
    to render. That is a request problem, not a server fault, so it has to
    arrive as a 422 like every other IR validation failure."""
    try:
        return render_model_code(ir)
    except IrValidationError as exc:
        raise ApiError("validation.failed", str(exc), 422) from exc


async def create_model(
    session: AsyncSession,
    project_id: uuid.UUID,
    actor_id: uuid.UUID,
    name: str,
    task: ModelTask,
    template: str | None,
    template_params: dict[str, int | list[int]] | None,
) -> tuple[MlModel, ModelVersion]:
    model = MlModel(project_id=project_id, name=name.strip(), task=task)
    session.add(model)
    await session.flush()

    ir = build_template(template or _default_template(task), task, template_params)
    report = _report_for(ir)
    code = _render_for(ir)
    snapshot_key = await _store_snapshot(project_id, {"model.py": code})

    version = ModelVersion(
        ml_model_id=model.id,
        version=1,
        ir=ir.model_dump(),
        code_snapshot_key=snapshot_key,
        entrypoint=f"model.py:{ir.name}",
        shape_report=report,
        created_by=VersionAuthor.user,
    )
    session.add(version)
    await session.commit()
    await session.refresh(model)
    await session.refresh(version)
    await emit(
        session,
        event="model.created",
        project_id=project_id,
        payload={"model_id": str(model.id), "name": model.name, "task": task.value},
        actor_type=ActorType.user,
        actor_id=actor_id,
    )
    return model, version


def _default_template(task: ModelTask) -> str:
    if task in (ModelTask.tabular_classification, ModelTask.tabular_regression):
        return "tabular_mlp"
    if task == ModelTask.text_classification:
        return "text_classification_transformer"
    if task == ModelTask.seq2seq:
        return "seq2seq_transformer"
    if task == ModelTask.segmentation:
        return "segmentation_fcn"
    if task == ModelTask.object_detection:
        return "object_detection_grid"
    return "image_classification_cnn"


async def save_code(
    session: AsyncSession,
    model: MlModel,
    project_id: uuid.UUID,
    actor_id: uuid.UUID,
    files: dict[str, str],
    author: VersionAuthor = VersionAuthor.user,
) -> ModelVersion:
    """Code edit → parse to IR when possible → new version (FR-5.4)."""
    _validate_files(files)
    model_source = files.get("model.py")
    if model_source is None:
        raise ApiError("validation.failed", "A model.py file is required.", 422)

    ir = parse_model_code(model_source)
    report = None
    entrypoint = "model.py:Model"
    if ir is not None:
        try:
            report = build_shape_report(ir).model_dump()
        except (ShapeError, IrValidationError):
            # Parsable but not shape-consistent: keep the code, mark custom.
            ir = None
        else:
            entrypoint = f"model.py:{ir.name}"

    snapshot_key = await _store_snapshot(project_id, files)
    latest = await _next_version(session, model.id)
    version = ModelVersion(
        ml_model_id=model.id,
        version=latest,
        ir=ir.model_dump() if ir is not None else None,
        code_snapshot_key=snapshot_key,
        entrypoint=entrypoint,
        shape_report=report,
        created_by=author,
        parent_version=latest - 1 if latest > 1 else None,
    )
    session.add(version)
    await session.commit()
    await session.refresh(version)
    await _emit_version(session, project_id, model, version, actor_id)
    await _refresh_architecture_diagram_if_present(session, project_id, actor_id)
    return version


async def save_ir(
    session: AsyncSession,
    model: MlModel,
    project_id: uuid.UUID,
    actor_id: uuid.UUID,
    ir_payload: dict[str, object],
    author: VersionAuthor = VersionAuthor.user,
) -> ModelVersion:
    """Visual-builder edit → validate → codegen → new version (FR-5.4)."""
    try:
        ir = ModelIR.model_validate(ir_payload)
        ir.validate_structure()
    except (ValueError, IrValidationError) as exc:
        raise ApiError("validation.failed", str(exc), 422) from exc
    report = _report_for(ir)
    code = _render_for(ir)

    snapshot_key = await _store_snapshot(project_id, {"model.py": code})
    latest = await _next_version(session, model.id)
    version = ModelVersion(
        ml_model_id=model.id,
        version=latest,
        ir=ir.model_dump(),
        code_snapshot_key=snapshot_key,
        entrypoint=f"model.py:{ir.name}",
        shape_report=report,
        created_by=author,
        parent_version=latest - 1 if latest > 1 else None,
    )
    session.add(version)
    await session.commit()
    await session.refresh(version)
    await _emit_version(session, project_id, model, version, actor_id)
    await _refresh_architecture_diagram_if_present(session, project_id, actor_id)
    return version


def get_cost_estimate(version: ModelVersion, batch: int, optimizer: str) -> CostReport:
    """FLOP + memory estimate for an already-saved version (R4.6, FR-5.5):
    reuses the shape report computed at save time instead of re-inferring
    shapes on every request."""
    if version.ir is None:
        raise ApiError(
            "validation.failed", "This version has no IR; cost estimation needs one.", 422
        )
    ir = ModelIR.model_validate(version.ir)
    shape_report = (
        ShapeReport.model_validate(version.shape_report) if version.shape_report else None
    )
    try:
        return build_cost_report(ir, shape_report, batch=batch, optimizer=optimizer)
    except IrValidationError as exc:
        # An IR with an opaque custom-module node can be drawn but not
        # costed: the estimate would read as the model's own totals while
        # omitting whatever that block does. Same 422 as a version with no
        # IR at all, just a more specific reason.
        raise ApiError("validation.failed", str(exc), 422) from exc


async def _refresh_architecture_diagram_if_present(
    session: AsyncSession, project_id: uuid.UUID, actor_id: uuid.UUID
) -> None:
    """R6.5: event-triggered regeneration — keeps an existing project-wide
    architecture diagram in sync with model edits, without ever creating
    one a user never asked for in the first place. Deliberately scoped to
    this one doc kind: it's the only one both deterministic (free, no AI
    quota — see docs/architecture_diagram.py's own docstring) and genuinely
    invalidated by a model-version save. The LLM-authored kinds (readme/
    model_card/experiment_report/deploy_guide) would need an explicit
    opt-in before auto-regenerating on every edit, since each regeneration
    is a real AI call against the project's quota — a separate decision,
    not bundled into this slice."""
    from studio_api.docs.service import generate_document
    from studio_api.models import DocKind, Document

    existing = await session.scalar(
        select(Document.id)
        .where(Document.project_id == project_id, Document.kind == DocKind.architecture_diagram)
        .limit(1)
    )
    if existing is not None:
        await generate_document(session, project_id, DocKind.architecture_diagram, actor_id)


async def generate_project_version(
    session: AsyncSession,
    model: MlModel,
    project_id: uuid.UUID,
    actor_id: uuid.UUID,
    dataset_version_id: uuid.UUID,
    instruction: str,
) -> tuple[ModelVersion, str, list[str]]:
    """Full-project codegen (FR-6.1, FR-6.2): dataset.py/train.py/evaluate.py/
    config.yaml/requirements.txt/Dockerfile/README.md/tests generated around
    the model's existing model.py, conditioned on the real dataset schema and
    detected hardware, gated by a real lint+test sandbox run before anything
    is saved. Shared by the agent's generate_code tool and the direct REST
    endpoint — one orchestration, two entry points, so they can't drift.

    Returns (new_version, generation_summary, generated_file_paths) — the
    summary is the LLM's own 1-2 sentences on what it generated and why,
    kept separate from the version record itself so callers that want it
    (the agent's chat reply) can show it without every caller having to."""
    from studio_api import quotas
    from studio_api.agent import llm_client
    from studio_api.hardware import detect_hardware
    from studio_api.mlmodels.codegen import generate_project, lint_and_test
    from studio_api.models import Dataset, DatasetVersion, Modality, VersionStatus

    latest = await session.scalar(
        select(ModelVersion)
        .where(ModelVersion.ml_model_id == model.id)
        .order_by(ModelVersion.version.desc())
        .limit(1)
    )
    if latest is None:
        raise ApiError("resource.conflict", "Model has no versions yet.", 409)

    # Ownership first: another project's id must answer like a made-up one.
    dataset_version = await session.get(DatasetVersion, dataset_version_id)
    dataset = (
        None
        if dataset_version is None
        else await session.get(Dataset, dataset_version.dataset_id)
    )
    if dataset_version is None or dataset is None or dataset.project_id != project_id:
        raise ApiError("resource.not_found", "Dataset version not found.", 404)
    if dataset_version.status != VersionStatus.ready:
        raise ApiError("resource.conflict", "Dataset version is not ready.", 409)
    supported = (Modality.tabular, Modality.image, Modality.text)
    if dataset.modality not in supported:
        label = dataset.modality.value if dataset.modality is not None else "unknown"
        raise ApiError(
            "validation.failed",
            f"Project generation supports tabular, image, and text datasets (got {label}).",
            422,
        )

    files = await load_snapshot(latest.code_snapshot_key)
    model_code = files.get("model.py")
    if model_code is None:
        raise ApiError(
            "validation.failed", "Model version has no model.py to build a project around.", 422
        )

    if model.task == ModelTask.seq2seq:  # the generated trainer would score classes
        raise ApiError(
            "validation.failed", "Project generation is not available for seq2seq models yet.", 422
        )
    await quotas.check_ai_quota(session, project_id)
    generated, usage = await generate_project(
        model_name=model.name,
        ir=latest.ir,
        shape_report=latest.shape_report,
        dataset_schema=dataset_version.schema_info or {},
        num_samples=dataset_version.num_samples,
        hardware=detect_hardware(),
        instruction=instruction,
    )
    await llm_client.record_usage(session, usage, "codegen", project_id=project_id)

    generated_files = {f.path: f.content for f in generated.files}
    gate = await lint_and_test(model_code, generated_files)
    if not gate.passed:
        raise ApiError(
            "sandbox.failed",
            "Generated project failed the lint/test sandbox gate — nothing was saved.",
            502,
            {"lint_output": gate.lint_output, "test_output": gate.test_output},
        )

    new_version = await save_code(
        session, model, project_id, actor_id,
        {"model.py": model_code, **generated_files},
        author=VersionAuthor.agent,
    )
    return new_version, generated.summary, sorted(generated_files)


def _validate_files(files: dict[str, str]) -> None:
    if not files or len(files) > MAX_FILES:
        raise ApiError("validation.failed", f"Between 1 and {MAX_FILES} files required.", 422)
    for path, content in files.items():
        clean = path.replace("\\", "/")
        if clean.startswith("/") or ".." in clean.split("/"):
            raise ApiError("validation.failed", f"Unsafe file path {path!r}.", 422)
        if len(content.encode()) > MAX_FILE_BYTES:
            raise ApiError("validation.failed", f"File {path!r} exceeds 512 KiB.", 422)


async def _emit_version(
    session: AsyncSession,
    project_id: uuid.UUID,
    model: MlModel,
    version: ModelVersion,
    actor_id: uuid.UUID,
) -> None:
    await emit(
        session,
        event="model.version_created",
        project_id=project_id,
        payload={
            "model_id": str(model.id),
            "model_version_id": str(version.id),
            "version": version.version,
            "has_ir": version.ir is not None,
        },
        actor_type=ActorType.user,
        actor_id=actor_id,
    )


async def propose_code_edit(
    session: AsyncSession,
    model: MlModel,
    project_id: uuid.UUID,
    path: str,
    start_line: int,
    end_line: int,
    instruction: str,
) -> tuple[str, str, str]:
    """Propose a replacement for one line range of a model's file (R4.9, FR-5.3).

    Returns (original_selection, replacement, explanation) and writes nothing:
    the caller hands all three to the browser for a diff preview, and the user
    applies it through `save_code` if they accept. Returning the original text
    alongside the proposal is what lets the client notice the file moved on
    under it — the alternative, trusting the line numbers alone, would splice
    a proposal into whatever happens to be on those lines now.
    """
    from studio_api import quotas
    from studio_api.agent import llm_client
    from studio_api.mlmodels.code_edit import (
        MAX_INSTRUCTION_CHARS,
        MAX_SELECTION_LINES,
        MAX_SOURCE_CHARS,
        propose_edit,
        selection_text,
    )

    instruction = instruction.strip()
    if not instruction:
        raise ApiError("validation.failed", "An instruction is required.", 422)
    if len(instruction) > MAX_INSTRUCTION_CHARS:
        raise ApiError(
            "validation.failed",
            f"Instruction is too long ({len(instruction)} chars, max {MAX_INSTRUCTION_CHARS}).",
            422,
        )

    latest = await session.scalar(
        select(ModelVersion)
        .where(ModelVersion.ml_model_id == model.id)
        .order_by(ModelVersion.version.desc())
        .limit(1)
    )
    if latest is None:
        raise ApiError("resource.conflict", "Model has no versions yet.", 409)

    files = await load_snapshot(latest.code_snapshot_key)
    source = files.get(path)
    if source is None:
        raise ApiError("resource.not_found", f"{path!r} is not in this model's code.", 404)
    if len(source) > MAX_SOURCE_CHARS:
        raise ApiError(
            "validation.failed",
            f"{path!r} is too large to edit this way "
            f"({len(source)} chars, max {MAX_SOURCE_CHARS}).",
            422,
        )

    # Validated here rather than trusted from the client: the editor's line
    # numbers come from a buffer that may be ahead of the saved version, and an
    # out-of-range selection would otherwise silently become an empty one —
    # which the model would dutifully "replace", inserting code at a surprise
    # location.
    total_lines = len(source.splitlines())
    if start_line < 1 or end_line < start_line or end_line > total_lines:
        raise ApiError(
            "validation.failed",
            f"Selection {start_line}-{end_line} is outside {path!r} (1-{total_lines}).",
            422,
        )
    if end_line - start_line + 1 > MAX_SELECTION_LINES:
        raise ApiError(
            "validation.failed",
            f"Selection is too large ({end_line - start_line + 1} lines, "
            f"max {MAX_SELECTION_LINES}).",
            422,
        )

    await quotas.check_ai_quota(session, project_id)
    proposal, usage = await propose_edit(
        source=source,
        path=path,
        start_line=start_line,
        end_line=end_line,
        instruction=instruction,
        ir=latest.ir,
    )
    await llm_client.record_usage(session, usage, "code_edit", project_id=project_id)
    original = selection_text(source, start_line, end_line)
    return original, proposal.replacement, proposal.explanation
