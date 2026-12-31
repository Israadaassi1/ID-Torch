"""A project API key (FR-1.5) works on its own project and nowhere else.

One user owns projects A and B and holds a key for A. Every authenticated route
with a path parameter is called with B's objects; a route added without a row
here fails test_every_by_id_route_is_listed."""

import re
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.routing import iter_route_contexts
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

import studio_api
from helpers import add_member, make_project, make_user
from studio_api.agent import orchestrator
from studio_api.apikeys import service as apikeys_service
from studio_api.auth.deps import _SIGNED_IN_ONLY, get_current_user
from studio_api.jobs.tasks import execute_job
from studio_api.main import create_app
from studio_api.models import (
    Alert,
    AlertSeverity,
    Comment,
    CommentTarget,
    Conversation,
    Dataset,
    DatasetAnalysis,
    DatasetVersion,
    Deployment,
    DeploymentBuild,
    Diagnosis,
    DocKind,
    Document,
    EndpointKey,
    HpoStudy,
    Job,
    MlModel,
    ModelVersion,
    Plan,
    PlanStatus,
    PlanStep,
    Project,
    RegistryModel,
    RegistryVersion,
    Run,
    UploadSession,
    VersionStatus,
)
from studio_api.projects.scope import limit_to_project

PREFIX = "/api/v1"
NOWHERE = str(uuid.uuid4())


@pytest.fixture(autouse=True)
def _no_job_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    """Celery is eager in tests; only authorization matters here."""
    monkeypatch.setattr(execute_job, "apply_async", lambda **_: SimpleNamespace(id="stub"))


async def _add(session: AsyncSession, row: Any) -> Any:
    session.add(row)
    await session.commit()
    await session.refresh(row)
    return row


async def _objects(session: AsyncSession, project_id: uuid.UUID, user_id: uuid.UUID) -> Any:
    """One of everything a route can address, as bare rows."""
    tag = uuid.uuid4().hex[:10]
    ds = await _add(session, Dataset(project_id=project_id, name="d"))
    dsv = await _add(
        session,
        DatasetVersion(
            dataset_id=ds.id, version=1, storage_prefix="p", status=VersionStatus.ready
        ),
    )
    upload = await _add(
        session,
        UploadSession(
            dataset_id=ds.id,
            user_id=user_id,
            filename="d.csv",
            content_type="text/csv",
            total_bytes=1,
            part_size=1,
            object_key="k",
            multipart_upload_id="m",
            expires_at=datetime.now(UTC) + timedelta(hours=1),
        ),
    )
    await _add(session, DatasetAnalysis(dataset_version_id=dsv.id))
    model = await _add(session, MlModel(project_id=project_id, name="m"))
    mv = await _add(
        session, ModelVersion(ml_model_id=model.id, version=1, code_snapshot_key="x/y.json")
    )
    run = await _add(
        session,
        Run(
            project_id=project_id,
            ml_model_id=model.id,
            model_version_id=mv.id,
            dataset_version_id=dsv.id,
            name="r",
        ),
    )
    entry = await _add(session, RegistryModel(project_id=project_id, name=f"m-{tag}"))
    rv = await _add(
        session,
        RegistryVersion(
            registry_model_id=entry.id, version=1, model_version_id=mv.id, checkpoint_key="c"
        ),
    )
    await _add(
        session,
        Diagnosis(
            run_id=run.id,
            error_class="e",
            root_cause="r",
            explanation_md="x",
            fixes=[{"title": "t", "config_patch": {"lr": 0.1}}],
        ),
    )
    dep = await _add(
        session,
        Deployment(project_id=project_id, registry_version_id=rv.id, slug=f"d-{tag}"),
    )
    build = await _add(
        session,
        DeploymentBuild(
            deployment_id=dep.id,
            registry_version_id=rv.id,
            torchscript_key="t",
            onnx_key="o",
            mar_key="m",
        ),
    )
    endpoint_key = await _add(
        session, EndpointKey(deployment_id=dep.id, name="k", key_hash=uuid.uuid4().hex)
    )
    alert = await _add(
        session,
        Alert(
            project_id=project_id,
            deployment_id=dep.id,
            severity=AlertSeverity.warning,
            title="t",
            body_md="b",
        ),
    )
    study = await _add(
        session,
        HpoStudy(
            project_id=project_id,
            dataset_version_id=dsv.id,
            name="s",
            objective={"direction": "maximize"},
            search_space={},
        ),
    )
    conv = await _add(session, Conversation(project_id=project_id))
    plan = await _add(
        session,
        Plan(
            project_id=project_id,
            conversation_id=conv.id,
            title="p",
            status=PlanStatus.awaiting_approval,
        ),
    )
    step = await _add(
        session,
        PlanStep(plan_id=plan.id, ordinal=1, title="s", tool_name="t", tool_use_id="u"),
    )
    comment = await _add(
        session,
        Comment(
            project_id=project_id, target_type=CommentTarget.run, target_id=run.id, body_md="c"
        ),
    )
    doc = await _add(
        session,
        Document(project_id=project_id, kind=DocKind.readme, title="t", content_md="## H\n\nx"),
    )
    job = await _add(
        session,
        Job(project_id=project_id, created_by=user_id, kind="analysis.t_ok", queue="analysis"),
    )
    return {
        "project": project_id,
        "dataset": ds.id,
        "dsv": dsv.id,
        "upload": upload.id,
        "model": model.id,
        "mv": mv.id,
        "run": run.id,
        "registry": entry.id,
        "rv": rv.id,
        "dep": dep.id,
        "build": build.id,
        "ekey": endpoint_key.id,
        "alert": alert.id,
        "study": study.id,
        "conv": conv.id,
        "plan": plan.id,
        "step": step.id,
        "comment": comment.id,
        "doc": doc.id,
        "job": job.id,
    }


async def _world(client: httpx.AsyncClient, session: AsyncSession) -> Any:
    user = await make_user(client, "both")
    uid = uuid.UUID(user["id"])
    a = uuid.UUID(await make_project(client, user, "A"))
    b = uuid.UUID(await make_project(client, user, "B"))
    _key, plain = await apikeys_service.create_api_key(session, uid, a, "k")
    return SimpleNamespace(
        user=user,
        key={"authorization": f"Bearer {plain}"},
        a=await _objects(session, a, uid),
        b=await _objects(session, b, uid),
    )


_FILE = {"path": "model.py", "content": "x = 1"}
_EDIT = {"path": "model.py", "start_line": 1, "end_line": 1, "instruction": "x"}

# (method, path with {object} placeholders, a body that passes validation)
BY_ID: list[tuple[str, str, Any]] = [
    # agent
    ("GET", "/conversations/{conv}/messages", None),
    ("POST", "/conversations/{conv}/messages", {"content": "hi"}),
    ("GET", "/conversations/{conv}/plans", None),
    ("GET", "/plans/{plan}", None),
    ("POST", "/plans/{plan}/reject", None),
    ("PATCH", "/plans/{plan}/steps/{step}", {"tool_args": {}}),
    # collab, docs
    ("POST", "/comments/{comment}/resolve", None),
    ("GET", "/documents/{doc}", None),
    ("POST", "/documents/{doc}/pin", {"heading": "H"}),
    # datasets
    ("GET", "/datasets/{dataset}", None),
    ("GET", "/datasets/{dataset}/versions", None),
    (
        "POST",
        "/datasets/{dataset}/upload-sessions",
        {"filename": "d.csv", "total_bytes": 1, "content_type": "text/csv"},
    ),
    ("GET", "/upload-sessions/{upload}/resume", None),
    ("POST", "/upload-sessions/{upload}/complete", {"parts": [{"part_number": 1, "etag": "e"}]}),
    ("GET", "/dataset-versions/{dsv}", None),
    ("GET", "/dataset-versions/{dsv}/viz/chart", None),
    (
        "POST",
        "/dataset-versions/{dsv}/splits",
        {"train": {"fraction": 0.8}, "val": {"fraction": 0.1}, "test": {"fraction": 0.1}},
    ),
    ("GET", "/dataset-versions/{dsv}/analysis", None),
    # deploy
    ("GET", "/deployments/{dep}", None),
    ("GET", "/deployments/{dep}/builds", None),
    ("GET", "/deployments/{dep}/bundle", None),
    ("GET", "/deployments/{dep}/builds/{build}/torchscript", None),
    ("GET", "/deployments/{dep}/builds/{build}/mar", None),
    ("GET", "/deployments/{dep}/builds/{build}/onnx", None),
    ("POST", "/deployments/{dep}/redeploy", {"registry_version_id": "{rv}"}),
    ("POST", "/deployments/{dep}/rollback", None),
    ("POST", "/deployments/{dep}/stop", None),
    ("PATCH", "/deployments/{dep}/rate-limit", {"rate_limit_per_minute": 5}),
    ("PATCH", "/deployments/{dep}/sampling-rate", {"sampling_rate": 0.5}),
    ("GET", "/deployments/{dep}/keys", None),
    # monitor
    ("GET", "/deployments/{dep}/metrics", None),
    ("GET", "/deployments/{dep}/feature-statistics", None),
    ("POST", "/deployments/{dep}/drift-check", None),
    ("POST", "/deployments/{dep}/serving-alert-check", None),
    ("GET", "/deployments/{dep}/drift-reports", None),
    ("POST", "/alerts/{alert}/ack", None),
    # explain
    ("POST", "/registry-versions/{rv}/explain", None),
    ("GET", "/registry-versions/{rv}/explanations", None),
    ("POST", "/registry-versions/{rv}/predict-sample", {"inputs": [1.0]}),
    # hpo
    ("GET", "/hpo-studies/{study}", None),
    ("GET", "/hpo-studies/{study}/trials", None),
    ("POST", "/hpo-studies/{study}/promote", {"model_version_id": NOWHERE}),
    ("POST", "/hpo-studies/{study}/retry", None),
    # jobs
    ("GET", "/jobs/{job}", None),
    ("POST", "/jobs/{job}/cancel", None),
    # mlmodels
    ("GET", "/models/{model}", None),
    ("GET", "/models/{model}/versions", None),
    ("PUT", "/models/{model}/code", {"files": [_FILE]}),
    ("PUT", "/models/{model}/ir", {"ir": {}}),
    ("POST", "/models/{model}/code/edit", _EDIT),
    (
        "POST",
        "/models/{model}/generate-project",
        {"dataset_version_id": "{dsv}", "instruction": "x"},
    ),
    ("GET", "/model-versions/{mv}", None),
    ("GET", "/model-versions/{mv}/files", None),
    ("GET", "/model-versions/{mv}/cost", None),
    # registry
    ("POST", "/registry/{registry}/versions", {"run_id": "{run}"}),
    ("GET", "/registry/{registry}/versions", None),
    ("GET", "/registry-versions/{rv}", None),
    ("POST", "/registry-versions/{rv}/stage", {"stage": "staging"}),
    ("POST", "/registry-versions/{rv}/request-promotion", None),
    ("POST", "/registry-versions/{rv}/reject-promotion", None),
    ("GET", "/registry-versions/{rv}/download", None),
    # runs
    ("GET", "/runs/{run}", None),
    ("POST", "/runs/{run}/reproduce", None),
    ("POST", "/runs/{run}/apply-fix", {}),
    ("POST", "/runs/{run}/stop", None),
    ("POST", "/runs/{run}/pause", None),
    ("POST", "/runs/{run}/resume", None),
    ("GET", "/runs/{run}/metrics", None),
    ("GET", "/runs/{run}/diagnosis", None),
    ("GET", "/runs/{run}/logs", None),
]

# Refused to every API key, whichever project it names (403).
SESSION_ONLY: list[tuple[str, str, Any]] = [
    ("POST", "/projects", {"name": "x"}),
    ("PATCH", "/me", {"name": "x"}),
    ("POST", "/invitations/anything/accept", None),
    ("POST", "/projects/{project}/api-keys", {"name": "x"}),
    ("POST", f"/projects/{{project}}/api-keys/{NOWHERE}/revoke", None),
    ("POST", "/projects/{project}/members", {"email": "a@example.com", "role": "admin"}),
    ("PATCH", f"/projects/{{project}}/members/{NOWHERE}", {"role": "admin"}),
    ("DELETE", f"/projects/{{project}}/members/{NOWHERE}", None),
    ("DELETE", "/projects/{project}", {"confirm_name": "A"}),
    ("POST", "/deployments/{dep}/keys", {"name": "k"}),
    ("POST", "/deployments/{dep}/keys/{ekey}/revoke", None),
    ("POST", "/plans/{plan}/approve", {}),
]

# Every other writing route, by handler. A new one fails
# test_every_writing_route_is_classified until someone decides which list it joins:
# here, or auth/deps.py's signed-in-only list if it mints a credential, invites
# someone, grants lasting access, approves the assistant's actions or can't be undone.
KEY_ALLOWED = {
    "agent.router.create_conversation",
    "agent.router.edit_step",
    "agent.router.reject_plan",
    "agent.router.send_message",
    "collab.router.create_comment",
    "collab.router.resolve_comment",
    "collab.router.summarize_thread",
    "datasets.router.complete_upload",
    "datasets.router.create_dataset",
    "datasets.router.create_splits",
    "datasets.router.start_upload",
    "deploy.router.create_deployment",
    "deploy.router.redeploy",
    "deploy.router.rollback",
    "deploy.router.set_rate_limit",
    "deploy.router.set_sampling_rate",
    "deploy.router.stop_deployment",
    "docs.router.generate_document",
    "docs.router.pin_document_section",
    "experiments.router.compare_runs",
    "experiments.router.nl_search",
    "explain.router.create_explanation",
    "explain.router.predict_sample_endpoint",
    "hpo.router.create_study",
    "hpo.router.promote_study",
    "hpo.router.retry_study",
    "jobs.router.cancel_job",
    "mlmodels.router.create_model",
    "mlmodels.router.generate_project_route",
    "mlmodels.router.propose_code_edit_route",
    "mlmodels.router.save_code",
    "mlmodels.router.save_ir",
    "monitor.router.acknowledge_alert",
    "monitor.router.trigger_drift",
    "monitor.router.trigger_serving_alert_check",
    "projects.router.update_project",
    "projects.router.update_project_settings",
    "registry.router.create_registry_model",
    "registry.router.register_version",
    "registry.router.reject_promotion",
    "registry.router.request_promotion",
    "registry.router.set_stage",
    "runs.router.apply_fix",
    "runs.router.create_run",
    "runs.router.pause_run",
    "runs.router.reproduce_run",
    "runs.router.resume_run",
    "runs.router.stop_run",
}
# Writing routes no user credential reaches.
NO_USER = {
    "auth.router.login",
    "auth.router.logout",
    "auth.router.refresh",
    "auth.router.register",
    "deploy.router.endpoint_predict",
}


def test_routes_do_not_open_their_own_sessions() -> None:
    """The key's limit lives on the request's session (projects/scope.py). A
    session opened by hand is unlimited until limit_to_project is called."""
    source = Path(studio_api.__file__).parent
    opens = {
        path.relative_to(source).as_posix()
        for path in [*source.rglob("router.py"), *source.rglob("deps.py")]
        if re.search(r"async_sessionmaker\(|get_engine\(", path.read_text(encoding="utf-8"))
    }
    assert opens == {"realtime/router.py"}  # it calls limit_to_project


def _shape(path: str) -> str:
    return re.sub(r"\{[^}]*\}", "{}", path)


def _authenticated_routes() -> list[tuple[str, str]]:
    def uses_auth(dependant: Any) -> bool:
        return any(d.call is get_current_user or uses_auth(d) for d in dependant.dependencies)

    out: list[tuple[str, str]] = []
    for route in iter_route_contexts(create_app().routes):
        dependant = getattr(route, "dependant", None)
        if dependant is not None and uses_auth(dependant):
            assert route.path is not None
            out += [(method, route.path.removeprefix(PREFIX)) for method in route.methods or ()]
    return out


PROJECT_PATH = "/projects/{project_id}"


def test_every_by_id_route_is_listed() -> None:
    """A new route that takes an object id needs a row in BY_ID."""
    routes = {
        (m, _shape(p))
        for m, p in _authenticated_routes()
        if "{" in p and not p.startswith((PROJECT_PATH, "/invitations/", "/layer-explainers/"))
    }
    listed = {(m, _shape(p)) for m, p, _ in BY_ID}
    # /dataset-versions/{id}/viz/{chart} is listed with a literal chart key.
    listed = {(m, p.replace("/viz/chart", "/viz/{}")) for m, p in listed}
    listed |= {
        (m, _shape(p))
        for m, p, _ in SESSION_ONLY
        if "{" in p and not p.startswith(("/projects/", "/invitations/"))
    }
    assert routes == listed


@pytest.mark.parametrize(("method", "path", "body"), BY_ID, ids=[f"{m} {p}" for m, p, _ in BY_ID])
async def test_key_cannot_reach_another_projects_object(
    client: httpx.AsyncClient, db_session: AsyncSession, method: str, path: str, body: Any
) -> None:
    async with client:
        world = await _world(client, db_session)
        if isinstance(body, dict):
            # "{rv}" in a body means B's object, so the route has something real to find.
            body = {
                k: v.format(**world.b) if isinstance(v, str) else v for k, v in body.items()
            }
        r = await client.request(
            method, PREFIX + path.format(**world.b), json=body, headers=world.key
        )
        nowhere = {name: uuid.uuid4() for name in world.b}
        missing = await client.request(
            method, PREFIX + path.format(**nowhere), json=body, headers=world.key
        )
    assert r.status_code == 404, r.text
    assert r.json()["error"]["code"] == "resource.not_found"
    # Another project's object answers exactly like one that doesn't exist.
    assert r.json() == missing.json()


async def test_key_cannot_reach_another_projects_routes(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    # These refuse every key with 403, before any project is looked at.
    signed_in = {(m, _shape(p.replace(NOWHERE, "{}"))) for m, p, _ in SESSION_ONLY}
    routes = [
        (m, p)
        for m, p in _authenticated_routes()
        if p.startswith(PROJECT_PATH) and (m, _shape(p)) not in signed_in
    ]
    assert len(routes) > 30
    async with client:
        world = await _world(client, db_session)
        for method, path in routes:
            url = path.replace("{project_id}", str(world.b["project"]))
            url = url.replace("{kind}", "readme")
            url = re.sub(r"\{[^}]*\}", NOWHERE, url)
            r = await client.request(method, PREFIX + url, json={}, headers=world.key)
            assert r.status_code == 404, f"{method} {path}: {r.text}"


@pytest.mark.parametrize(
    "path",
    [
        "/projects/{project}",
        "/projects/{project}/runs",
        "/projects/{project}/activity",
        "/conversations/{conv}/messages",
        "/plans/{plan}",
        "/documents/{doc}",
        "/datasets/{dataset}",
        "/dataset-versions/{dsv}",
        "/deployments/{dep}",
        "/deployments/{dep}/drift-reports",
        "/registry-versions/{rv}/explanations",
        "/hpo-studies/{study}",
        "/jobs/{job}",
        "/models/{model}",
        "/model-versions/{mv}/cost",
        "/registry-versions/{rv}",
        "/runs/{run}",
    ],
)
async def test_key_still_works_on_its_own_project(
    client: httpx.AsyncClient, db_session: AsyncSession, path: str
) -> None:
    async with client:
        world = await _world(client, db_session)
        r = await client.get(PREFIX + path.format(**world.a), headers=world.key)
    # 422: the bare model version has no IR to cost, which is past authorization.
    assert r.status_code == (422 if path.endswith("/cost") else 200), r.text


async def test_key_can_still_write_to_its_own_project(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        world = await _world(client, db_session)
        for path in ("/comments/{comment}/resolve", "/alerts/{alert}/ack"):
            r = await client.post(PREFIX + path.format(**world.a), headers=world.key)
            assert r.status_code == 200, r.text


@pytest.mark.parametrize(
    ("method", "path", "body"), SESSION_ONLY, ids=[f"{m} {p}" for m, p, _ in SESSION_ONLY]
)
async def test_account_actions_refuse_api_keys(
    client: httpx.AsyncClient, db_session: AsyncSession, method: str, path: str, body: Any
) -> None:
    async with client:
        world = await _world(client, db_session)
        before = await db_session.scalar(select(func.count()).select_from(Project))
        for objects in (world.a, world.b):
            r = await client.request(
                method, PREFIX + path.format(**objects), json=body, headers=world.key
            )
            assert r.status_code == 403, r.text
            assert r.json()["error"]["code"] == "rbac.forbidden"
        assert await db_session.scalar(select(func.count()).select_from(Project)) == before


def test_every_writing_route_is_classified() -> None:
    signed_in = {name.removeprefix("studio_api.") for name in _SIGNED_IN_ONLY}
    seen: set[str] = set()
    for route in iter_route_contexts(create_app().routes):
        if not route.methods or route.methods <= {"GET", "HEAD", "OPTIONS"}:
            continue
        assert route.endpoint is not None
        name = f"{route.endpoint.__module__}.{route.endpoint.__name__}"
        seen.add(name.removeprefix("studio_api."))
    assert not signed_in & KEY_ALLOWED
    assert seen == signed_in | KEY_ALLOWED | NO_USER


async def test_signed_in_owner_may_still_mint_and_revoke_endpoint_keys(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        world = await _world(client, db_session)
        keys = f"{PREFIX}/deployments/{world.a['dep']}/keys"
        r = await client.post(keys, json={"name": "k"}, headers=world.user["headers"])
        assert r.status_code == 201, r.text
        r = await client.post(f"{keys}/{r.json()['id']}/revoke", headers=world.user["headers"])
        assert r.status_code == 200, r.text


# (path, body): a "{x}" value is project B's object, sent to project A's own path.
_RUN = {"model_version_id": "a:mv", "dataset_version_id": "b:dsv"}
FOREIGN_BODY_IDS: list[tuple[str, dict[str, Any]]] = [
    ("/projects/{project}/runs", _RUN),
    ("/projects/{project}/runs", {"model_version_id": "b:mv", "dataset_version_id": "a:dsv"}),
    ("/projects/{project}/runs/compare", {"run_ids": ["a:run", "b:run"]}),
    ("/models/{model}/generate-project", {"dataset_version_id": "b:dsv", "instruction": "x"}),
    ("/registry/{registry}/versions", {"run_id": "b:run"}),
    ("/projects/{project}/deployments", {"registry_version_id": "b:rv", "name": "d"}),
    ("/deployments/{dep}/redeploy", {"registry_version_id": "b:rv"}),
    ("/projects/{project}/documents/generate", {"kind": "model_card", "target_id": "b:mv"}),
    ("/projects/{project}/comments", {"target_type": "run", "target_id": "b:run", "body_md": "x"}),
    (
        "/projects/{project}/comments",
        {"target_type": "dataset", "target_id": "b:dataset", "body_md": "x"},
    ),
    (
        "/projects/{project}/comments",
        {"target_type": "registry_version", "target_id": "b:rv", "body_md": "x"},
    ),
    (
        "/projects/{project}/comments",
        {"target_type": "run", "target_id": "a:run", "parent_id": "b:comment", "body_md": "x"},
    ),
    ("/projects/{project}/hpo-studies", {"name": "s", "dataset_version_id": "b:dsv"}),
]


@pytest.mark.parametrize("ready", [True, False], ids=["ready", "not-ready"])
@pytest.mark.parametrize(("path", "body"), FOREIGN_BODY_IDS)
async def test_a_foreign_id_in_a_body_looks_like_a_made_up_one(
    client: httpx.AsyncClient,
    db_session: AsyncSession,
    path: str,
    body: dict[str, Any],
    ready: bool,
) -> None:
    async with client:
        world = await _world(client, db_session)
        if not ready:
            version = await db_session.get(DatasetVersion, world.b["dsv"])
            assert version is not None
            version.status = VersionStatus.processing
            await db_session.commit()
        made_up = {name: uuid.uuid4() for name in world.b}
        answers = []
        for theirs in (world.b, made_up):

            def fill(value: Any, theirs: dict[str, Any] = theirs) -> Any:
                if isinstance(value, list):
                    return [fill(v) for v in value]
                owner, _, name = value.partition(":")
                if owner not in ("a", "b") or not name:
                    return value
                return str((world.a if owner == "a" else theirs)[name])

            r = await client.post(
                PREFIX + path.format(**world.a),
                json={k: fill(v) for k, v in body.items()},
                headers=world.key,
            )
            text = r.text
            for object_id in theirs.values():
                text = text.replace(str(object_id), "<id>")  # compare_runs echoes the id
            answers.append((r.status_code, text))
    assert answers[0] == answers[1]
    assert answers[0][0] == 404, answers[0]


def test_signed_in_only_names_existing_handlers() -> None:
    """The list is by handler name: a renamed handler would silently drop out."""
    handlers = {
        f"{route.endpoint.__module__}.{route.endpoint.__name__}"
        for route in iter_route_contexts(create_app().routes)
        if getattr(route, "dependant", None) is not None and route.endpoint is not None
    }
    assert _SIGNED_IN_ONLY - handlers == set()


async def test_signed_in_owner_may_still_manage_members_and_delete(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        world = await _world(client, db_session)
        other = await make_user(client, "other")
        headers = world.user["headers"]
        project = f"{PREFIX}/projects/{world.a['project']}"
        await add_member(client, str(world.a["project"]), world.user, other, "viewer")
        member = f"{project}/members/{other['id']}"

        for method in ("PATCH", "DELETE"):
            r = await client.request(method, member, json={"role": "editor"}, headers=world.key)
            assert r.status_code == 403, r.text

        r = await client.patch(member, json={"role": "editor"}, headers=headers)
        assert r.status_code == 200, r.text
        r = await client.delete(member, headers=headers)
        assert r.status_code == 204, r.text
        r = await client.request("DELETE", project, json={"confirm_name": "A"}, headers=headers)
        assert r.status_code == 204, r.text


async def test_key_cannot_remove_an_approval_step(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        world = await _world(client, db_session)
        project = f"{PREFIX}/projects/{world.a['project']}"

        async def change(body: dict[str, Any], headers: dict[str, str]) -> httpx.Response:
            return await client.patch(f"{project}/settings", json=body, headers=headers)

        # Refused as a whole: the other setting in the request is not saved either.
        r = await change(
            {"auto_approve_agent": True, "require_prod_approval": True}, world.key
        )
        assert r.status_code == 403, r.text
        assert r.json()["error"]["code"] == "rbac.forbidden"
        settings = (await client.get(project, headers=world.key)).json()["settings"]
        assert settings["auto_approve_agent"] is False
        assert settings["require_prod_approval"] is False

        # A signed-in admin may turn it on; a key may turn it off and change the rest.
        r = await change({"auto_approve_agent": True}, world.user["headers"])
        assert r.status_code == 200, r.text
        assert r.json()["settings"]["auto_approve_agent"] is True
        r = await change(
            {"auto_approve_agent": False, "require_prod_approval": True}, world.key
        )
        assert r.status_code == 200, r.text
        assert r.json()["settings"]["auto_approve_agent"] is False
        assert r.json()["settings"]["require_prod_approval"] is True

        # Production approval is the other way round: a key may only turn it on.
        r = await change(
            {"require_prod_approval": False, "quota_storage_bytes": 5}, world.key
        )
        assert r.status_code == 403, r.text
        assert r.json()["error"]["code"] == "rbac.forbidden"
        settings = (await client.get(project, headers=world.key)).json()["settings"]
        assert settings["require_prod_approval"] is True
        assert settings["quota_storage_bytes"] is None
        r = await change({"require_prod_approval": False}, world.user["headers"])
        assert r.status_code == 200, r.text
        assert r.json()["settings"]["require_prod_approval"] is False


@pytest.mark.parametrize("approval", [True, False], ids=["approval-on", "approval-off"])
async def test_key_promotes_to_production_only_without_approval(
    client: httpx.AsyncClient, db_session: AsyncSession, approval: bool
) -> None:
    """The owner's key, on the route and through the assistant's tool."""
    async with client:
        world = await _world(client, db_session)
        project = await db_session.get(Project, world.a["project"])
        assert project is not None
        project.settings = {"require_prod_approval": approval}
        await db_session.commit()
        version = f"{PREFIX}/registry-versions/{world.a['rv']}"

        async def stage(name: str, headers: dict[str, str]) -> httpx.Response:
            return await client.post(f"{version}/stage", json={"stage": name}, headers=headers)

        async def current() -> str:
            r = await client.get(version, headers=world.key)
            return str(r.json()["stage"])

        r = await stage("staging", world.key)
        assert r.status_code == 200, r.text
        r = await stage("production", world.key)
        assert r.status_code == (403 if approval else 200), r.text
        assert await current() == ("staging" if approval else "production")

        r = await stage("staging", world.user["headers"])
        assert r.status_code == 200, r.text
        async with AsyncSession(db_session.bind, expire_on_commit=False) as key_session:
            limit_to_project(key_session, world.a["project"])
            result = await orchestrator._run_tool(
                key_session,
                world.a["project"],
                uuid.UUID(world.user["id"]),
                {
                    "id": "use-1",
                    "name": "set_stage",
                    "input": {"registry_version_id": str(world.a["rv"]), "stage": "production"},
                },
                "test",
            )
        assert bool(result.get("is_error")) is approval, result
        assert await current() == ("staging" if approval else "production")

        r = await stage("production", world.user["headers"])
        assert r.status_code == 200, r.text


async def test_key_lists_only_its_project_and_may_read_me(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        world = await _world(client, db_session)
        r = await client.get(f"{PREFIX}/projects", headers=world.key)
        assert [p["id"] for p in r.json()] == [str(world.a["project"])]
        r = await client.get(f"{PREFIX}/projects", headers=world.user["headers"])
        assert len(r.json()) == 2
        r = await client.get(f"{PREFIX}/me", headers=world.key)
        assert r.status_code == 200


async def test_key_cannot_reach_a_job_with_no_project(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    async with client:
        world = await _world(client, db_session)
        job = await _add(
            db_session,
            Job(created_by=uuid.UUID(world.user["id"]), kind="analysis.t_ok", queue="analysis"),
        )
        r = await client.get(f"{PREFIX}/jobs/{job.id}", headers=world.key)
        assert r.status_code == 404
        r = await client.get(f"{PREFIX}/jobs/{job.id}", headers=world.user["headers"])
        assert r.status_code == 200
