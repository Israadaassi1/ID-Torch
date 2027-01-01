"""All ORM models. Import every model module here so Alembic autogenerate sees them."""

from studio_api.models.activity import ActivityEvent, ActorType
from studio_api.models.agent import (
    Conversation,
    Message,
    MessageRole,
    Plan,
    PlanStatus,
    PlanStep,
    StepStatus,
)
from studio_api.models.ai import AiUsage
from studio_api.models.audit import AuditLog
from studio_api.models.comment import Comment, CommentTarget
from studio_api.models.dataset import (
    Dataset,
    DatasetAnalysis,
    DatasetSource,
    DatasetVersion,
    Modality,
    UploadSession,
    UploadStatus,
    VersionStatus,
)
from studio_api.models.deploy import (
    BuildStatus,
    Deployment,
    DeploymentBuild,
    DeployStatus,
    DeployTarget,
    EndpointKey,
)
from studio_api.models.docs import DocKind, Document
from studio_api.models.explain import Explanation, ExplanationStatus
from studio_api.models.hpo import (
    HpoStudy,
    HpoTrial,
    StudyStatus,
    TrialState,
)
from studio_api.models.job import Job, JobStatus
from studio_api.models.learning import LayerExplainer
from studio_api.models.mlmodel import MlModel, ModelTask, ModelVersion, VersionAuthor
from studio_api.models.monitor import (
    Alert,
    AlertSeverity,
    DriftReport,
    DriftSeverity,
    EndpointMetricRollup,
    PredictionLog,
)
from studio_api.models.project import Invitation, Project, ProjectMember, Role
from studio_api.models.registry import RegistryModel, RegistryVersion, Stage
from studio_api.models.run import (
    Artifact,
    Diagnosis,
    MetricSplit,
    Run,
    RunLog,
    RunMetric,
    RunStatus,
)
from studio_api.models.user import ApiKey, OAuthIdentity, RefreshToken, User

__all__ = [
    "ActivityEvent",
    "ActorType",
    "AiUsage",
    "ApiKey",
    "Artifact",
    "AuditLog",
    "Conversation",
    "Message",
    "MessageRole",
    "Plan",
    "PlanStatus",
    "PlanStep",
    "StepStatus",
    "Diagnosis",
    "MetricSplit",
    "Run",
    "RunLog",
    "RunMetric",
    "RunStatus",
    "Dataset",
    "DatasetAnalysis",
    "DatasetSource",
    "DatasetVersion",
    "BuildStatus",
    "Deployment",
    "DeploymentBuild",
    "DeployStatus",
    "DeployTarget",
    "EndpointKey",
    "Comment",
    "CommentTarget",
    "DocKind",
    "Document",
    "Explanation",
    "ExplanationStatus",
    "HpoStudy",
    "HpoTrial",
    "StudyStatus",
    "TrialState",
    "Invitation",
    "Job",
    "JobStatus",
    "LayerExplainer",
    "Alert",
    "AlertSeverity",
    "DriftReport",
    "DriftSeverity",
    "EndpointMetricRollup",
    "PredictionLog",
    "MlModel",
    "Modality",
    "ModelTask",
    "ModelVersion",
    "VersionAuthor",
    "UploadSession",
    "UploadStatus",
    "VersionStatus",
    "Project",
    "ProjectMember",
    "OAuthIdentity",
    "RefreshToken",
    "RegistryModel",
    "RegistryVersion",
    "Role",
    "Stage",
    "User",
]
