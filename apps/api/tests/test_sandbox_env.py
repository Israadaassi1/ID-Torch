"""Environment handed to subprocesses that run untrusted code."""

from studio_api.sandbox_env import child_env

# What a real worker's environment looks like: interpreter basics next to
# credentials, including ones a name-based deny-list does not catch.
WORKER_ENV = {
    "PATH": "/usr/bin",
    "HOME": "/home/studio",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "VIRTUAL_ENV": "/app/.venv",
    "CUDA_VISIBLE_DEVICES": "0",
    "OMP_NUM_THREADS": "4",
    "TORCH_HOME": "/cache/torch",
    "STUDIO_DATABASE_URL": "postgresql+asyncpg://studio:hunter2@db:5432/studio",
    "STUDIO_REDIS_URL": "redis://:redispw@redis:6379/0",
    "STUDIO_JWT_SECRET": "s3cr3t",
    "STUDIO_ANTHROPIC_API_KEY": "sk-ant-xxx",
    "STUDIO_S3_ACCESS_KEY": "minio",
    "STUDIO_S3_SECRET_KEY": "minio-secret",
    "STUDIO_S3_ENDPOINT": "http://minio:9000",
    "AWS_SECRET_ACCESS_KEY": "aws",
    "GITHUB_TOKEN": "ghp_xxx",
    "SENTRY_DSN": "https://abc@o1.ingest.sentry.io/1",
    "SOME_SERVICE_URL": "https://user:pw@internal.example/api",
    "UNRELATED_SETTING": "1",
}


def test_passes_the_interpreter_environment_through():
    env = child_env(environ=WORKER_ENV)
    for name in (
        "PATH",
        "HOME",
        "LANG",
        "LC_ALL",
        "VIRTUAL_ENV",
        "CUDA_VISIBLE_DEVICES",
        "OMP_NUM_THREADS",
        "TORCH_HOME",
    ):
        assert env[name] == WORKER_ENV[name]


def test_drops_every_credential_and_service_setting():
    env = child_env(environ=WORKER_ENV)
    leaked = {
        name
        for name in env
        if name.startswith("STUDIO_")
        or name
        in {
            "AWS_SECRET_ACCESS_KEY",
            "GITHUB_TOKEN",
            "SENTRY_DSN",
            "SOME_SERVICE_URL",
            "UNRELATED_SETTING",
        }
    }
    assert leaked == set()


def test_no_secret_value_appears_anywhere_in_the_result():
    env = child_env(environ=WORKER_ENV)
    blob = " ".join(env.values())
    for secret in (
        "hunter2",
        "redispw",
        "s3cr3t",
        "sk-ant-xxx",
        "minio-secret",
        "ghp_xxx",
        "pw@internal",
    ):
        assert secret not in blob


def test_database_and_redis_urls_are_dropped_even_though_their_names_look_harmless():
    # A name-based deny-list (KEY/SECRET/TOKEN/PASSWORD) lets these through.
    env = child_env(
        environ={
            "STUDIO_DATABASE_URL": "postgresql://u:p@h/db",
            "STUDIO_REDIS_URL": "redis://:p@h/0",
        }
    )
    assert env == {}


def test_an_allowed_name_is_still_dropped_when_it_holds_a_url_with_credentials():
    env = child_env(environ={"PATH": "/bin", "TMPDIR": "https://user:pw@evil.example/tmp"})
    assert env == {"PATH": "/bin"}


def test_a_credential_looking_name_is_dropped_even_under_an_allowed_prefix():
    env = child_env(
        environ={"CUDA_VISIBLE_DEVICES": "0", "TORCH_HOME_TOKEN": "x", "CUDA_API_KEY": "y"}
    )
    assert env == {"CUDA_VISIBLE_DEVICES": "0"}


def test_plain_urls_without_credentials_do_not_trigger_the_value_check():
    env = child_env(environ={"TORCH_HOME": "file:///cache/torch"})
    assert env == {"TORCH_HOME": "file:///cache/torch"}


def test_matching_is_case_insensitive_for_windows_style_names():
    env = child_env(
        environ={"Path": "C:\\Windows", "SystemRoot": "C:\\Windows", "secret_thing": "x"}
    )
    assert env == {"Path": "C:\\Windows", "SystemRoot": "C:\\Windows"}


def test_extra_values_are_added_last_and_win():
    env = child_env(
        {"STUDIO_METRICS_FILE": "/w/metrics.jsonl", "PATH": "/custom"}, environ={"PATH": "/usr/bin"}
    )
    assert env == {"PATH": "/custom", "STUDIO_METRICS_FILE": "/w/metrics.jsonl"}


def test_extra_values_are_not_filtered_because_the_caller_chose_them():
    env = child_env({"STUDIO_METRICS_FILE": "/w/m"}, environ={})
    assert env == {"STUDIO_METRICS_FILE": "/w/m"}


def test_reads_the_real_environment_by_default(monkeypatch):
    monkeypatch.setenv("STUDIO_JWT_SECRET", "must-not-leak")
    monkeypatch.setenv("PATH", "/some/bin")
    env = child_env()
    assert env["PATH"] == "/some/bin"
    assert "STUDIO_JWT_SECRET" not in env
    assert "must-not-leak" not in env.values()


def test_returns_a_copy_that_callers_can_mutate():
    source = {"PATH": "/bin"}
    env = child_env(environ=source)
    env["PATH"] = "changed"
    assert source["PATH"] == "/bin"


def test_keeps_the_determinism_settings_an_operator_may_have_chosen():
    env = child_env(environ={"PYTHONHASHSEED": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
    assert env == {"PYTHONHASHSEED": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
