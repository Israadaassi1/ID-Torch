"""The isolation seam for every subprocess that runs user or AI-generated
code: agent snippets (`agent/sandbox.py`), training (`training/executor.py`),
and single-sample prediction (`explain/predict.py`). One function decides
*how* a command actually launches; callers keep their own process-lifecycle
code (streaming stdout, cancellation, timeouts) unchanged either way (R1.1).

"subprocess" (the default, and the only mode before this module existed) is
a plain child process — no network isolation, no CPU/RAM/disk caps. Those
are container-level controls (docs/02-architecture.md §4: a pinned runtime
image, `--network none`, resource limits, read-only rootfs outside the
mounted workspace); "container" mode adds them by routing the same command
through `docker run` instead of the host interpreter directly. Flipping the
setting needs a container runtime this dev environment doesn't have — the
"container" branch is code-reviewed, not exercised end to end, here.
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path

from studio_api.settings import get_settings


@dataclass
class Launch:
    """What to actually exec, and where. `cwd=None` means the launch
    command itself establishes the working directory (a container's `-v`
    mount + `-w`), so the caller must not also pass its own `cwd`."""

    argv: list[str]
    cwd: str | None
    extra_env: dict[str, str] = field(default_factory=dict)


def resolve_launch(
    workspace: Path, argv: list[str], extra_env: dict[str, str] | None = None
) -> Launch:
    """`argv` is specified as it would run directly on the host, e.g.
    `[sys.executable, "train.py"]` or `[sys.executable, "-m", "some.module"]`
    with `workspace` as the intended working directory. In "container" mode,
    the host interpreter path is meaningless inside the image, so it is
    swapped for the image's own `python` on the way in."""
    settings = get_settings()
    if settings.sandbox_mode == "container":
        container_argv = ["python" if part == sys.executable else part for part in argv]
        runtime_flags = (
            ["--runtime", settings.sandbox_container_runtime]
            if settings.sandbox_container_runtime
            else []
        )
        return Launch(
            argv=[
                "docker", "run", "--rm",
                *runtime_flags,
                "--network", "none",
                "--memory", settings.sandbox_memory_limit,
                "--cpus", settings.sandbox_cpu_limit,
                "--read-only",
                "-v", f"{workspace}:/workspace:rw",
                "-w", "/workspace",
                settings.sandbox_image,
                *container_argv,
            ],
            cwd=None,
            extra_env=dict(extra_env or {}),
        )
    return Launch(argv=list(argv), cwd=str(workspace), extra_env=dict(extra_env or {}))
