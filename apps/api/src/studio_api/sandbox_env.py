"""Environment for child processes that run user or AI-generated code.

Training, codegen tests, agent snippets and model export all execute code the
platform did not write. They get the interpreter environment they need and
nothing else: an allow-list, not a deny-list. A deny-list by name misses
secrets that don't look like secrets (a database URL with the password inside
it), and a subprocess started with no `env` argument inherits everything.

This is one layer, not a sandbox: it stops credentials leaking through the
environment, not network access or resource use (docs/08-security.md §3).
"""

import os
import re
from collections.abc import Mapping

_ALLOWED_NAMES = frozenset(
    {
        # Process basics.
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "LANG",
        "LANGUAGE",
        "TZ",
        "TMPDIR",
        "TEMP",
        "TMP",
        # The interpreter and the virtualenv it lives in.
        "VIRTUAL_ENV",
        "PYTHONHOME",
        "PYTHONPATH",
        "PYTHONUTF8",
        "PYTHONIOENCODING",
        "PYTHONUNBUFFERED",
        # Determinism knobs the operator may set for reproducible runs (FR-6.3).
        "PYTHONHASHSEED",
        "CUBLAS_WORKSPACE_CONFIG",
        # Shared libraries (torch, CUDA) on Linux.
        "LD_LIBRARY_PATH",
        # Windows cannot start Python, resolve executables or find a temp dir without these.
        "SYSTEMROOT",
        "SYSTEMDRIVE",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "OS",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
        "PROGRAMDATA",
        "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE",
        # Where torch caches things.
        "XDG_CACHE_HOME",
    }
)

# Families of tuning knobs that torch, CUDA and the BLAS libraries read.
_ALLOWED_PREFIXES = ("LC_", "CUDA_", "NVIDIA_", "OMP_", "MKL_", "OPENBLAS_", "TORCH_")

# Even an allowed name is dropped if it looks like it carries a credential.
_SECRET_NAME = re.compile(r"KEY|SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIAL|AUTH|DSN", re.IGNORECASE)

# ...or if its value is a URL with a password embedded (postgresql://user:pw@host).
_URL_WITH_CREDENTIALS = re.compile(r"[a-z][a-z0-9+.\-]*://[^/\s:@]+:[^/\s@]*@", re.IGNORECASE)


def _allowed(name: str, value: str) -> bool:
    upper = name.upper()
    if upper not in _ALLOWED_NAMES and not upper.startswith(_ALLOWED_PREFIXES):
        return False
    return not _SECRET_NAME.search(upper) and not _URL_WITH_CREDENTIALS.search(value)


def child_env(
    extra: Mapping[str, str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """The environment for a subprocess that runs untrusted code.

    `extra` is added last and wins: it is how the caller passes the few values
    the child needs (e.g. the metrics file path). `environ` defaults to the
    real process environment and exists so tests can supply their own.
    """
    source = os.environ if environ is None else environ
    env = {k: v for k, v in source.items() if _allowed(k, v)}
    if extra:
        env.update(extra)
    return env
