"""Promote an HPO study's best trial to a real training run (R5.6 slice).

Only search-space keys that also exist on RunConfig transfer (lr, epochs,
batch_size). HPO still tunes a fixed stand-in MLP, not the model the study
was launched against (FR-10 gap, tracked separately in the roadmap) — an
architecture-specific key like hidden_dim has no equivalent on an arbitrary
real model, so it's dropped here rather than silently misapplied to one."""

from typing import Any

TRANSFERABLE_KEYS = ("lr", "epochs", "batch_size")


def promotable_config(best_params: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in best_params.items() if k in TRANSFERABLE_KEYS}
