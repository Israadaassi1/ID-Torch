"""Promote an HPO study's best trial to a real training run (R5.6 slice).

Only search-space keys that also exist on RunConfig transfer (lr, epochs,
batch_size). A study without a model version tunes a fixed stand-in MLP, whose
hidden_dim has no equivalent on an arbitrary real model, so it is dropped here
rather than silently misapplied to one."""

from typing import Any

TRANSFERABLE_KEYS = ("lr", "epochs", "batch_size")


def picked_worst_trial(objective: dict[str, Any]) -> bool:
    """True for studies run while "minimize" still optimized validation
    accuracy (see runner.metric_for): their best_params are the worst found."""
    return (
        objective.get("direction") == "minimize" and objective.get("metric") == "val_accuracy"
    )


def promotable_config(best_params: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in best_params.items() if k in TRANSFERABLE_KEYS}
