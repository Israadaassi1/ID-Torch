"""Which trainer a model and a dataset need.

Most data is trained on by its modality (see executor.trainer_inputs). The
layouts below have a trainer of their own: one more kind of task is one more
entry here. Text to text is chosen by the model's task instead, since its CSV
is an ordinary table. Every launch path asks `check_fit` before it creates
anything.
"""

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from studio_api.datasets import layouts
from studio_api.datasets.pairs import SOURCE_NAMES, TARGET_NAMES, pair_columns
from studio_api.errors import ApiError
from studio_api.models import MlModel, ModelTask, ModelVersion
from studio_api.training.train_script import (
    TRAIN_DETECTION,
    TRAIN_SEGMENTATION,
    TRAIN_SEQ2SEQ,
)


@dataclass(frozen=True)
class Trainer:
    task: ModelTask  # the model task that needs this data
    script: str
    metric: str  # the headline, as best_metric and the sweeps name it
    needs: str  # the dataset, in words
    fits: Callable[[list[int], list[int], int], str | None]  # (input, output, classes)
    # Only for a zip layout: without them the data is fetched by its modality.
    folder: str = ""  # in the workspace
    extract: Callable[[Path, Path], None] | None = None  # (dataset zip, folder)


def _segmentation_fits(inputs: list[int], output: list[int], classes: int) -> str | None:
    if len(output) == 3 and output[1:] == inputs[1:] and output[0] >= classes:
        return None
    return (
        f"Segmentation needs a model that answers (classes, {inputs[1]}, {inputs[2]}) with at "
        f"least {classes} classes, one score per class per pixel; this one answers {output}."
    )


def _detection_fits(_inputs: list[int], output: list[int], classes: int) -> str | None:
    if len(output) == 3 and output[0] >= 5 + classes:
        return None
    return (
        f"Detection needs a model that answers (5 + classes, S, S) with at least {5 + classes} "
        f"channels for this dataset's {classes} classes; this one answers {output}."
    )


# By dataset version schema_info["kind"].
LAYOUT_TRAINERS: dict[str, Trainer] = {
    layouts.SEGMENTATION: Trainer(
        ModelTask.segmentation, TRAIN_SEGMENTATION, "val_miou",
        "a zip with images/ and masks/ files of the same name",
        _segmentation_fits, "vision", layouts.extract_layout,
    ),
    layouts.DETECTION: Trainer(
        ModelTask.object_detection, TRAIN_DETECTION, "val_map50",
        "a zip with images and a COCO annotations.json",
        _detection_fits, "vision", layouts.extract_layout,
    ),
}


def _seq2seq_fits(inputs: list[int], output: list[int], _classes: int) -> str | None:
    if len(inputs) == 1 and len(output) == 2 and inputs[0] > output[0] >= 1:
        return None
    return (
        "A seq2seq model takes one row of source and target token ids (src_len + tgt_len) and "
        f"answers (tgt_len, vocabulary); this one takes {inputs} and answers {output}."
    )


SEQ2SEQ = Trainer(
    ModelTask.seq2seq, TRAIN_SEQ2SEQ, "val_token_accuracy",
    "a CSV with a text column in and a text column out (named "
    f"{' or '.join(SOURCE_NAMES[:2])} and {' or '.join(TARGET_NAMES[:2])}, or the target named "
    "by label_column)",
    _seq2seq_fits,
)


def trainer_for(task: ModelTask | None, schema_info: dict[str, Any] | None) -> Trainer | None:
    """None for a model and data that train by the data's modality."""
    return SEQ2SEQ if task == ModelTask.seq2seq else layout_trainer(schema_info)


def layout_trainer(schema_info: dict[str, Any] | None) -> Trainer | None:
    """None for data that is trained on by its modality."""
    return LAYOUT_TRAINERS.get(str((schema_info or {}).get("kind")))


def refuse_per_region(schema_info: dict[str, Any] | None, what: str) -> None:
    """422 where only one answer per input is understood."""
    trainer = layout_trainer(schema_info)
    if trainer is not None:
        raise ApiError(
            "validation.failed",
            f"{what} is not available for {trainer.task.value.replace('_', ' ')} models yet. "
            "Try it on an image in the prediction inspector.",
            422,
        )


async def is_seq2seq(session: AsyncSession, model_version_id: uuid.UUID | None) -> bool:
    version = None
    if model_version_id is not None:
        version = await session.get(ModelVersion, model_version_id)
    model = None if version is None else await session.get(MlModel, version.ml_model_id)
    return model is not None and model.task == ModelTask.seq2seq


async def refuse_seq2seq(
    session: AsyncSession, model_version_id: uuid.UUID | None, what: str
) -> None:
    """422 where one set of class scores per row is assumed."""
    if await is_seq2seq(session, model_version_id):
        raise ApiError(
            "validation.failed",
            f"{what} is not available for seq2seq models yet.",
            422,
        )


def check_fit(
    task: ModelTask,
    shape_report: dict[str, Any] | None,
    schema_info: dict[str, Any] | None,
    label_column: str = "label",
) -> None:
    """422, saying what is needed, for a model and dataset that can't train."""
    trainer = layout_trainer(schema_info)
    if task == ModelTask.seq2seq and trainer is None:
        _check_seq2seq(shape_report, schema_info, label_column)
        return
    required = next((t for t in LAYOUT_TRAINERS.values() if t.task == task), None)
    problem = None
    if required is not None and trainer is not required:
        problem = (
            f"A {task.value.replace('_', ' ')} model trains on {required.needs}. "
            "This dataset version is not one."
        )
    elif trainer is not None and task not in (trainer.task, ModelTask.custom):
        problem = (
            f"This dataset is for {trainer.task.value.replace('_', ' ')}; a "
            f"{task.value.replace('_', ' ')} model can't train on it."
        )
    elif trainer is not None:
        inputs = (shape_report or {}).get("input_shape")
        output = (shape_report or {}).get("output_shape")
        if not inputs or len(inputs) != 3 or not output:
            problem = (
                "This data needs a model that takes (channels, height, width) and whose "
                "output shape is known."
            )
        else:
            classes = int((schema_info or {}).get("num_classes") or 1)
            problem = trainer.fits(list(inputs), list(output), classes)
    if problem:
        raise ApiError("validation.failed", problem, 422)


def _check_seq2seq(
    shape_report: dict[str, Any] | None, schema_info: dict[str, Any] | None, label_column: str
) -> None:
    inputs = (shape_report or {}).get("input_shape")
    output = (shape_report or {}).get("output_shape")
    if pair_columns(schema_info, label_column) is None:
        problem: str | None = (
            f"A seq2seq model trains on {SEQ2SEQ.needs}. This dataset version is not one."
        )
    elif not inputs or not output:
        problem = "This model's input and output shapes are not known."
    else:
        problem = SEQ2SEQ.fits(list(inputs), list(output), 0)
    if problem:
        raise ApiError("validation.failed", problem, 422)
