"""Encoder-decoder (seq2seq): the template, the source/target CSV, the trainer
and what serves or refuses it."""

import json
import math
import random
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest
import torch
from sqlalchemy import update
from studio_ir import build_shape_report, parse_model_code, render_model_code

from helpers import make_project, make_user
from studio_api.datasets import layouts
from studio_api.datasets.pairs import pair_columns
from studio_api.errors import ApiError
from studio_api.mlmodels.service import _default_template
from studio_api.mlmodels.templates import TEMPLATES, build_template
from studio_api.models import Deployment, ModelTask, Run, RunStatus
from studio_api.monitor.drift import _baseline
from studio_api.storage import service as storage
from studio_api.training.executor import _known_best, _sessions, _smallest_vocab_size
from studio_api.training.train_script import TRAIN_SEQ2SEQ
from studio_api.training.trainers import check_fit
from test_datasets import create_dataset, upload_and_complete
from test_dense_training import deploy, predict, train

SRC, TGT, VOCAB = 4, 5, 16
PARAMS: dict[str, int | list[int]] = {
    "vocab_size": VOCAB, "src_len": SRC, "tgt_len": TGT, "embed_dim": 32, "nhead": 2,
}


def template_model(**params: int) -> tuple[Any, torch.nn.Module]:
    ir = build_template("seq2seq_transformer", ModelTask.seq2seq, {**PARAMS, **params})
    namespace: dict[str, Any] = {}
    exec(render_model_code(ir), namespace)
    return ir, namespace[ir.name]()


# --- Template ----------------------------------------------------------------


def test_the_template_is_the_seq2seq_default_and_round_trips() -> None:
    assert "seq2seq_transformer" in TEMPLATES
    assert _default_template(ModelTask.seq2seq) == "seq2seq_transformer"
    ir, model = template_model()
    report = build_shape_report(ir)
    assert report.input_shape == [SRC + TGT] and report.output_shape == [TGT, VOCAB]
    assert sum(p.numel() for p in model.parameters()) == report.total_params
    parsed = parse_model_code(render_model_code(ir))
    assert parsed is not None and parsed.model_dump() == ir.model_dump()


def test_the_template_sees_source_order_and_no_later_target_tokens() -> None:
    torch.manual_seed(0)
    _ir, model = template_model()
    model.eval()
    x = torch.randint(4, VOCAB, (2, SRC + TGT))
    with torch.no_grad():
        out = model(x)
        for t in range(TGT - 1):
            changed = x.clone()
            changed[:, SRC + t + 1 :] = (changed[:, SRC + t + 1 :] + 1) % VOCAB
            torch.testing.assert_close(model(changed)[:, : t + 1], out[:, : t + 1])
        # Without source positions, the same words in another order look the same.
        reordered = x.clone()
        reordered[:, :SRC] = x[:, :SRC].flip(1)
        assert not torch.allclose(model(reordered), out, atol=1e-4)


@pytest.mark.parametrize("params", [{"src_len": 0}, {"tgt_len": 0}])
def test_the_template_refuses_an_empty_side(params: dict[str, int]) -> None:
    with pytest.raises(ApiError, match="at least 1"):
        template_model(**params)


# --- Which table, which model ------------------------------------------------


def table(*columns: str) -> dict[str, Any]:
    return {"kind": "tabular", "columns": [{"name": c, "dtype": "object"} for c in columns]}


@pytest.mark.parametrize(
    ("columns", "label_column", "pair"),
    [
        (("source", "target"), "label", ("source", "target")),
        (("id", "Src", "TGT"), "label", ("Src", "TGT")),
        (("input_text", "label"), "label", ("input_text", "label")),
        (("f1", "label"), "label", None),
        (("f1", "label"), "target", None),
        (("english", "french"), "french", ("english", "french")),
        (("english", "french"), "label", None),
        (("source", "french", "note"), "french", ("source", "french")),
        (("a", "b", "french"), "french", None),
        (("source", "other"), "label", None),
    ],
)
def test_the_text_columns_are_found_by_name(
    columns: tuple[str, ...], label_column: str, pair: tuple[str, str] | None
) -> None:
    assert pair_columns(table(*columns), label_column) == pair


def test_columns_of_numbers_are_not_text() -> None:
    for dtype in ("int64", "float64", "bool"):
        info = {"kind": "tabular", "columns": [
            {"name": "size", "dtype": "object"}, {"name": "price", "dtype": dtype}]}
        assert pair_columns(info, "price") is None
    text = {"kind": "tabular", "columns": [
        {"name": "source", "dtype": "str"}, {"name": "target", "dtype": "object"}]}
    assert pair_columns(text) == ("source", "target")


def test_only_a_seq2seq_model_reads_the_table_as_text_pairs() -> None:
    info = table("source", "target")
    shapes = {"input_shape": [9], "output_shape": [5, 16]}
    check_fit(ModelTask.seq2seq, shapes, info)
    # The same version stays usable for what it was usable for.
    check_fit(ModelTask.tabular_classification, None, info)
    check_fit(ModelTask.text_classification, None, info)
    for task_shapes, schema, message in (
        (shapes, table("f1", "label"), "text column"),
        (shapes, {"kind": "jsonl", "fields": ["source", "target"]}, "a CSV"),
        ({"input_shape": [9], "output_shape": [16]}, info, "tgt_len, vocabulary"),
        ({"input_shape": [5], "output_shape": [5, 16]}, info, "tgt_len, vocabulary"),
        (None, info, "not known"),
    ):
        with pytest.raises(ApiError, match=message):
            check_fit(ModelTask.seq2seq, task_shapes, schema)
    with pytest.raises(ApiError, match="can't train"):
        check_fit(ModelTask.seq2seq, shapes, {"kind": layouts.SEGMENTATION, "num_classes": 2})


def test_example_ids_come_from_the_smallest_table() -> None:
    ir = build_template("seq2seq_transformer", ModelTask.seq2seq, PARAMS).model_dump()
    ir["nodes"][5]["params"]["num_embeddings"] = 7
    assert _smallest_vocab_size(ir) == 7


# --- Trainer -----------------------------------------------------------------


def reverse_csv(rows: int = 1200, seed: int = 3, header: str = "source,target") -> bytes:
    """Four letters in, the same four backwards out."""
    rng = random.Random(seed)
    lines = [header]
    for _ in range(rows):
        word = [rng.choice("abcdef") for _ in range(SRC)]
        lines.append(f"{' '.join(word)},{' '.join(word[::-1])}")
    return ("\n".join(lines) + "\n").encode()


class Workspace:
    def __init__(self, root: Path, csv: bytes, code: str | None = None, **params: int) -> None:
        ir, _model = template_model(**params)
        self.root = root
        (root / "data.csv").write_bytes(csv)
        (root / "train.py").write_text(TRAIN_SEQ2SEQ, encoding="utf-8")
        (root / "model.py").write_text(code or render_model_code(ir), encoding="utf-8")
        self.config: dict[str, Any] = {
            "entrypoint": f"model.py:{ir.name}", "seq_len": SRC + TGT, "tgt_len": TGT,
            "source_column": "source", "target_column": "target",
            "epochs": 20, "lr": 0.005, "batch_size": 32, "val_fraction": 0.2, "seed": 1,
        }

    def run(self, **changes: Any) -> str:
        (self.root / "config.json").write_text(json.dumps({**self.config, **changes}))
        done = subprocess.run(
            [sys.executable, "train.py"], cwd=self.root, capture_output=True, text=True,
            timeout=300,
        )
        assert done.returncode == 0, done.stderr
        return done.stdout

    def series(self, name: str) -> list[float]:
        lines = (self.root / "metrics.jsonl").read_text().splitlines()
        return [row["value"] for row in map(json.loads, lines)
                if row["split"] == "val" and row["name"] == name]

    def vocab(self) -> dict[str, Any]:
        state: dict[str, Any] = json.loads((self.root / "outputs" / "vocab.json").read_text())
        return state


def test_a_small_model_learns_to_reverse(tmp_path: Path) -> None:
    work = Workspace(tmp_path, reverse_csv())
    work.run()
    assert work.series("exact_match")[-1] > 0.9, work.series("exact_match")
    assert work.series("token_accuracy")[-1] > 0.95
    assert len(work.series("loss")) == 20
    summary = json.loads((tmp_path / "outputs" / "summary.json").read_text())
    assert summary["best"]["name"] == "val_token_accuracy"
    assert summary["best"]["value"] == max(work.series("token_accuracy"))


# A "decoder" that answers with the next word it was fed: perfect while the
# answer is fed to it, useless on its own.
READS_AHEAD = """
import torch
from torch import nn


class Seq2SeqTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.source = nn.Embedding(16, 4)
        self.target = nn.Embedding(16, 16)

    def forward(self, x):
        ahead = torch.cat([x[:, 5:], x[:, -1:]], dim=1)
        unused = self.target(x[:, 4:]) + self.source(x[:, :4]).sum()
        return nn.functional.one_hot(ahead, 16).float() * 9 + 0 * unused
"""


def test_exact_match_is_never_teacher_forced(tmp_path: Path) -> None:
    work = Workspace(tmp_path, reverse_csv(100), code=READS_AHEAD)
    work.run(epochs=1)
    assert work.series("token_accuracy") == [pytest.approx(0.8)]
    assert work.series("exact_match") == [0.0]


# Every score is 0 except PAD (very unlikely) and the end mark (likely).
FAVOURS_EOS = """
import torch
from torch import nn


class Seq2SeqTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.source = nn.Embedding(16, 4)
        self.target = nn.Embedding(16, 16)

    def forward(self, x):
        unused = self.target(x[:, 4:]) + self.source(x[:, :4]).sum()
        scores = torch.zeros(16)
        scores[0], scores[3] = -20.0, 1.0
        return scores + 0 * unused
"""


def test_padding_counts_in_neither_loss_nor_accuracy(tmp_path: Path) -> None:
    csv = ("source,target\n" + "a,b\n" * 20).encode()  # one word, one end mark, three blanks
    work = Workspace(tmp_path, csv, code=FAVOURS_EOS)
    work.run(epochs=1)
    log_total = math.log(14 + math.e)
    assert work.series("loss") == [pytest.approx(log_total - 0.5, abs=1e-4)]
    assert work.series("token_accuracy") == [0.5]


def test_the_vocabulary_comes_from_the_training_rows_only(tmp_path: Path) -> None:
    rows = "".join(f"w{i} common,w{i}x common\n" for i in range(20))
    work = Workspace(tmp_path, ("source,target\n" + rows).encode(), vocab_size=64)
    work.run(epochs=1, batch_size=4, val_fraction=0.25)
    for side in ("src_vocab", "tgt_vocab"):
        words = [w for w in work.vocab()[side] if w.startswith("w")]
        assert len(words) == 15, words  # one per training row, none per validation row
    assert work.series("exact_match") == [0.0]  # unknown answers never count


def test_each_side_is_held_to_its_own_embedding(tmp_path: Path) -> None:
    ir, _model = template_model(vocab_size=64)
    nodes = [
        n.model_copy(update={"params": {**n.params, "num_embeddings": 8}})
        if n.id == "tgt_emb" else n
        for n in ir.nodes
    ]
    code = render_model_code(ir.model_copy(update={"nodes": nodes}))
    csv = ("source,target\n" + "".join(f"s{i},t{i}\n" for i in range(30))).encode()
    work = Workspace(tmp_path, csv, code=code)
    work.run(epochs=1)
    assert len(work.vocab()["src_vocab"]) > 8
    assert len(work.vocab()["tgt_vocab"]) == 8


def test_a_paused_run_carries_on_with_the_same_words(tmp_path: Path) -> None:
    work = Workspace(tmp_path, reverse_csv())
    work.run(epochs=3)
    outputs = tmp_path / "outputs"
    (tmp_path / "resume.pt").write_bytes((outputs / "last.pt").read_bytes())
    (tmp_path / "resume_optimizer.pt").write_bytes((outputs / "optimizer.pt").read_bytes())
    # Letters in another order of frequency would give another vocabulary.
    saved = work.vocab()
    saved["tgt_vocab"] = {**saved["tgt_vocab"], "a": saved["tgt_vocab"]["b"],
                          "b": saved["tgt_vocab"]["a"]}
    (tmp_path / "resume_vocab.json").write_text(json.dumps(saved))
    printed = work.run(epochs=5, start_epoch=3)
    assert "epoch 4/5" in printed and "epoch 3/5" not in printed
    assert work.vocab()["tgt_vocab"] == saved["tgt_vocab"]
    assert len(work.series("loss")) == 5


# --- End to end ---------------------------------------------------------------


def stored_json(key: str) -> dict[str, Any]:
    body = storage.s3().get_object(Bucket="runs", Key=key)["Body"].read()
    state: dict[str, Any] = json.loads(body)
    return state


async def prepare(client: httpx.AsyncClient, csv: bytes | None = None) -> dict[str, Any]:
    user = await make_user(client, "pairs")
    headers = user["headers"]
    pid = await make_project(client, user)
    dataset = await create_dataset(client, headers, pid, "reverse")
    # Columns of the user's own naming: the run's label_column names the target.
    r = await upload_and_complete(
        client, headers, dataset["id"], "reverse.csv",
        csv or reverse_csv(header="letters,backwards"),
    )
    assert r.status_code == 200, r.text
    dataset_version_id = r.json()["id"]
    r = await client.post(
        f"/api/v1/projects/{pid}/models",
        json={"name": "s2s", "task": "seq2seq", "template": "seq2seq_transformer",
              "template_params": PARAMS},
        headers=headers,
    )
    assert r.status_code == 201, r.text
    return {"headers": headers, "pid": pid, "dataset_version_id": dataset_version_id,
            "model_version_id": r.json()["id"]}


CONFIG = {"epochs": 20, "lr": 0.005, "batch_size": 32, "label_column": "backwards"}


async def test_seq2seq_trains_resumes_deploys_and_answers(client: httpx.AsyncClient) -> None:
    async with client:
        setup = await prepare(client)
        headers = setup["headers"]
        run, series = await train(client, setup, CONFIG)
        run_id = run["id"]
        assert series["val/exact_match"][-1] > 0.9, series["val/exact_match"]
        assert run["best_metric"]["name"] == "val_token_accuracy"
        assert run["best_metric"]["value"] > 0.95
        assert run["environment"]["packages"]

        # Paused and resumed: the stored vocabulary goes back to the trainer.
        key = f"{run_id}/checkpoints/vocab.json"
        engine, sessions = _sessions()
        saved = stored_json(key)
        marked = {**saved, "tgt_vocab": {**saved["tgt_vocab"], "unused": 15}}
        await storage.put_json("runs", key, marked)
        async with sessions() as session:
            await session.execute(
                update(Run).where(Run.id == uuid.UUID(run_id)).values(
                    status=RunStatus.paused, config={**run["config"], "epochs": 22},
                    best_metric=None,
                )
            )
            await session.commit()
        # The score a pause or a time limit would fall back on.
        best = await _known_best(sessions, uuid.UUID(run_id))
        assert best is not None and best["name"] == "val_token_accuracy"
        r = await client.post(f"/api/v1/runs/{run_id}/resume", headers=headers)
        assert r.status_code == 200, r.text
        resumed = (await client.get(f"/api/v1/runs/{run_id}", headers=headers)).json()
        assert resumed["status"] == "succeeded", resumed
        rows = (await client.get(f"/api/v1/runs/{run_id}/metrics", headers=headers)).json()
        steps = {s["name"]: [p[0] for p in s["points"]] for s in rows if s["split"] == "val"}
        assert steps["exact_match"] == list(range(1, 23))
        assert stored_json(key) == marked

        deployment = await deploy(client, setup, run_id)
        url = f"/api/v1/registry-versions/{deployment['version_id']}/predict-sample"
        r = await client.post(url, json={"text": "a b c d"}, headers=headers)
        assert r.status_code == 200, r.text
        assert r.json()["output_text"] == "d c b a"
        assert r.json()["predicted_class"] == "d c b a" and r.json()["confidence"] > 0.5
        r = await client.post(
            url, json={"text": "a", "explain_method": "attention"}, headers=headers
        )
        assert r.status_code == 422, r.text
        r = await client.post(url, json={}, headers=headers)
        assert r.status_code == 422, r.text

        # The exported model answers the same, ids in and scores out.
        vocab = saved["src_vocab"]
        ids = [vocab[c] for c in "abcd"] + [2] + [0] * (TGT - 1)
        for step in range(TGT - 1):
            r = await predict(client, deployment, ids)
            assert r.status_code == 200, r.text
            ids[SRC + step + 1] = r.json()["argmax"][0][step]
        words = {i: w for w, i in saved["tgt_vocab"].items()}
        assert [words[i] for i in ids[SRC + 1 :]] == ["d", "c", "b", "a"]
        r = await predict(client, deployment, [999] * (SRC + TGT))
        assert r.status_code == 422, r.text

        r = await client.post(
            f"/api/v1/registry-versions/{deployment['version_id']}/explain",
            json={"method": "permutation_importance"}, headers=headers,
        )
        assert r.status_code == 422 and "seq2seq" in r.json()["error"]["message"], r.text

        # A sweep on it tunes token accuracy.
        r = await client.post(
            f"/api/v1/projects/{setup['pid']}/hpo-studies",
            json={"name": "sweep", "model_version_id": setup["model_version_id"],
                  "dataset_version_id": setup["dataset_version_id"], "max_trials": 1,
                  "label_column": "backwards",
                  "search_space": {"epochs": {"type": "categorical", "choices": [2]}}},
            headers=headers,
        )
        assert r.status_code == 201, r.text
        study = (await client.get(f"/api/v1/hpo-studies/{r.json()['id']}", headers=headers)).json()
        assert study["status"] == "completed", study
        assert study["objective"]["metric"] == "val_token_accuracy"
        assert study["best_value"] > 0

        # Refused before anything is created: no column says what the target is.
        r = await client.post(
            f"/api/v1/projects/{setup['pid']}/runs",
            json={"model_version_id": setup["model_version_id"],
                  "dataset_version_id": setup["dataset_version_id"], "config": {}},
            headers=headers,
        )
        assert r.status_code == 422 and "text column" in r.json()["error"]["message"], r.text
        # A relaunch is checked with the run's own target column.
        r = await client.post(f"/api/v1/runs/{run_id}/reproduce", headers=headers)
        assert r.status_code == 201, r.text
        r = await client.post(
            f"/api/v1/models/{run['ml_model_id']}/generate-project",
            json={"dataset_version_id": setup["dataset_version_id"], "instruction": "train it"},
            headers=headers,
        )
        assert r.status_code == 422 and "seq2seq" in r.json()["error"]["message"], r.text
        await engine.dispose()


async def test_vocabularies_of_different_sizes_export_and_check_ids(
    client: httpx.AsyncClient,
) -> None:
    async with client:
        header, *rows = reverse_csv().decode().splitlines()
        numbered = [f"id,{header}"] + [f"{i},{row}" for i, row in enumerate(rows)]
        setup = await prepare(client, "\n".join(numbered).encode())
        headers = setup["headers"]
        r = await client.get(
            f"/api/v1/model-versions/{setup['model_version_id']}", headers=headers
        )
        model_id = r.json()["ml_model_id"]
        ir = build_template("seq2seq_transformer", ModelTask.seq2seq, PARAMS).model_dump()
        next(n for n in ir["nodes"] if n["id"] == "tgt_emb")["params"]["num_embeddings"] = 12
        r = await client.put(f"/api/v1/models/{model_id}/ir", json={"ir": ir}, headers=headers)
        assert r.status_code in (200, 201), r.text
        setup["model_version_id"] = r.json()["id"]

        run, _series = await train(client, setup, {"epochs": 1, "batch_size": 32})
        deployment = await deploy(client, setup, run["id"])  # export must not fail
        ids = [4] * SRC + [2] + [0] * (TGT - 1)
        r = await predict(client, deployment, ids)
        assert r.status_code == 200, r.text
        ids[SRC + 1] = 14  # in the source table, beyond the target one
        r = await predict(client, deployment, ids)
        assert r.status_code == 422, r.text

        engine, sessions = _sessions()
        async with sessions() as session:
            row = await session.get(Deployment, uuid.UUID(deployment["id"]))
            assert row is not None
            assert await _baseline(session, row) is None  # not the id column
        await engine.dispose()
