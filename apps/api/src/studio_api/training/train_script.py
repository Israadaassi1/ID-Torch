'''The trainer script written into every run workspace (FR-6.3 subset,
FR-7.2 metrics contract).

Contract with the executor:
- reads ./config.json and ./data.csv, imports the model from ./model.py
- appends metric lines to $STUDIO_METRICS_FILE as JSONL:
    {"step": int, "split": "train|val|sys", "name": str, "value": float}
- writes ./outputs/best.pt, ./outputs/last.pt, ./outputs/summary.json
- prints human-readable progress to stdout
'''

TRAIN_TABULAR = r'''
import json
import math
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

CONFIG = json.load(open("config.json"))
METRICS_PATH = os.environ.get("STUDIO_METRICS_FILE", "metrics.jsonl")


def emit(step, split, name, value):
    with open(METRICS_PATH, "a") as fh:
        fh.write(json.dumps({"step": step, "split": split, "name": name,
                             "value": float(value)}) + "\n")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _hash_unit(index, seed):
    import hashlib

    digest = hashlib.sha256(f"{seed}:{index}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2 ** 64


def _bucket_for_value(value, fractions):
    name = next(iter(fractions))
    cumulative = 0.0
    for name, fraction in fractions.items():
        cumulative += fraction
        if value < cumulative:
            return name
    return name


def _split_for_index(index, seed, fractions):
    return _bucket_for_value(_hash_unit(index, seed), fractions)


def _stratified_splits(labels, seed, fractions):
    # Mirrors studio_api/datasets/splits.py::stratified_splits exactly.
    # Ordering within a label group reuses _hash_unit (tie-broken by index),
    # and position j of m scores (j + 0.5) / m so a single-row class lands
    # in whichever split covers the middle rather than always the first.
    groups = {}
    for index, label in enumerate(labels):
        groups.setdefault(str(label), []).append(index)
    assignment = [""] * len(labels)
    for indices in groups.values():
        ordered = sorted(indices, key=lambda i: (_hash_unit(i, seed), i))
        size = len(ordered)
        for position, index in enumerate(ordered):
            assignment[index] = _bucket_for_value((position + 0.5) / size, fractions)
    return assignment


def _split_indices(n, seed, val_fraction, splits_cfg, labels=None):
    # Real splits (R4.4): a dataset version created via "create splits"
    # carries {seed, fractions, strategy} metadata that must determine every
    # row's bucket deterministically — this mirrors
    # studio_api/datasets/splits.py exactly (tests/test_splits.py
    # cross-checks the two copies, since this script can import nothing from
    # studio_api). No splits configured -> the original fresh-random-split
    # behavior, unchanged, for every dataset version that predates this.
    if splits_cfg:
        split_seed = splits_cfg["seed"]
        fractions = splits_cfg["fractions"]
        # Every unexpected case below fails loudly rather than falling back
        # to hashing by index. Quietly splitting differently than the user
        # configured would invalidate every metric this run reports, which
        # is far worse than a visible, fixable failure — including when the
        # strategy is simply newer than this worker.
        strategy = splits_cfg.get("strategy") or "hash_by_index"
        if strategy == "stratified":
            if labels is None or len(labels) != n:
                raise SystemExit("stratified splits need one label per row")
            buckets = _stratified_splits(labels, split_seed, fractions)
        elif strategy == "hash_by_index":
            buckets = [_split_for_index(i, split_seed, fractions) for i in range(n)]
        else:
            raise SystemExit(f"unknown split strategy {strategy!r} for this dataset version")
        train_idx = [i for i, bucket in enumerate(buckets) if bucket == "train"]
        val_idx = [i for i, bucket in enumerate(buckets) if bucket == "val"]
        if not train_idx:
            raise SystemExit("the configured splits leave no training rows for this dataset size")
        if not val_idx:
            raise SystemExit("the configured splits leave no validation rows for this dataset size")
        return train_idx, val_idx
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    n_val = max(1, int(n * val_fraction))
    return perm[n_val:], perm[:n_val]


def main():
    seed = int(CONFIG.get("seed", 42))
    set_seed(seed)
    task = CONFIG.get("task", "classification")
    label_column = CONFIG.get("label_column", "label")
    epochs = int(CONFIG.get("epochs", 5))
    batch_size = int(CONFIG.get("batch_size", 32))
    lr = float(CONFIG.get("lr", 1e-3))
    val_fraction = float(CONFIG.get("val_fraction", 0.2))

    frame = pd.read_csv("data.csv")
    if label_column not in frame.columns:
        raise SystemExit(f"label column {label_column!r} not found in dataset")
    features = frame.drop(columns=[label_column]).select_dtypes(include="number")
    if features.empty:
        raise SystemExit("dataset has no numeric feature columns")
    x = torch.tensor(features.to_numpy(dtype="float32"))

    if task == "classification":
        codes = frame[label_column].astype("category").cat.codes.to_numpy()
        y = torch.tensor(codes, dtype=torch.long)
        criterion = nn.CrossEntropyLoss()
    else:
        y = torch.tensor(frame[label_column].to_numpy(dtype="float32")).unsqueeze(1)
        criterion = nn.MSELoss()

    n = len(x)
    # Stratifying a continuous target is meaningless (every value is its own
    # class, so every group has one row); the API refuses that combination,
    # and the raw label values are what a classification task stratifies by.
    split_labels = [str(v) for v in frame[label_column].tolist()]
    train_idx, val_idx = _split_indices(
        n, seed, val_fraction, CONFIG.get("splits"), split_labels
    )
    train_idx = torch.tensor(train_idx, dtype=torch.long)
    val_idx = torch.tensor(val_idx, dtype=torch.long)
    train_loader = DataLoader(TensorDataset(x[train_idx], y[train_idx]),
                              batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(x[val_idx], y[val_idx]),
                            batch_size=batch_size)

    sys.path.insert(0, os.getcwd())
    module_name, class_name = CONFIG["entrypoint"].split(":")
    module = __import__(module_name.removesuffix(".py"))
    model = getattr(module, class_name)()
    # R2.3: GPU when available, AMP only follows it — autocast/GradScaler on
    # CPU would have no benefit and GradScaler(enabled=False) is a documented
    # no-op, so this is one code path for both, not a branch to duplicate.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    model = model.to(device)
    if os.path.exists("resume.pt"):
        model.load_state_dict(torch.load("resume.pt", map_location="cpu"))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    early_stop_patience = CONFIG.get("early_stop_patience")
    early_stop_patience = int(early_stop_patience) if early_stop_patience else None

    start_epoch = int(CONFIG.get("start_epoch", 0))
    best = None
    first_train_loss = None
    stalled_grad_epochs = 0
    epochs_without_improvement = 0
    os.makedirs("outputs", exist_ok=True)
    for epoch in range(start_epoch + 1, epochs + 1):
        started = time.time()
        model.train()
        total, count = 0.0, 0
        grad_norm_total, grad_norm_batches = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(xb), yb)
            scaler.scale(loss).backward()
            # Unscale before measuring/clipping: under AMP the accumulated
            # gradients are scaled by GradScaler's loss-scale factor, and
            # measuring them un-unscaled would make grad_norm (and R2.2's
            # divergence thresholds against it) meaningless.
            scaler.unscale_(optimizer)
            grad_norm_total += float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
            )
            grad_norm_batches += 1
            scaler.step(optimizer)
            scaler.update()
            total += float(loss) * len(xb)
            count += len(xb)
        train_loss = total / max(count, 1)
        avg_grad_norm = grad_norm_total / max(grad_norm_batches, 1)
        train_elapsed = time.time() - started
        emit(epoch, "train", "loss", train_loss)
        emit(epoch, "sys", "grad_norm", avg_grad_norm)
        emit(epoch, "sys", "lr", optimizer.param_groups[0]["lr"])
        emit(epoch, "sys", "throughput", count / max(train_elapsed, 1e-6))
        if device.type == "cuda":
            emit(epoch, "sys", "gpu_memory_mb",
                 torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            torch.cuda.reset_peak_memory_stats(device)

        # Divergence detection (FR-7.4): fail with a message the debugger's
        # rule-based classifier (training/debugger.py's _RULES) already
        # recognizes, so a diverged run gets the same diagnosis and
        # applyable-fix pipeline as any other training crash.
        if math.isnan(train_loss) or math.isinf(train_loss):
            raise SystemExit(f"training diverged: loss is nan/inf at epoch {epoch}")
        if first_train_loss is None:
            first_train_loss = train_loss
        elif first_train_loss > 0 and train_loss > first_train_loss * 10:
            raise SystemExit(
                f"training diverged: loss exploded to {train_loss:.4f}, more than "
                f"10x the initial loss {first_train_loss:.4f} (epoch {epoch})"
            )
        if avg_grad_norm < 1e-7:
            stalled_grad_epochs += 1
            if stalled_grad_epochs >= 3:
                raise SystemExit(
                    f"training stalled: grad_norm=0.0000 for {stalled_grad_epochs} "
                    f"consecutive epochs (epoch {epoch})"
                )
        else:
            stalled_grad_epochs = 0

        model.eval()
        vtotal, vcount, correct = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                vtotal += float(criterion(out, yb)) * len(xb)
                vcount += len(xb)
                if task == "classification":
                    correct += int((out.argmax(dim=1) == yb).sum())
        val_loss = vtotal / max(vcount, 1)
        emit(epoch, "val", "loss", val_loss)
        headline = ("accuracy", correct / max(vcount, 1)) if task == "classification" \
            else ("mse", val_loss)
        emit(epoch, "val", headline[0], headline[1])
        emit(epoch, "sys", "epoch_seconds", time.time() - started)

        score = headline[1] if task == "classification" else -val_loss
        if best is None or score > best["score"]:
            best = {"score": score, "name": f"val_{headline[0]}",
                    "value": float(headline[1]), "step": epoch}
            torch.save(model.state_dict(), "outputs/best.pt")
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        torch.save(model.state_dict(), "outputs/last.pt")
        emit(epoch, "sys", "epochs_without_improvement", epochs_without_improvement)
        print(f"epoch {epoch}/{epochs} train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} val_{headline[0]}={headline[1]:.4f}",
              flush=True)

        if early_stop_patience is not None and epochs_without_improvement >= early_stop_patience:
            print(f"early stopping: no improvement for {epochs_without_improvement} "
                  f"epochs (patience={early_stop_patience})", flush=True)
            break

    with open("outputs/summary.json", "w") as fh:
        payload = {"best": {k: best[k] for k in ("name", "value", "step", "score")}} \
            if best is not None else {"best": None}
        json.dump(payload, fh)
    print("training complete", flush=True)


if __name__ == "__main__":
    main()
'''

# Image classification (FR-6.3 subset). Contract with the executor:
# reads ./config.json (adds input_shape [C,H,W] and classes: list[str]) and
# an already-extracted ./images/<class>/<file> tree (folder-per-class, per
# datasets/ingest.py's zip convention) — same metrics/checkpoint contract
# as TRAIN_TABULAR (including resume.pt / start_epoch).
TRAIN_IMAGE = r'''
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

CONFIG = json.load(open("config.json"))
METRICS_PATH = os.environ.get("STUDIO_METRICS_FILE", "metrics.jsonl")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}


def emit(step, split, name, value):
    with open(METRICS_PATH, "a") as fh:
        fh.write(json.dumps({"step": step, "split": split, "name": name,
                             "value": float(value)}) + "\n")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _hash_unit(index, seed):
    import hashlib

    digest = hashlib.sha256(f"{seed}:{index}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2 ** 64


def _bucket_for_value(value, fractions):
    name = next(iter(fractions))
    cumulative = 0.0
    for name, fraction in fractions.items():
        cumulative += fraction
        if value < cumulative:
            return name
    return name


def _split_for_index(index, seed, fractions):
    return _bucket_for_value(_hash_unit(index, seed), fractions)


def _stratified_splits(labels, seed, fractions):
    # Mirrors studio_api/datasets/splits.py::stratified_splits exactly.
    # Ordering within a label group reuses _hash_unit (tie-broken by index),
    # and position j of m scores (j + 0.5) / m so a single-row class lands
    # in whichever split covers the middle rather than always the first.
    groups = {}
    for index, label in enumerate(labels):
        groups.setdefault(str(label), []).append(index)
    assignment = [""] * len(labels)
    for indices in groups.values():
        ordered = sorted(indices, key=lambda i: (_hash_unit(i, seed), i))
        size = len(ordered)
        for position, index in enumerate(ordered):
            assignment[index] = _bucket_for_value((position + 0.5) / size, fractions)
    return assignment


def _split_indices(n, seed, val_fraction, splits_cfg, labels=None):
    # Real splits (R4.4): a dataset version created via "create splits"
    # carries {seed, fractions, strategy} metadata that must determine every
    # row's bucket deterministically — this mirrors
    # studio_api/datasets/splits.py exactly (tests/test_splits.py
    # cross-checks the two copies, since this script can import nothing from
    # studio_api). No splits configured -> the original fresh-random-split
    # behavior, unchanged, for every dataset version that predates this.
    if splits_cfg:
        split_seed = splits_cfg["seed"]
        fractions = splits_cfg["fractions"]
        # Every unexpected case below fails loudly rather than falling back
        # to hashing by index. Quietly splitting differently than the user
        # configured would invalidate every metric this run reports, which
        # is far worse than a visible, fixable failure — including when the
        # strategy is simply newer than this worker.
        strategy = splits_cfg.get("strategy") or "hash_by_index"
        if strategy == "stratified":
            if labels is None or len(labels) != n:
                raise SystemExit("stratified splits need one label per row")
            buckets = _stratified_splits(labels, split_seed, fractions)
        elif strategy == "hash_by_index":
            buckets = [_split_for_index(i, split_seed, fractions) for i in range(n)]
        else:
            raise SystemExit(f"unknown split strategy {strategy!r} for this dataset version")
        train_idx = [i for i, bucket in enumerate(buckets) if bucket == "train"]
        val_idx = [i for i, bucket in enumerate(buckets) if bucket == "val"]
        if not train_idx:
            raise SystemExit("the configured splits leave no training rows for this dataset size")
        if not val_idx:
            raise SystemExit("the configured splits leave no validation rows for this dataset size")
        return train_idx, val_idx
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    n_val = max(1, int(n * val_fraction))
    return perm[n_val:], perm[:n_val]


class ImageFolderDataset(Dataset):
    def __init__(self, root, classes, shape):
        self.channels, self.height, self.width = shape
        self.class_index = {name: i for i, name in enumerate(classes)}
        self.items = []
        for class_dir in sorted(Path(root).iterdir()):
            if not class_dir.is_dir() or class_dir.name not in self.class_index:
                continue
            for path in sorted(class_dir.iterdir()):
                if path.suffix.lower() in IMAGE_EXTENSIONS:
                    self.items.append((path, self.class_index[class_dir.name]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        mode = "L" if self.channels == 1 else "RGB"
        image = Image.open(path).convert(mode).resize((self.width, self.height))
        array = np.asarray(image, dtype="float32") / 255.0
        if self.channels == 1:
            array = array[None, :, :]
        else:
            array = array.transpose(2, 0, 1)
        return torch.from_numpy(array.copy()), label


def main():
    seed = int(CONFIG.get("seed", 42))
    set_seed(seed)
    epochs = int(CONFIG.get("epochs", 5))
    batch_size = int(CONFIG.get("batch_size", 32))
    lr = float(CONFIG.get("lr", 1e-3))
    val_fraction = float(CONFIG.get("val_fraction", 0.2))
    shape = CONFIG.get("input_shape") or [3, 32, 32]
    classes = CONFIG.get("classes") or []
    if not classes:
        raise SystemExit("no classes found for this dataset")

    dataset = ImageFolderDataset("images", classes, shape)
    if len(dataset) == 0:
        raise SystemExit("no images found under the extracted dataset")

    n = len(dataset)
    # The folder-per-class label of every item, in the dataset's own index
    # order — the order _split_indices buckets against.
    split_labels = [str(label) for _path, label in dataset.items]
    train_idx, val_idx = _split_indices(
        n, seed, val_fraction, CONFIG.get("splits"), split_labels
    )
    train_loader = DataLoader(
        torch.utils.data.Subset(dataset, train_idx), batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(torch.utils.data.Subset(dataset, val_idx), batch_size=batch_size)

    sys.path.insert(0, os.getcwd())
    module_name, class_name = CONFIG["entrypoint"].split(":")
    module = __import__(module_name.removesuffix(".py"))
    model = getattr(module, class_name)()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    model = model.to(device)
    if os.path.exists("resume.pt"):
        model.load_state_dict(torch.load("resume.pt", map_location="cpu"))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    early_stop_patience = CONFIG.get("early_stop_patience")
    early_stop_patience = int(early_stop_patience) if early_stop_patience else None

    start_epoch = int(CONFIG.get("start_epoch", 0))
    best = None
    first_train_loss = None
    stalled_grad_epochs = 0
    epochs_without_improvement = 0
    os.makedirs("outputs", exist_ok=True)
    for epoch in range(start_epoch + 1, epochs + 1):
        started = time.time()
        model.train()
        total, count = 0.0, 0
        grad_norm_total, grad_norm_batches = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm_total += float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
            )
            grad_norm_batches += 1
            scaler.step(optimizer)
            scaler.update()
            total += float(loss) * len(xb)
            count += len(xb)
        train_loss = total / max(count, 1)
        avg_grad_norm = grad_norm_total / max(grad_norm_batches, 1)
        train_elapsed = time.time() - started
        emit(epoch, "train", "loss", train_loss)
        emit(epoch, "sys", "grad_norm", avg_grad_norm)
        emit(epoch, "sys", "lr", optimizer.param_groups[0]["lr"])
        emit(epoch, "sys", "throughput", count / max(train_elapsed, 1e-6))
        if device.type == "cuda":
            emit(epoch, "sys", "gpu_memory_mb",
                 torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            torch.cuda.reset_peak_memory_stats(device)

        # Divergence detection (FR-7.4): fail with a message the debugger's
        # rule-based classifier (training/debugger.py's _RULES) already
        # recognizes, so a diverged run gets the same diagnosis and
        # applyable-fix pipeline as any other training crash.
        if math.isnan(train_loss) or math.isinf(train_loss):
            raise SystemExit(f"training diverged: loss is nan/inf at epoch {epoch}")
        if first_train_loss is None:
            first_train_loss = train_loss
        elif first_train_loss > 0 and train_loss > first_train_loss * 10:
            raise SystemExit(
                f"training diverged: loss exploded to {train_loss:.4f}, more than "
                f"10x the initial loss {first_train_loss:.4f} (epoch {epoch})"
            )
        if avg_grad_norm < 1e-7:
            stalled_grad_epochs += 1
            if stalled_grad_epochs >= 3:
                raise SystemExit(
                    f"training stalled: grad_norm=0.0000 for {stalled_grad_epochs} "
                    f"consecutive epochs (epoch {epoch})"
                )
        else:
            stalled_grad_epochs = 0

        model.eval()
        vtotal, vcount, correct = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                vtotal += float(criterion(out, yb)) * len(xb)
                vcount += len(xb)
                correct += int((out.argmax(dim=1) == yb).sum())
        val_loss = vtotal / max(vcount, 1)
        emit(epoch, "val", "loss", val_loss)
        val_accuracy = correct / max(vcount, 1)
        emit(epoch, "val", "accuracy", val_accuracy)
        emit(epoch, "sys", "epoch_seconds", time.time() - started)

        score = val_accuracy
        if best is None or score > best["score"]:
            best = {"score": score, "name": "val_accuracy", "value": float(val_accuracy),
                    "step": epoch}
            torch.save(model.state_dict(), "outputs/best.pt")
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        torch.save(model.state_dict(), "outputs/last.pt")
        emit(epoch, "sys", "epochs_without_improvement", epochs_without_improvement)
        print(f"epoch {epoch}/{epochs} train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} val_accuracy={val_accuracy:.4f}", flush=True)

        if early_stop_patience is not None and epochs_without_improvement >= early_stop_patience:
            print(f"early stopping: no improvement for {epochs_without_improvement} "
                  f"epochs (patience={early_stop_patience})", flush=True)
            break

    with open("outputs/summary.json", "w") as fh:
        payload = {"best": {k: best[k] for k in ("name", "value", "step", "score")}} \
            if best is not None else {"best": None}
        json.dump(payload, fh)
    print("training complete", flush=True)


if __name__ == "__main__":
    main()
'''

# Text classification (FR-6.3 subset, FR-11.3 groundwork). Contract with
# the executor: reads ./config.json (adds seq_len, vocab_size) and
# ./data.jsonl ({"text": ..., "label": ...} per line, per datasets/ingest.py's
# JSONL convention) — same metrics/checkpoint/resume contract as the other
# trainers, PLUS ./outputs/vocab.json (tokenizer vocab + label order), since
# unlike tabular/image, text can't be re-encoded consistently without it.
TRAIN_TEXT = r'''
import json
import math
import os
import random
import re
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

CONFIG = json.load(open("config.json"))
METRICS_PATH = os.environ.get("STUDIO_METRICS_FILE", "metrics.jsonl")
PAD, UNK = 0, 1


def emit(step, split, name, value):
    with open(METRICS_PATH, "a") as fh:
        fh.write(json.dumps({"step": step, "split": split, "name": name,
                             "value": float(value)}) + "\n")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _hash_unit(index, seed):
    import hashlib

    digest = hashlib.sha256(f"{seed}:{index}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2 ** 64


def _bucket_for_value(value, fractions):
    name = next(iter(fractions))
    cumulative = 0.0
    for name, fraction in fractions.items():
        cumulative += fraction
        if value < cumulative:
            return name
    return name


def _split_for_index(index, seed, fractions):
    return _bucket_for_value(_hash_unit(index, seed), fractions)


def _stratified_splits(labels, seed, fractions):
    # Mirrors studio_api/datasets/splits.py::stratified_splits exactly.
    # Ordering within a label group reuses _hash_unit (tie-broken by index),
    # and position j of m scores (j + 0.5) / m so a single-row class lands
    # in whichever split covers the middle rather than always the first.
    groups = {}
    for index, label in enumerate(labels):
        groups.setdefault(str(label), []).append(index)
    assignment = [""] * len(labels)
    for indices in groups.values():
        ordered = sorted(indices, key=lambda i: (_hash_unit(i, seed), i))
        size = len(ordered)
        for position, index in enumerate(ordered):
            assignment[index] = _bucket_for_value((position + 0.5) / size, fractions)
    return assignment


def _split_indices(n, seed, val_fraction, splits_cfg, labels=None):
    # Real splits (R4.4): a dataset version created via "create splits"
    # carries {seed, fractions, strategy} metadata that must determine every
    # row's bucket deterministically — this mirrors
    # studio_api/datasets/splits.py exactly (tests/test_splits.py
    # cross-checks the two copies, since this script can import nothing from
    # studio_api). No splits configured -> the original fresh-random-split
    # behavior, unchanged, for every dataset version that predates this.
    if splits_cfg:
        split_seed = splits_cfg["seed"]
        fractions = splits_cfg["fractions"]
        # Every unexpected case below fails loudly rather than falling back
        # to hashing by index. Quietly splitting differently than the user
        # configured would invalidate every metric this run reports, which
        # is far worse than a visible, fixable failure — including when the
        # strategy is simply newer than this worker.
        strategy = splits_cfg.get("strategy") or "hash_by_index"
        if strategy == "stratified":
            if labels is None or len(labels) != n:
                raise SystemExit("stratified splits need one label per row")
            buckets = _stratified_splits(labels, split_seed, fractions)
        elif strategy == "hash_by_index":
            buckets = [_split_for_index(i, split_seed, fractions) for i in range(n)]
        else:
            raise SystemExit(f"unknown split strategy {strategy!r} for this dataset version")
        train_idx = [i for i, bucket in enumerate(buckets) if bucket == "train"]
        val_idx = [i for i, bucket in enumerate(buckets) if bucket == "val"]
        if not train_idx:
            raise SystemExit("the configured splits leave no training rows for this dataset size")
        if not val_idx:
            raise SystemExit("the configured splits leave no validation rows for this dataset size")
        return train_idx, val_idx
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    n_val = max(1, int(n * val_fraction))
    return perm[n_val:], perm[:n_val]


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def build_vocab(texts, max_size):
    counts = {}
    for text in texts:
        for tok in tokenize(text):
            counts[tok] = counts.get(tok, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for tok, _count in ranked:
        if len(vocab) >= max_size:
            break
        if tok not in vocab:
            vocab[tok] = len(vocab)
    return vocab


def encode(text, vocab, seq_len):
    ids = [vocab.get(tok, UNK) for tok in tokenize(text)][:seq_len]
    ids += [PAD] * (seq_len - len(ids))
    return ids


def main():
    seed = int(CONFIG.get("seed", 42))
    set_seed(seed)
    epochs = int(CONFIG.get("epochs", 5))
    batch_size = int(CONFIG.get("batch_size", 32))
    lr = float(CONFIG.get("lr", 1e-3))
    val_fraction = float(CONFIG.get("val_fraction", 0.2))
    seq_len = int(CONFIG["seq_len"])
    vocab_size = int(CONFIG["vocab_size"])

    records = []
    with open("data.jsonl", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        raise SystemExit("dataset has no records")
    for rec in records:
        if "text" not in rec or "label" not in rec:
            raise SystemExit("each record must have 'text' and 'label' fields")

    texts = [str(r["text"]) for r in records]
    raw_labels = [r["label"] for r in records]

    if os.path.exists("resume_vocab.json"):
        state = json.load(open("resume_vocab.json"))
        vocab, classes = state["vocab"], state["classes"]
    else:
        vocab = build_vocab(texts, vocab_size)
        classes = sorted({str(v) for v in raw_labels})
    class_index = {c: i for i, c in enumerate(classes)}
    y = torch.tensor([class_index[str(v)] for v in raw_labels], dtype=torch.long)
    x = torch.tensor([encode(t, vocab, seq_len) for t in texts], dtype=torch.long)

    n = len(x)
    split_labels = [str(v) for v in raw_labels]
    train_idx, val_idx = _split_indices(
        n, seed, val_fraction, CONFIG.get("splits"), split_labels
    )
    train_idx = torch.tensor(train_idx, dtype=torch.long)
    val_idx = torch.tensor(val_idx, dtype=torch.long)
    train_loader = DataLoader(TensorDataset(x[train_idx], y[train_idx]),
                              batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(x[val_idx], y[val_idx]), batch_size=batch_size)

    sys.path.insert(0, os.getcwd())
    module_name, class_name = CONFIG["entrypoint"].split(":")
    module = __import__(module_name.removesuffix(".py"))
    model = getattr(module, class_name)()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    model = model.to(device)
    if os.path.exists("resume.pt"):
        model.load_state_dict(torch.load("resume.pt", map_location="cpu"))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    early_stop_patience = CONFIG.get("early_stop_patience")
    early_stop_patience = int(early_stop_patience) if early_stop_patience else None

    start_epoch = int(CONFIG.get("start_epoch", 0))
    best = None
    first_train_loss = None
    stalled_grad_epochs = 0
    epochs_without_improvement = 0
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/vocab.json", "w") as fh:
        json.dump({"vocab": vocab, "classes": classes, "seq_len": seq_len}, fh)

    for epoch in range(start_epoch + 1, epochs + 1):
        started = time.time()
        model.train()
        total, count = 0.0, 0
        grad_norm_total, grad_norm_batches = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm_total += float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
            )
            grad_norm_batches += 1
            scaler.step(optimizer)
            scaler.update()
            total += float(loss) * len(xb)
            count += len(xb)
        train_loss = total / max(count, 1)
        avg_grad_norm = grad_norm_total / max(grad_norm_batches, 1)
        train_elapsed = time.time() - started
        emit(epoch, "train", "loss", train_loss)
        emit(epoch, "sys", "grad_norm", avg_grad_norm)
        emit(epoch, "sys", "lr", optimizer.param_groups[0]["lr"])
        emit(epoch, "sys", "throughput", count / max(train_elapsed, 1e-6))
        if device.type == "cuda":
            emit(epoch, "sys", "gpu_memory_mb",
                 torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            torch.cuda.reset_peak_memory_stats(device)

        # Divergence detection (FR-7.4): fail with a message the debugger's
        # rule-based classifier (training/debugger.py's _RULES) already
        # recognizes, so a diverged run gets the same diagnosis and
        # applyable-fix pipeline as any other training crash.
        if math.isnan(train_loss) or math.isinf(train_loss):
            raise SystemExit(f"training diverged: loss is nan/inf at epoch {epoch}")
        if first_train_loss is None:
            first_train_loss = train_loss
        elif first_train_loss > 0 and train_loss > first_train_loss * 10:
            raise SystemExit(
                f"training diverged: loss exploded to {train_loss:.4f}, more than "
                f"10x the initial loss {first_train_loss:.4f} (epoch {epoch})"
            )
        if avg_grad_norm < 1e-7:
            stalled_grad_epochs += 1
            if stalled_grad_epochs >= 3:
                raise SystemExit(
                    f"training stalled: grad_norm=0.0000 for {stalled_grad_epochs} "
                    f"consecutive epochs (epoch {epoch})"
                )
        else:
            stalled_grad_epochs = 0

        model.eval()
        vtotal, vcount, correct = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                vtotal += float(criterion(out, yb)) * len(xb)
                vcount += len(xb)
                correct += int((out.argmax(dim=1) == yb).sum())
        val_loss = vtotal / max(vcount, 1)
        emit(epoch, "val", "loss", val_loss)
        val_accuracy = correct / max(vcount, 1)
        emit(epoch, "val", "accuracy", val_accuracy)
        emit(epoch, "sys", "epoch_seconds", time.time() - started)

        score = val_accuracy
        if best is None or score > best["score"]:
            best = {"score": score, "name": "val_accuracy", "value": float(val_accuracy),
                    "step": epoch}
            torch.save(model.state_dict(), "outputs/best.pt")
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        torch.save(model.state_dict(), "outputs/last.pt")
        emit(epoch, "sys", "epochs_without_improvement", epochs_without_improvement)
        print(f"epoch {epoch}/{epochs} train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} val_accuracy={val_accuracy:.4f}", flush=True)

        if early_stop_patience is not None and epochs_without_improvement >= early_stop_patience:
            print(f"early stopping: no improvement for {epochs_without_improvement} "
                  f"epochs (patience={early_stop_patience})", flush=True)
            break

    with open("outputs/summary.json", "w") as fh:
        payload = {"best": {k: best[k] for k in ("name", "value", "step", "score")}} \
            if best is not None else {"best": None}
        json.dump(payload, fh)
    print("training complete", flush=True)


if __name__ == "__main__":
    main()
'''
