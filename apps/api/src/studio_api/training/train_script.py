'''The trainer script written into every run workspace (FR-6.3 subset,
FR-7.2 metrics contract).

Contract with the executor:
- reads ./config.json and ./data.csv, imports the model from ./model.py
- appends metric lines to $STUDIO_METRICS_FILE as JSONL:
    {"step": int, "split": "train|val|sys", "name": str, "value": float}
- first of all deletes ./studio_waiting, before an import a workspace file could
  shadow: that is how a queued run is seen to have started
- with config "report_memory", writes its peak memory to ./studio_memory.json
  with each epoch's metrics
- with config "record_environment", writes ./studio_environment.json (Python
  version and installed packages) before the model is imported
- overwrites ./studio_progress.json about once a second within an epoch, for
  the live view only: {"epoch", "step", "steps", "loss", "samples_per_second",
  "eta_seconds"} and "gpu_utilization" where it can be read
- writes ./outputs/best.pt, ./outputs/last.pt, ./outputs/optimizer.pt,
  ./outputs/summary.json
- resuming: reads ./resume.pt and, if present, ./resume_optimizer.pt, which
  then decides the weights and epoch; config "best_metric" is used without it
- a model with a PretrainedBackbone layer: reads ./pretrained_<name>.pth on the
  first launch, and stops if it is missing
- prints human-readable progress to stdout
'''

from studio_api.training.audio_features import AUDIO_FEATURES_SOURCE
from studio_api.training.environment import ENVIRONMENT_SOURCE
from studio_api.training.seq2seq_text import SEQ2SEQ_SOURCE

# Checkpointing shared by every trainer (spliced into each script, which can
# import nothing from studio_api).
_CHECKPOINTING = r'''
PENDING = []  # this epoch's metric rows, held until its checkpoint is on disk
PROGRESS_SECONDS = 1.0
_reported = time.monotonic()


def report_progress(epoch, step, steps, total, count, started):
    # For the live view only: one file, overwritten, that nothing depends on.
    global _reported
    now = time.monotonic()
    if now - _reported < PROGRESS_SECONDS:
        return
    _reported = now
    elapsed = max(time.time() - started, 1e-6)
    loss = total / max(count, 1)
    row = {"epoch": epoch, "step": step, "steps": steps,
           "loss": loss if math.isfinite(loss) else None,
           "samples_per_second": count / elapsed,
           "eta_seconds": elapsed / step * (steps - step)}
    if torch.cuda.is_available():
        try:  # needs pynvml, which not every image has
            row["gpu_utilization"] = torch.cuda.utilization()
        except Exception:
            pass
    try:
        with open("studio_progress.json", "w") as fh:
            json.dump(row, fh)
    except OSError:
        pass


def emit(step, split, name, value):
    if math.isfinite(float(value)):  # NaN is not JSON
        PENDING.append({"step": step, "split": split, "name": name, "value": float(value)})


def flush_metrics():
    report_memory()  # first: whoever sees these metrics sees the figure too
    # One write, so a kill cannot leave half an epoch's rows behind.
    with open(METRICS_PATH, "a") as fh:
        fh.write("".join(json.dumps(row) + "\n" for row in PENDING))
    PENDING.clear()


def atomic_save(value, path):
    torch.save(value, path + ".tmp")
    os.replace(path + ".tmp", path)


def atomic_json(value, path):
    with open(path + ".tmp", "w") as fh:
        json.dump(value, fh)
    os.replace(path + ".tmp", path)


def cpu_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def write_checkpoints(model, best_model):
    if best_model is not None:
        atomic_save(best_model, "outputs/best.pt")
    atomic_save(model.state_dict(), "outputs/last.pt")


def save_checkpoint(model, optimizer, scaler, progress):
    # A pause kills this process anywhere, and whatever is in outputs/ is then
    # uploaded. So the order is: (1) optimizer.pt, the commit point, holding
    # all a resume needs (weights, best weights, this epoch's metric rows);
    # (2) best.pt and last.pt, copies that resume_progress can rewrite from it;
    # (3) the metrics, last, so the run's chart is never ahead of the state.
    atomic_save({**progress, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scaler": scaler.state_dict(), "metrics": list(PENDING)},
                "outputs/optimizer.pt")
    write_checkpoints(model, progress["best_model"])
    flush_metrics()


def load_pretrained(model):
    # The class is in the user's model.py (studio_ir/backbones.py wrote it).
    for layer, module in model.named_modules():
        if type(module).__name__ != "PretrainedBackbone":
            continue
        path = f"pretrained_{module.name}.pth"
        if not os.path.exists(path):  # never train from random weights unnoticed
            raise SystemExit(f"no pretrained weights for {module.name!r} (layer {layer!r})")
        state = torch.load(path, map_location="cpu", weights_only=True)
        module.net.load_state_dict({k: v for k, v in state.items() if not k.startswith("fc.")})
        print(f"{layer}: starting from the ImageNet weights of {module.name}", flush=True)


def resume_progress(model, optimizer, scaler, lr, use_amp):
    """Where to carry on from: the beginning, unless this run was paused."""
    os.makedirs("outputs", exist_ok=True)
    start = int(CONFIG.get("start_epoch", 0))
    progress = {"epoch": start, "best": None, "best_model": None, "best_unknown": False,
                "first_train_loss": None, "stalled_grad_epochs": 0,
                "epochs_without_improvement": 0}
    if not os.path.exists("resume_optimizer.pt"):
        if os.path.exists("resume.pt"):
            # Paused by a trainer that saved no progress. Unless told the best
            # score so far, never write best.pt: it could replace a better one.
            progress["best"] = CONFIG.get("best_metric")
            progress["best_unknown"] = progress["best"] is None
        else:
            load_pretrained(model)
        return progress
    state = torch.load("resume_optimizer.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    for group in optimizer.param_groups:
        group["lr"] = lr  # the config decides lr, not the saved state
    if use_amp and state["scaler"]:
        scaler.load_state_dict(state["scaler"])
    progress.update({key: state[key] for key in progress})
    write_checkpoints(model, progress["best_model"])
    if start < state["epoch"]:  # killed before that epoch's metrics were reported
        PENDING.extend(state["metrics"])
        flush_metrics()
    return progress
''' + ENVIRONMENT_SOURCE

TRAIN_TABULAR = r'''
import os; os.path.exists("studio_waiting") and os.unlink("studio_waiting")  # first: see executor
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


''' + _CHECKPOINTING + r'''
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

    # The loss of a model that ignores its input (uniform guess, or always the
    # mean). Both health checks below are judged against it.
    chance_loss = math.log(max(int(y.max()) + 1, 2)) if task == "classification" \
        else max(float(y[train_idx].var(unbiased=False)), 1e-6)
    progress = resume_progress(model, optimizer, scaler, lr, use_amp)
    start_epoch = progress["epoch"]
    best, best_model = progress["best"], progress["best_model"]
    best_unknown = progress["best_unknown"]
    first_train_loss = progress["first_train_loss"]
    stalled_grad_epochs = progress["stalled_grad_epochs"]
    epochs_without_improvement = progress["epochs_without_improvement"]
    for epoch in range(start_epoch + 1, epochs + 1):
        started = time.time()
        model.train()
        total, count = 0.0, 0
        grad_norm_total, grad_norm_batches = 0.0, 0
        for step, (xb, yb) in enumerate(train_loader, 1):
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
            report_progress(epoch, step, len(train_loader), total, count, started)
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
            flush_metrics()
            raise SystemExit(f"training diverged: loss is nan/inf at epoch {epoch}")
        if first_train_loss is None:
            first_train_loss = train_loss
        # Also worse than chance: 10x of a near-zero loss is still just wobble.
        elif train_loss > max(first_train_loss * 10, chance_loss):
            flush_metrics()
            raise SystemExit(
                f"training diverged: loss exploded to {train_loss:.4f}, more than "
                f"10x the initial loss {first_train_loss:.4f} (epoch {epoch})"
            )
        # No gradient at ~zero loss is convergence, not a dead network.
        if avg_grad_norm < 1e-7 and train_loss > 0.01 * chance_loss:
            stalled_grad_epochs += 1
            if stalled_grad_epochs >= 3:
                flush_metrics()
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
        if not math.isfinite(val_loss):
            flush_metrics()
            readable = all(bool(torch.isfinite(part.float()).all())
                           for batch in val_loader for part in batch)
            raise SystemExit(
                f"training diverged: validation loss is nan/inf at epoch {epoch} "
                + ("(the data is finite: the model's outputs overflowed)" if readable else
                   "(look for missing or infinite values in the validation rows)")
            )
        emit(epoch, "val", "loss", val_loss)
        headline = ("accuracy", correct / max(vcount, 1)) if task == "classification" \
            else ("mse", val_loss)
        emit(epoch, "val", headline[0], headline[1])
        emit(epoch, "sys", "epoch_seconds", time.time() - started)

        score = headline[1] if task == "classification" else -val_loss
        if best_unknown:
            pass  # see resume_progress
        elif best is None or score > best["score"]:
            best = {"score": score, "name": f"val_{headline[0]}",
                    "value": float(headline[1]), "step": epoch}
            best_model = cpu_state(model)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        emit(epoch, "sys", "epochs_without_improvement", epochs_without_improvement)
        save_checkpoint(model, optimizer, scaler, {
            "epoch": epoch, "best": best, "best_model": best_model, "best_unknown": best_unknown,
            "first_train_loss": first_train_loss, "stalled_grad_epochs": stalled_grad_epochs,
            "epochs_without_improvement": epochs_without_improvement})
        print(f"epoch {epoch}/{epochs} train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} val_{headline[0]}={headline[1]:.4f}",
              flush=True)

        if early_stop_patience is not None and epochs_without_improvement >= early_stop_patience:
            print(f"early stopping: no improvement for {epochs_without_improvement} "
                  f"epochs (patience={early_stop_patience})", flush=True)
            break

    payload = {"best": {k: best[k] for k in ("name", "value", "step", "score")}} \
        if best is not None else {"best": None}
    atomic_json(payload, "outputs/summary.json")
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
import os; os.path.exists("studio_waiting") and os.unlink("studio_waiting")  # first: see executor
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


''' + _CHECKPOINTING + r'''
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


class Accuracy:
    def __init__(self):
        self.correct, self.count = 0, 0

    def add(self, out, yb):
        self.correct += int((out.argmax(dim=1) == yb).sum())
        self.count += len(yb)

    def results(self):
        return {"accuracy": self.correct / max(self.count, 1)}


def objective(classes):
    """The loss; the loss of a model that has learned nothing; and what scores a
    validation pass, the first of its results being the headline."""
    return nn.CrossEntropyLoss(), math.log(max(len(classes), 2)), Accuracy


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
    criterion, chance_loss, scorer_class = objective(classes)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    early_stop_patience = CONFIG.get("early_stop_patience")
    early_stop_patience = int(early_stop_patience) if early_stop_patience else None

    # Both health checks below are judged against chance_loss (see objective).
    progress = resume_progress(model, optimizer, scaler, lr, use_amp)
    start_epoch = progress["epoch"]
    best, best_model = progress["best"], progress["best_model"]
    best_unknown = progress["best_unknown"]
    first_train_loss = progress["first_train_loss"]
    stalled_grad_epochs = progress["stalled_grad_epochs"]
    epochs_without_improvement = progress["epochs_without_improvement"]
    for epoch in range(start_epoch + 1, epochs + 1):
        started = time.time()
        model.train()
        total, count = 0.0, 0
        grad_norm_total, grad_norm_batches = 0.0, 0
        for step, (xb, yb) in enumerate(train_loader, 1):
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
            report_progress(epoch, step, len(train_loader), total, count, started)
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
            flush_metrics()
            raise SystemExit(f"training diverged: loss is nan/inf at epoch {epoch}")
        if first_train_loss is None:
            first_train_loss = train_loss
        # Also worse than chance: 10x of a near-zero loss is still just wobble.
        elif train_loss > max(first_train_loss * 10, chance_loss):
            flush_metrics()
            raise SystemExit(
                f"training diverged: loss exploded to {train_loss:.4f}, more than "
                f"10x the initial loss {first_train_loss:.4f} (epoch {epoch})"
            )
        # No gradient at ~zero loss is convergence, not a dead network.
        if avg_grad_norm < 1e-7 and train_loss > 0.01 * chance_loss:
            stalled_grad_epochs += 1
            if stalled_grad_epochs >= 3:
                flush_metrics()
                raise SystemExit(
                    f"training stalled: grad_norm=0.0000 for {stalled_grad_epochs} "
                    f"consecutive epochs (epoch {epoch})"
                )
        else:
            stalled_grad_epochs = 0

        model.eval()
        vtotal, vcount, scorer = 0.0, 0, scorer_class()
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                vtotal += float(criterion(out, yb)) * len(xb)
                vcount += len(xb)
                scorer.add(out, yb)
        val_loss = vtotal / max(vcount, 1)
        if not math.isfinite(val_loss):
            flush_metrics()
            raise SystemExit(
                f"training diverged: validation loss is nan/inf at epoch {epoch} "
                "(the data is finite: the model's outputs overflowed)"
            )
        emit(epoch, "val", "loss", val_loss)
        results = scorer.results()
        headline, score = next(iter(results.items()))
        for name, value in results.items():
            emit(epoch, "val", name, value)
        emit(epoch, "sys", "epoch_seconds", time.time() - started)

        if best_unknown:
            pass  # see resume_progress
        elif best is None or score > best["score"]:
            best = {"score": score, "name": f"val_{headline}", "value": float(score),
                    "step": epoch}
            best_model = cpu_state(model)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        emit(epoch, "sys", "epochs_without_improvement", epochs_without_improvement)
        save_checkpoint(model, optimizer, scaler, {
            "epoch": epoch, "best": best, "best_model": best_model, "best_unknown": best_unknown,
            "first_train_loss": first_train_loss, "stalled_grad_epochs": stalled_grad_epochs,
            "epochs_without_improvement": epochs_without_improvement})
        print(f"epoch {epoch}/{epochs} train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} val_{headline}={score:.4f}", flush=True)

        if early_stop_patience is not None and epochs_without_improvement >= early_stop_patience:
            print(f"early stopping: no improvement for {epochs_without_improvement} "
                  f"epochs (patience={early_stop_patience})", flush=True)
            break

    payload = {"best": {k: best[k] for k in ("name", "value", "step", "score")}} \
        if best is not None else {"best": None}
    atomic_json(payload, "outputs/summary.json")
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
import os; os.path.exists("studio_waiting") and os.unlink("studio_waiting")  # first: see executor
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


''' + _CHECKPOINTING + r'''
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

    # The loss of a uniform guess. Both health checks below are judged against it.
    chance_loss = math.log(max(len(classes), 2))
    progress = resume_progress(model, optimizer, scaler, lr, use_amp)
    start_epoch = progress["epoch"]
    best, best_model = progress["best"], progress["best_model"]
    best_unknown = progress["best_unknown"]
    first_train_loss = progress["first_train_loss"]
    stalled_grad_epochs = progress["stalled_grad_epochs"]
    epochs_without_improvement = progress["epochs_without_improvement"]
    atomic_json({"vocab": vocab, "classes": classes, "seq_len": seq_len}, "outputs/vocab.json")

    for epoch in range(start_epoch + 1, epochs + 1):
        started = time.time()
        model.train()
        total, count = 0.0, 0
        grad_norm_total, grad_norm_batches = 0.0, 0
        for step, (xb, yb) in enumerate(train_loader, 1):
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
            report_progress(epoch, step, len(train_loader), total, count, started)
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
            flush_metrics()
            raise SystemExit(f"training diverged: loss is nan/inf at epoch {epoch}")
        if first_train_loss is None:
            first_train_loss = train_loss
        # Also worse than chance: 10x of a near-zero loss is still just wobble.
        elif train_loss > max(first_train_loss * 10, chance_loss):
            flush_metrics()
            raise SystemExit(
                f"training diverged: loss exploded to {train_loss:.4f}, more than "
                f"10x the initial loss {first_train_loss:.4f} (epoch {epoch})"
            )
        # No gradient at ~zero loss is convergence, not a dead network.
        if avg_grad_norm < 1e-7 and train_loss > 0.01 * chance_loss:
            stalled_grad_epochs += 1
            if stalled_grad_epochs >= 3:
                flush_metrics()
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
        if not math.isfinite(val_loss):
            flush_metrics()
            raise SystemExit(
                f"training diverged: validation loss is nan/inf at epoch {epoch} "
                "(the data is finite: the model's outputs overflowed)"
            )
        emit(epoch, "val", "loss", val_loss)
        val_accuracy = correct / max(vcount, 1)
        emit(epoch, "val", "accuracy", val_accuracy)
        emit(epoch, "sys", "epoch_seconds", time.time() - started)

        score = val_accuracy
        if best_unknown:
            pass  # see resume_progress
        elif best is None or score > best["score"]:
            best = {"score": score, "name": "val_accuracy", "value": float(val_accuracy),
                    "step": epoch}
            best_model = cpu_state(model)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        emit(epoch, "sys", "epochs_without_improvement", epochs_without_improvement)
        save_checkpoint(model, optimizer, scaler, {
            "epoch": epoch, "best": best, "best_model": best_model, "best_unknown": best_unknown,
            "first_train_loss": first_train_loss, "stalled_grad_epochs": stalled_grad_epochs,
            "epochs_without_improvement": epochs_without_improvement})
        print(f"epoch {epoch}/{epochs} train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} val_accuracy={val_accuracy:.4f}", flush=True)

        if early_stop_patience is not None and epochs_without_improvement >= early_stop_patience:
            print(f"early stopping: no improvement for {epochs_without_improvement} "
                  f"epochs (patience={early_stop_patience})", flush=True)
            break

    payload = {"best": {k: best[k] for k in ("name", "value", "step", "score")}} \
        if best is not None else {"best": None}
    atomic_json(payload, "outputs/summary.json")
    print("training complete", flush=True)


if __name__ == "__main__":
    main()
'''



# Audio classification (R4.8). Derived from TRAIN_IMAGE rather than copied:
# the epoch loop, divergence detection, early stopping, checkpointing and
# split handling are identical, and only the dataset differs. Each anchor
# must occur exactly once, checked at import, so an edit to TRAIN_IMAGE that
# moves one fails loudly here instead of shipping a half-substituted script.
#
# Contract with the executor: ./audio/<class>/<clip>.wav (the folder-per-class
# layout _fetch_dataset_media extracts), config.json's `classes` and
# `input_shape` = [1, n_mels, frames]. The model sees a log-mel spectrogram;
# n_mels and the clip length are read off input_shape, so the model's own
# shape is the preprocessing contract (see templates.audio_classification_cnn).
# Writes ./outputs/audio_features.json, the exact recipe, so whatever serves
# this model later can rebuild the same input.
#
# PCM WAV only, decoded with the stdlib — the same line datasets/profilers.py
# draws for waveforms, for the same reason (no decoder dependency). Other
# clips are skipped and counted, never silently trained around.

_AUDIO_DATASET = r'''
AUDIO_EXTENSIONS = {".wav"}
SAMPLE_RATE = int(CONFIG.get("sample_rate", 16000))
N_FFT = 400  # 25 ms at 16 kHz
HOP = 160  # 10 ms at 16 kHz
''' + AUDIO_FEATURES_SOURCE + r'''

class AudioFolderDataset(Dataset):
    def __init__(self, root, classes, shape):
        _channels, self.n_mels, self.frames = shape
        self.bank = mel_filterbank(self.n_mels, N_FFT, SAMPLE_RATE)
        self.class_index = {name: i for i, name in enumerate(classes)}
        self.items = []
        self.skipped = []
        for class_dir in sorted(Path(root).iterdir()) if Path(root).exists() else []:
            if not class_dir.is_dir() or class_dir.name not in self.class_index:
                continue
            for path in sorted(class_dir.iterdir()):
                if path.suffix.lower() in AUDIO_EXTENSIONS and read_wav_mono(str(path)) is not None:
                    self.items.append((path, self.class_index[class_dir.name]))
                elif path.is_file():
                    self.skipped.append(path.name)
        if self.skipped:
            print(f"skipped {len(self.skipped)} clip(s) that are not PCM WAV "
                  f"(e.g. {self.skipped[0]}); convert them to WAV to train on them",
                  flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        samples, rate = read_wav_mono(str(path))
        return log_mel(resample(samples, rate, SAMPLE_RATE), self.n_mels, self.frames,
                       self.bank, N_FFT, HOP), label
'''


def _derive(base: str, replacements: list[tuple[str, str]]) -> str:
    for anchor, replacement in replacements:
        count = base.count(anchor)
        if count != 1:
            raise RuntimeError(
                f"trainer anchor occurs {count}x in the base trainer, expected 1: {anchor[:60]!r}"
            )
        base = base.replace(anchor, replacement)
    return base


_IMAGE_DATASET_START = "class ImageFolderDataset(Dataset):"
_IMAGE_DATASET_END = "        return torch.from_numpy(array.copy()), label\n"
_image_dataset = TRAIN_IMAGE[
    TRAIN_IMAGE.index(_IMAGE_DATASET_START) : TRAIN_IMAGE.index(_IMAGE_DATASET_END)
    + len(_IMAGE_DATASET_END)
]

_AUDIO_MAIN_DATASET = """\
    dataset = AudioFolderDataset("audio", classes, shape)
    if len(dataset) == 0:
        raise SystemExit("no PCM WAV clips found under the extracted dataset "
                         "(FLAC/MP3 must be converted to WAV for training)")
    os.makedirs("outputs", exist_ok=True)
    atomic_json({"feature": "log_mel", "sample_rate": SAMPLE_RATE, "n_fft": N_FFT,
                 "hop_length": HOP, "window": "hann", "center": True,
                 "n_mels": shape[1], "frames": shape[2], "mel_scale": "htk",
                 "log_offset": 1e-6, "normalization": "per_clip_standardize",
                 "classes": classes}, "outputs/audio_features.json")
"""

TRAIN_AUDIO = _derive(
    TRAIN_IMAGE,
    [
        ("from PIL import Image\n", "import wave\n"),
        ('IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}\n', ""),
        (_image_dataset, _AUDIO_DATASET.lstrip("\n")),
        ('shape = CONFIG.get("input_shape") or [3, 32, 32]',
         'shape = CONFIG.get("input_shape") or [1, 64, 101]'),
        (
            '    dataset = ImageFolderDataset("images", classes, shape)\n'
            "    if len(dataset) == 0:\n"
            '        raise SystemExit("no images found under the extracted dataset")\n',
            _AUDIO_MAIN_DATASET,
        ),
    ],
)


# Segmentation and detection, derived from TRAIN_IMAGE the same way: only the
# dataset and what `objective` returns differ.
#
# Contract with the executor: ./vision/items.json and the files it names
# (datasets/layouts.py writes them), config.json's `classes`, `input_shape` and
# `output_shape` (the model's, without the batch).

_VISION_READING = r'''
def read_image(path, channels, height, width):
    mode = "L" if channels == 1 else "RGB"
    image = Image.open(path).convert(mode).resize((width, height))
    array = np.asarray(image, dtype="float32") / 255.0
    array = array[None] if channels == 1 else array.transpose(2, 0, 1)
    return torch.from_numpy(array.copy())


class VisionDataset(Dataset):
    def __init__(self, root, shape):
        self.root, self.shape = Path(root), shape
        entries = json.loads((self.root / "items.json").read_text(encoding="utf-8"))
        # The second field is the image folder trainer's label; there is none here.
        self.items = [(entry, "") for entry in entries]

    def __len__(self):
        return len(self.items)

    def image(self, entry):
        return read_image(self.root / entry["image"], *self.shape)

'''

_SEGMENTATION_PARTS = r'''
class SegmentationDataset(VisionDataset):
    def __getitem__(self, idx):
        entry = self.items[idx][0]
        _channels, height, width = self.shape
        # Indexes, so never converted to another mode, and resized without blending.
        mask = Image.open(self.root / entry["mask"]).resize((width, height), Image.NEAREST)
        return self.image(entry), torch.from_numpy(np.array(mask).astype("int64"))


class MeanIoU:
    def __init__(self, classes):
        self.classes = classes
        self.confusion = torch.zeros(classes * classes, dtype=torch.long)

    def add(self, out, yb):
        pairs = (yb * self.classes + out.argmax(dim=1)).flatten().cpu()
        self.confusion += torch.bincount(pairs, minlength=self.classes * self.classes)

    def results(self):
        table = self.confusion.reshape(self.classes, self.classes).double()
        hit = table.diag()
        union = table.sum(0) + table.sum(1) - hit
        present = union > 0  # a class in neither truth nor prediction says nothing
        return {"miou": float((hit[present] / union[present]).mean()),
                "pixel_accuracy": float(hit.sum() / table.sum())}


def objective(classes):
    outputs = int(CONFIG["output_shape"][0])
    return nn.CrossEntropyLoss(), math.log(outputs), lambda: MeanIoU(outputs)

'''

_DETECTION_PARTS = r'''
class DetectionDataset(VisionDataset):
    """An image and its boxes as rows of [class, cx, cy, width, height] (shares
    of the image), padded with class -1 so that a batch stacks."""

    def __init__(self, root, shape):
        super().__init__(root, shape)
        self.most = max(len(entry["boxes"]) for entry, _ in self.items)

    def __getitem__(self, idx):
        entry = self.items[idx][0]
        boxes = torch.full((max(self.most, 1), 5), -1.0)
        if entry["boxes"]:
            boxes[: len(entry["boxes"])] = torch.tensor(entry["boxes"], dtype=torch.float32)
        return self.image(entry), boxes


class GridLoss(nn.Module):
    """The model answers (5 + classes, S, S): per cell an objectness logit, the
    box centre within the cell and its size (both through a sigmoid), and class
    scores. A cell learns one box; where two centres share it, the last wins."""

    def forward(self, out, boxes):
        out = out.float()
        count, _depth, rows, cols = out.shape
        present = torch.zeros(count, rows, cols, device=out.device)
        where = torch.zeros(count, 4, rows, cols, device=out.device)
        which = torch.full((count, rows, cols), -100, dtype=torch.long, device=out.device)
        for n, m in (boxes[..., 0] >= 0).nonzero().tolist():
            label, cx, cy, width, height = boxes[n, m].tolist()
            i, j = min(int(cx * cols), cols - 1), min(int(cy * rows), rows - 1)
            present[n, j, i] = 1.0
            where[n, :, j, i] = torch.tensor(
                [cx * cols - i, cy * rows - j, width, height], device=out.device)
            which[n, j, i] = int(label)
        filled = present > 0
        number = filled.sum().clamp(min=1)
        cell = nn.functional.binary_cross_entropy_with_logits(
            out[:, 0], present, reduction="none")
        # Empty cells vastly outnumber the others: count them at half weight.
        loss = (cell[filled].sum() + 0.5 * cell[~filled].sum()) / number
        if filled.any():
            predicted = out[:, 1:5].sigmoid().permute(0, 2, 3, 1)[filled]
            loss = loss + 5.0 * (predicted - where.permute(0, 2, 3, 1)[filled]).abs().sum() / number
            loss = loss + nn.functional.cross_entropy(out[:, 5:], which, ignore_index=-100)
        return loss


def _overlap(box, others):
    left_top = torch.maximum(box[:2], others[:, :2])
    right_bottom = torch.minimum(box[2:], others[:, 2:])
    inner = (right_bottom - left_top).clamp(min=0).prod(dim=1)
    areas = (others[:, 2:] - others[:, :2]).prod(dim=1) + (box[2:] - box[:2]).prod()
    return inner / (areas - inner).clamp(min=1e-9)


def _corners(cx, cy, width, height):
    return torch.stack(
        [cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2], dim=-1)


def _decode(out):
    """One image's grid as (scores, classes, corner boxes), after suppressing
    boxes that overlap a surer one of the same class."""
    _depth, rows, cols = out.shape
    j, i = torch.meshgrid(torch.arange(rows), torch.arange(cols), indexing="ij")
    best, label = (out[0].sigmoid() * out[5:].softmax(dim=0)).max(dim=0)
    box = out[1:5].sigmoid()
    boxes = _corners((i + box[0]) / cols, (j + box[1]) / rows, box[2], box[3])
    scores, label, boxes = best.flatten(), label.flatten(), boxes.reshape(-1, 4)
    order = scores.argsort(descending=True)[:100]
    kept = []
    for index in order.tolist():
        same = [k for k in kept if label[k] == label[index]]
        if not same or float(_overlap(boxes[index], boxes[same]).max()) < 0.5:
            kept.append(index)
    return scores[kept], label[kept], boxes[kept]


class MeanAveragePrecision:
    """mAP at IoU 0.5 over the whole validation set, against every true box."""

    def __init__(self):
        self.images = 0
        self.found = {}  # class -> [(score, image, box)]
        self.truth = {}  # class -> {image: [boxes]}

    def add(self, out, boxes):
        for grid, real in zip(out.float().cpu(), boxes.cpu()):
            image = self.images
            self.images += 1
            for label, cx, cy, width, height in real[real[:, 0] >= 0]:
                per_image = self.truth.setdefault(int(label), {})
                per_image.setdefault(image, []).append(_corners(cx, cy, width, height))
            for score, label, box in zip(*_decode(grid)):
                self.found.setdefault(int(label), []).append((float(score), image, box))

    def _average_precision(self, label):
        truth = {image: torch.stack(boxes) for image, boxes in self.truth[label].items()}
        total = sum(len(boxes) for boxes in truth.values())
        taken = set()
        hits = []
        for _score, image, box in sorted(self.found.get(label, []), key=lambda d: -d[0]):
            hit = False
            if image in truth:
                overlap = _overlap(box, truth[image])
                for index in overlap.argsort(descending=True).tolist():
                    if float(overlap[index]) < 0.5:
                        break
                    if (image, index) not in taken:
                        taken.add((image, index))
                        hit = True
                        break
            hits.append(hit)
        correct, precision, recall = 0, [], []
        for rank, hit in enumerate(hits, 1):
            correct += hit
            precision.append(correct / rank)
            recall.append(correct / total)
        area, reached, ceiling = 0.0, 0.0, 0.0
        # All-point interpolation: precision at a recall is the best from there on.
        best_after = []
        for value in reversed(precision):
            ceiling = max(ceiling, value)
            best_after.append(ceiling)
        for value, at in zip(reversed(best_after), recall):
            area += (at - reached) * value
            reached = at
        return area

    def results(self):
        scores = [self._average_precision(label) for label in self.truth]
        return {"map50": sum(scores) / len(scores) if scores else 0.0}


def objective(classes):
    # An untrained grid's loss is far above 1, so 1 marks a model that knows little.
    return GridLoss(), 1.0, MeanAveragePrecision

'''

_OBJECTIVE_START = "class Accuracy:"
_OBJECTIVE_END = "    return nn.CrossEntropyLoss(), math.log(max(len(classes), 2)), Accuracy\n"
_image_objective = TRAIN_IMAGE[
    TRAIN_IMAGE.index(_OBJECTIVE_START) : TRAIN_IMAGE.index(_OBJECTIVE_END) + len(_OBJECTIVE_END)
]


def _vision_trainer(dataset_class: str, parts: str) -> str:
    return _derive(
        TRAIN_IMAGE,
        [
            (_image_dataset, _VISION_READING.lstrip("\n")),
            (_image_objective, parts.lstrip("\n")),
            (
                '    dataset = ImageFolderDataset("images", classes, shape)\n'
                "    if len(dataset) == 0:\n"
                '        raise SystemExit("no images found under the extracted dataset")\n',
                f'    dataset = {dataset_class}("vision", shape)\n'
                "    if len(dataset) < 2:\n"
                '        raise SystemExit("training needs at least two labelled images")\n',
            ),
        ],
    )


# How a grid becomes boxes, for the prediction inspector: the trainer's own code.
DETECTION_DECODE = _DETECTION_PARTS[
    _DETECTION_PARTS.index("def _overlap(") : _DETECTION_PARTS.index("class MeanAveragePrecision")
]

TRAIN_SEGMENTATION = _vision_trainer("SegmentationDataset", _SEGMENTATION_PARTS)
TRAIN_DETECTION = _vision_trainer("DetectionDataset", _DETECTION_PARTS)


# Text to text (encoder-decoder), derived from TRAIN_TEXT: the same loop, health
# checks, checkpoints and splits; a different dataset, loss and validation pass.
#
# Contract with the executor: ./data.csv, config.json's `source_column`,
# `target_column`, `seq_len` (the model's input) and `tgt_len` (its output
# length). Writes ./outputs/vocab.json with both vocabularies and both lengths.

_SEQ2SEQ_DATA = r'''    tgt_len = int(CONFIG["tgt_len"])
    src_len = int(CONFIG["seq_len"]) - tgt_len
    sys.path.insert(0, os.getcwd())
    module_name, class_name = CONFIG["entrypoint"].split(":")
    module = __import__(module_name.removesuffix(".py"))
    model = getattr(module, class_name)()
    source_words, target_words = vocabulary_limits(model, src_len, tgt_len)

    frame = pd.read_csv("data.csv", dtype=str, keep_default_na=False)
    source_column, target_column = CONFIG["source_column"], CONFIG["target_column"]
    for column in (source_column, target_column):
        if column not in frame.columns:
            raise SystemExit(f"column {column!r} not found in dataset")
    sources = [tokenize(value) for value in frame[source_column]]
    targets = [tokenize(value) for value in frame[target_column]]
    # Rows are split by their place in the file, as profiling counts them, and
    # empty ones are dropped afterwards.
    splits = CONFIG.get("splits")
    by = (splits or {}).get("label_column")
    labels = frame[by if by in frame.columns else target_column].tolist()
    train_idx, val_idx = _split_indices(len(frame), seed, val_fraction, splits, labels)
    train_idx = [i for i in train_idx if sources[i] and targets[i]]
    val_idx = [i for i in val_idx if sources[i] and targets[i]]
    if not train_idx or not val_idx:
        raise SystemExit("no rows with both a source and a target text to train and validate on")

    if os.path.exists("resume_vocab.json"):
        state = json.load(open("resume_vocab.json", encoding="utf-8"))
        src_vocab, tgt_vocab = state["src_vocab"], state["tgt_vocab"]
    else:  # from the training rows only: validation words stay unknown
        src_vocab = build_vocab([sources[i] for i in train_idx], source_words)
        tgt_vocab = build_vocab([targets[i] for i in train_idx], target_words)

    cut = sum(len(sources[i]) > src_len or len(targets[i]) > tgt_len
              for i in train_idx + val_idx)
    if cut:
        print(f"{cut} rows are longer than the model takes and were cut short "
              f"(source {src_len}, target {tgt_len} words)", flush=True)

    def tensors(indices):
        x, y, whole = [], [], []
        for i in indices:
            answer = encode_ids(targets[i], tgt_vocab) + [EOS]
            x.append(pad(encode_ids(sources[i], src_vocab), src_len)
                     + pad([BOS] + answer[:-1], tgt_len))
            y.append(pad(answer, tgt_len))
            # A cut or unknown answer can never be matched exactly.
            whole.append(len(answer) - 1 <= tgt_len and UNK not in answer)
        return torch.tensor(x), torch.tensor(y), torch.tensor(whole)

    train_loader = DataLoader(TensorDataset(*tensors(train_idx)[:2]),
                              batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(*tensors(val_idx)), batch_size=batch_size)
'''

_SEQ2SEQ_VOCAB = r'''
def build_vocab(rows, max_size):
    counts = {}
    for tokens in rows:
        for tok in tokens:
            counts[tok] = counts.get(tok, 0) + 1
    vocab = {tok: i for i, tok in enumerate(SPECIALS)}
    for tok, _count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if len(vocab) >= max_size:
            break
        vocab.setdefault(tok, len(vocab))
    return vocab


def vocabulary_limits(model, src_len, tgt_len):
    """How many words each side's embedding holds, found by running a row whose
    source ids are all 0 and target ids all 1."""
    seen = {0: [], 1: []}

    def note(module, args):
        for side in seen:
            if bool((args[0] == side).any()):
                seen[side].append(module.num_embeddings)

    hooks = [m.register_forward_pre_hook(note) for m in model.modules()
             if isinstance(m, nn.Embedding)]
    probe = torch.cat([torch.zeros(1, src_len, dtype=torch.long),
                       torch.ones(1, tgt_len, dtype=torch.long)], dim=1)
    model.eval()
    with torch.no_grad():
        out = model(probe)
    for hook in hooks:
        hook.remove()
    if not seen[0] or not seen[1]:
        raise SystemExit("a text-to-text model needs an Embedding for its source and target ids")
    limits = min(seen[0]), min(seen[1] + [out.shape[-1]])
    if min(limits) <= len(SPECIALS):
        raise SystemExit(f"the vocabulary must hold more than {len(SPECIALS)} words")
    return limits

'''

_SEQ2SEQ_VALIDATION = r'''        model.eval()
        vtotal, vcount, right, words, exact = 0.0, 0, 0, 0, 0
        with torch.no_grad():
            for xb, yb, whole in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                vtotal += float(criterion(out, yb)) * len(xb)
                vcount += len(xb)
                spoken = yb != PAD
                words += int(spoken.sum())
                right += int(((out.argmax(dim=-1) == yb) & spoken & (yb != UNK)).sum())
                # Never teacher-forced: the model reads only its own words.
                answers = greedy_decode(model, xb[:, :-tgt_len], tgt_len, len(tgt_vocab))
                exact += sum(ok and until_eos(a) == until_eos(b) for ok, a, b in
                             zip(whole.tolist(), answers.tolist(), yb.tolist()))
        val_loss = vtotal / max(vcount, 1)
        if not math.isfinite(val_loss):
            flush_metrics()
            raise SystemExit(
                f"training diverged: validation loss is nan/inf at epoch {epoch} "
                "(the data is finite: the model's outputs overflowed)"
            )
        emit(epoch, "val", "loss", val_loss)
        # The headline is per word: whole answers stay at zero for many epochs,
        # which would keep the first checkpoint as "best" and stop early.
        score = right / max(words, 1)
        emit(epoch, "val", "token_accuracy", score)
        emit(epoch, "val", "exact_match", exact / max(vcount, 1))
        emit(epoch, "sys", "epoch_seconds", time.time() - started)

        if best_unknown:
            pass  # see resume_progress
        elif best is None or score > best["score"]:
            best = {"score": score, "name": "val_token_accuracy", "value": float(score),
                    "step": epoch}
'''


def _span(base: str, start: str, end: str) -> str:
    """The part of `base` from `start` up to and including `end`."""
    first = base.index(start)
    return base[first : base.index(end, first) + len(end)]


TRAIN_SEQ2SEQ = _derive(
    TRAIN_TEXT,
    [
        (
            _span(TRAIN_TEXT, "def tokenize(text):", "    return ids\n"),
            SEQ2SEQ_SOURCE.lstrip("\n") + "\n" + _SEQ2SEQ_VOCAB.lstrip("\n").rstrip() + "\n",
        ),
        ("import numpy as np\n", "import numpy as np\nimport pandas as pd\n"),
        ("PAD, UNK = 0, 1\n", ""),
        ('    vocab_size = int(CONFIG["vocab_size"])\n', ""),
        ('    seq_len = int(CONFIG["seq_len"])\n', ""),
        (
            _span(TRAIN_TEXT, "    sys.path.insert(0, os.getcwd())\n",
                  "    model = getattr(module, class_name)()\n"),
            "",
        ),
        (
            _span(TRAIN_TEXT, "    records = []\n",
                  "    val_loader = DataLoader(TensorDataset(x[val_idx], y[val_idx]), "
                  "batch_size=batch_size)\n"),
            _SEQ2SEQ_DATA,
        ),
        (
            "    criterion = nn.CrossEntropyLoss()\n",
            "    def criterion(out, y):\n"
            "        return nn.functional.cross_entropy(\n"
            "            out.flatten(0, 1), y.flatten(), ignore_index=PAD)\n\n",
        ),
        ("math.log(max(len(classes), 2))", "math.log(len(tgt_vocab))"),
        (
            '    atomic_json({"vocab": vocab, "classes": classes, "seq_len": seq_len}, '
            '"outputs/vocab.json")\n',
            '    atomic_json({"src_vocab": src_vocab, "tgt_vocab": tgt_vocab, "src_len": src_len,\n'
            '                 "tgt_len": tgt_len}, "outputs/vocab.json")\n',
        ),
        (
            _span(TRAIN_TEXT, "        model.eval()\n",
                  '            best = {"score": score, "name": "val_accuracy", '
                  'value": float(val_accuracy),\n'.replace('value"', '"value"')
                  + '                    "step": epoch}\n'),
            _SEQ2SEQ_VALIDATION,
        ),
        ('val_accuracy={val_accuracy:.4f}"', 'val_token_accuracy={score:.4f}"'),
    ],
)
