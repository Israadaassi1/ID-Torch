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
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    n_val = max(1, int(n * val_fraction))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    train_loader = DataLoader(TensorDataset(x[train_idx], y[train_idx]),
                              batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(x[val_idx], y[val_idx]),
                            batch_size=batch_size)

    sys.path.insert(0, os.getcwd())
    module_name, class_name = CONFIG["entrypoint"].split(":")
    module = __import__(module_name.removesuffix(".py"))
    model = getattr(module, class_name)()
    if os.path.exists("resume.pt"):
        model.load_state_dict(torch.load("resume.pt", map_location="cpu"))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    start_epoch = int(CONFIG.get("start_epoch", 0))
    best = None
    os.makedirs("outputs", exist_ok=True)
    for epoch in range(start_epoch + 1, epochs + 1):
        started = time.time()
        model.train()
        total, count = 0.0, 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += float(loss) * len(xb)
            count += len(xb)
        train_loss = total / max(count, 1)
        emit(epoch, "train", "loss", train_loss)

        model.eval()
        vtotal, vcount, correct = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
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
        torch.save(model.state_dict(), "outputs/last.pt")
        print(f"epoch {epoch}/{epochs} train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} val_{headline[0]}={headline[1]:.4f}",
              flush=True)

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
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    n_val = max(1, int(n * val_fraction))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    train_loader = DataLoader(
        torch.utils.data.Subset(dataset, train_idx), batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(torch.utils.data.Subset(dataset, val_idx), batch_size=batch_size)

    sys.path.insert(0, os.getcwd())
    module_name, class_name = CONFIG["entrypoint"].split(":")
    module = __import__(module_name.removesuffix(".py"))
    model = getattr(module, class_name)()
    if os.path.exists("resume.pt"):
        model.load_state_dict(torch.load("resume.pt", map_location="cpu"))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    start_epoch = int(CONFIG.get("start_epoch", 0))
    best = None
    os.makedirs("outputs", exist_ok=True)
    for epoch in range(start_epoch + 1, epochs + 1):
        started = time.time()
        model.train()
        total, count = 0.0, 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += float(loss) * len(xb)
            count += len(xb)
        train_loss = total / max(count, 1)
        emit(epoch, "train", "loss", train_loss)

        model.eval()
        vtotal, vcount, correct = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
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
        torch.save(model.state_dict(), "outputs/last.pt")
        print(f"epoch {epoch}/{epochs} train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} val_accuracy={val_accuracy:.4f}", flush=True)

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
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    n_val = max(1, int(n * val_fraction))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    train_loader = DataLoader(TensorDataset(x[train_idx], y[train_idx]),
                              batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(x[val_idx], y[val_idx]), batch_size=batch_size)

    sys.path.insert(0, os.getcwd())
    module_name, class_name = CONFIG["entrypoint"].split(":")
    module = __import__(module_name.removesuffix(".py"))
    model = getattr(module, class_name)()
    if os.path.exists("resume.pt"):
        model.load_state_dict(torch.load("resume.pt", map_location="cpu"))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    start_epoch = int(CONFIG.get("start_epoch", 0))
    best = None
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/vocab.json", "w") as fh:
        json.dump({"vocab": vocab, "classes": classes, "seq_len": seq_len}, fh)

    for epoch in range(start_epoch + 1, epochs + 1):
        started = time.time()
        model.train()
        total, count = 0.0, 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += float(loss) * len(xb)
            count += len(xb)
        train_loss = total / max(count, 1)
        emit(epoch, "train", "loss", train_loss)

        model.eval()
        vtotal, vcount, correct = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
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
        torch.save(model.state_dict(), "outputs/last.pt")
        print(f"epoch {epoch}/{epochs} train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} val_accuracy={val_accuracy:.4f}", flush=True)

    with open("outputs/summary.json", "w") as fh:
        payload = {"best": {k: best[k] for k in ("name", "value", "step", "score")}} \
            if best is not None else {"best": None}
        json.dump(payload, fh)
    print("training complete", flush=True)


if __name__ == "__main__":
    main()
'''
