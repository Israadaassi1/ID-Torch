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
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best = None
    os.makedirs("outputs", exist_ok=True)
    for epoch in range(1, epochs + 1):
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
        json.dump({"best": {k: best[k] for k in ("name", "value", "step")}}, fh)
    print("training complete", flush=True)


if __name__ == "__main__":
    main()
'''
