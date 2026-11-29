"""Train compact attribute predictors on frozen CLIP vectors and disjoint families."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import faiss
import numpy as np
import torch
from torch import nn

from scripts.prepare_search_v3 import family_split
from scripts.run_search_auto_v2 import sources
from src.search.clip_faiss import SearchConfig
from src.search.image_attributes import FIELDS
from src.search.review_dataset import file_hash

ARTIFACT = Path("artifacts/search/image_attribute_classifier_v7.npz")
WIDTH = 384
EPOCHS = 28


class Classifier(nn.Module):
    def __init__(self, dim, classes):
        super().__init__()
        self.shared = nn.Linear(dim, WIDTH)
        self.heads = nn.ModuleList(nn.Linear(WIDTH, count) for count in classes)
        self.dropout = nn.Dropout(.15)

    def forward(self, x):
        hidden = self.dropout(self.shared(x).relu())
        return [head(hidden) for head in self.heads]


def main():
    torch.manual_seed(42)
    config = SearchConfig.from_yaml(Path("config/search_full.yaml"))
    products, families = sources(config)
    catalog = config.artifacts_dir / "products.jsonl"
    index_path = config.artifacts_dir / "products.index"
    index = faiss.read_index(str(index_path))
    vectors = index.reconstruct_n(0, len(products))
    classes = {field: sorted({p[field] for p in products}) for field in FIELDS}
    columns = []
    for field, values in classes.items():
        codes = {name: j for j, name in enumerate(values)}
        columns.append([codes[p[field]] for p in products])
    targets = torch.from_numpy(np.array(columns).T.copy())
    train, calibration = [], []
    for row, product in enumerate(products):
        family = families[product["product_id"]]
        if family_split(family) != "train":
            continue
        partition = hashlib.sha256(("v7-classifier:" + family).encode()).digest()[0] % 10
        (calibration if partition == 0 else train).append(row)
    train = torch.tensor(train, dtype=torch.long)
    calibration = torch.tensor(calibration, dtype=torch.long)
    original = torch.from_numpy(vectors)
    mean = original[train].mean(dim=0)
    std = original[train].std(dim=0).clamp_min(.01)
    x = (original - mean) / std
    counts = [len(classes[field]) for field in FIELDS]
    model = Classifier(index.d, counts)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=.00008)
    best, log = None, []
    for epoch in range(1, EPOCHS+1):
        model.train()
        for batch in train[torch.randperm(len(train))].split(512):
            optimizer.zero_grad(set_to_none=True)
            scores = model(x[batch])
            loss = sum(nn.functional.cross_entropy(value, targets[batch, i], label_smoothing=.01)
                       for i, value in enumerate(scores))
            loss.backward()
            optimizer.step()
        schedule.step()
        model.eval()
        with torch.inference_mode():
            scores = model(x[calibration])
            picked = torch.stack([score.argmax(dim=1) for score in scores], dim=1)
            correct = picked == targets[calibration]
            joint = correct.all(dim=1).float().mean().item()
            aggregate = sum(nn.functional.cross_entropy(score, targets[calibration, i]).item()
                            for i, score in enumerate(scores))
            record = {"epoch": epoch, "accuracy": correct.float().mean(dim=0).tolist(),
                      "joint_accuracy": joint, "cross_entropy_sum": aggregate}
            log.append(record)
            if best is None or aggregate < best[0]["cross_entropy_sum"]:
                best = (record, {name: weight.detach().clone() for name, weight in model.state_dict().items()})
        if epoch in (1, 5, 10, 15, 20, 25, 28):
            print("calibration", record, flush=True)
    record, state = best
    params = {"center": mean.numpy(), "scale": std.numpy(),
              "hidden_weight": state["shared.weight"].T.contiguous().numpy(),
              "hidden_bias": state["shared.bias"].numpy()}
    for i in range(len(FIELDS)):
        params[f"weight_{i}"] = state[f"heads.{i}.weight"].T.contiguous().numpy()
        params[f"bias_{i}"] = state[f"heads.{i}.bias"].numpy()
    np.savez_compressed(ARTIFACT, **params)
    manifest = {"model_sha256": file_hash(ARTIFACT), "index_sha256": file_hash(index_path),
                "metadata_sha256": file_hash(catalog), "classes": classes, "train_products": len(train),
                "calibration_products": len(calibration), "selected_epoch": record, "curve": log,
                "partition": "v3 training families only; v7 calibration uses a separate family hash"}
    ARTIFACT.with_suffix(".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Selected", record, flush=True)


if __name__ == "__main__":
    main()
