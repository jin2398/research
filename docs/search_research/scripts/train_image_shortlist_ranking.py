"""Fit a listwise probability model using only training-catalog photo families."""

from __future__ import annotations

import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import faiss
import numpy as np
import torch
from PIL import Image
from torch import nn

from scripts.experiment_image_ranking_v8 import load
from scripts.prepare_search_v3 import family_split
from src.search.clip_faiss import SearchConfig
from src.search.image_color_prior import describe_color
from src.search.image_shortlist_ranking import group_inputs
from src.search.review_dataset import file_hash

ARTIFACT = Path("artifacts/search/image_shortlist_v9.npz")
FAMILIES = 3000
EPOCHS = 32


def training_cases(config):
    products, families, model = load(config)
    evidence = model[0]
    index = faiss.read_index(str(config.artifacts_dir / "products.index"))
    index.hnsw.efSearch = config.ef_search
    shuffled = list(range(len(products)))
    random.Random(729).shuffle(shuffled)
    by_family, sampled = {}, {}
    for row in shuffled:
        family = families[products[row]["product_id"]]
        by_family.setdefault(family, set()).add(row)
        if (family_split(family) == "train"
                and hashlib.sha256(("v7-classifier:" + family).encode()).digest()[0] % 10 == 0):
            sampled.setdefault(family, row)
    samples = list(sampled.items())[:FAMILIES]

    def descriptor(sample):
        pid = products[sample[1]]["product_id"]
        with Image.open(config.image_root / pid[:3] / (pid + ".jpg")) as image:
            return describe_color(image)

    usable = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, ((family, row), colors) in enumerate(zip(samples, pool.map(descriptor, samples)), 1):
            vector = index.reconstruct(row)[None, :]
            selection, groups = evidence.prepare(index, vector, colors, 10, frozenset(by_family[family]))
            target = np.flatnonzero(groups == evidence.group_for_row[row])
            if len(target) and len(groups) >= 2:
                validation = hashlib.sha256(("v9-listwise:" + family).encode()).digest()[0] % 5 == 0
                usable.append((group_inputs(selection), int(target[0]), validation))
            if i % 500 == 0:
                print("Lists", i, "/", len(samples), "usable", len(usable), flush=True)
    return usable, len(samples)


def fit(usable):
    train_rows = np.vstack([x for x, _, validation in usable if not validation])
    center = train_rows.mean(axis=0)
    scale = train_rows.std(axis=0).clip(.015)
    width = train_rows.shape[1]
    size = max(len(x) for x, _, _ in usable)
    matrix = np.zeros((len(usable), size, width), dtype="float32")
    valid = np.zeros((len(usable), size), dtype=bool)
    for i, (x, _, _) in enumerate(usable):
        matrix[i, :len(x)] = (x - center) / scale
        valid[i, :len(x)] = True
    x, mask = torch.from_numpy(matrix), torch.from_numpy(valid)
    y = torch.tensor([target for _, target, _ in usable], dtype=torch.long)
    split = torch.tensor([valid for _, _, valid in usable])
    fit_rows, monitor = torch.where(~split)[0], torch.where(split)[0]
    model = nn.Sequential(nn.Linear(width, 48), nn.ReLU(), nn.Dropout(.15), nn.Linear(48, 1))
    optim = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.025)
    curve, best = [], None

    def logits(rows):
        return model(x[rows]).squeeze(-1).masked_fill(~mask[rows], -torch.inf)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for batch in fit_rows[torch.randperm(len(fit_rows))].split(64):
            optim.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(logits(batch), y[batch])
            loss.backward()
            optim.step()
        model.eval()
        with torch.inference_mode():
            score = logits(monitor)
            loss = nn.functional.cross_entropy(score, y[monitor]).item()
            accuracy = (score.argmax(1) == y[monitor]).float().mean().item()
        trace = {"epoch": epoch, "validation_cross_entropy": loss, "validation_top1": accuracy}
        curve.append(trace)
        if best is None or loss < best[0]["validation_cross_entropy"]:
            best = (trace, {name: value.detach().clone() for name, value in model.state_dict().items()})
    record, state = best
    params = {"mean": center, "scale": scale, "input_weight": state["0.weight"].T.contiguous().numpy(),
              "input_bias": state["0.bias"].numpy(), "output_weight": state["3.weight"].T.contiguous().numpy(),
              "output_bias": state["3.bias"].numpy()}
    return params, {"training_families": len(fit_rows), "monitor_families": len(monitor),
                    "selected_epoch": record, "curve": curve}


def main():
    torch.manual_seed(42)
    config = SearchConfig.from_yaml(Path("config/search_full.yaml"))
    usable, total = training_cases(config)
    params, record = fit(usable)
    np.savez_compressed(ARTIFACT, **params)
    record.update({"sampled_families": total, "model_sha256": file_hash(ARTIFACT),
        "baseline_sha256": file_hash(config.artifacts_dir / "image_joint_ranking.json"),
        "partition": "v3 train families only, v7 attribute-calibration partition; new internal family monitor"})
    ARTIFACT.with_suffix(".json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("Fitted listwise group probability", record["selected_epoch"], flush=True)


if __name__ == "__main__":
    main()
