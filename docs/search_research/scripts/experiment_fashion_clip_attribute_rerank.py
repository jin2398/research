"""Train catalog attribute heads on cached FashionCLIP image features."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.audit_image_ndcg_paths import SETS
from scripts.evaluate_image_patch_matching import load_baseline
from scripts.experiment_fashion_clip_rerank import FOLDER, HOLDOUT, bound, collect, ensure_vectors, evaluate, fashion_scores
from scripts.experiment_image_ndcg_ranker import CandidateLists
from scripts.experiment_image_ranking_v4 import frozen_inputs, hashes, query_vectors
from scripts.experiment_image_ranking_v5 import intervals
from scripts.prepare_search_v3 import family_split
from scripts.prepare_search_v10 import CONFIG_PATH
from src.search.clip_faiss import SearchConfig
from src.search.image_attribute_retrieval import probability
from src.search.review_dataset import file_hash

RESULT = FOLDER / "attribute_selection.json"
MODEL = FOLDER / "attribute_models.pt"
REPORT = Path("docs/search_image_fashion_clip_attribute_rerank_20261129.json")


class AttributeHeads(nn.Module):
    def __init__(self, dimension, counts):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(dimension, 128), nn.ReLU(), nn.Dropout(.18))
        self.heads = nn.ModuleList(nn.Linear(128, count) for count in counts)

    def forward(self, x):
        vector = self.hidden(x)
        return [head(vector) for head in self.heads]


def fit(features, codes, by_row, allowed):
    torch.manual_seed(292711)
    by_family = {}
    for row in sorted(features):
        family = by_row[row]
        if family in allowed:
            by_family.setdefault(family, []).append(row)
    # One training image per family avoids averaging color or pattern variants
    # into the same mislabeled vector. Select the first stable representative.
    representatives = [variants[0] for variants in by_family.values()]
    x = np.stack([features[row] for row in representatives])
    y = torch.as_tensor(codes[representatives], dtype=torch.long)
    x = torch.from_numpy(x) * np.sqrt(x.shape[1])
    monitor = torch.as_tensor([hashlib.sha256(("fashion-head-29:" + family).encode()).digest()[0] % 5 == 0
                               for family in by_family])
    train, valid = torch.where(~monitor)[0], torch.where(monitor)[0]
    model = AttributeHeads(x.shape[1], (codes.max(0)+1).tolist())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0017, weight_decay=.05)
    counts = [torch.bincount(y[train, j], minlength=head.out_features) for j, head in enumerate(model.heads)]
    balancing = [(c.float().clip(1)**(-.30)) for c in counts]
    curve, best = [], None
    for epoch in range(1, 25):
        model.train()
        for batch in train[torch.randperm(len(train))].split(96):
            optimizer.zero_grad()
            logits = model(x[batch])
            loss = sum(F.cross_entropy(value, y[batch, j], weight=balancing[j]) for j, value in enumerate(logits))
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            logits = model(x[valid])
            accuracy = [float((value.argmax(1) == y[valid, j]).float().mean()) for j, value in enumerate(logits)]
            nll = sum(float(F.cross_entropy(value, y[valid, j])) for j, value in enumerate(logits))
        curve.append({"epoch": epoch, "accuracy": accuracy, "loss": nll})
        if best is None or nll < best[0]["loss"]:
            best = curve[-1], {key: value.clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best[1])
    model.eval()
    print("Attributes monitor", len(train), len(valid), best[0], flush=True)
    report = {"training_families": len(train), "monitor_families": len(valid), "selected": best[0],
              "class_counts": [value.tolist() for value in counts], "curve": curve}
    torch.save(best[1], MODEL)
    return model, counts, report


def inference(model, counts, datasets, cached, codes):
    evidence = {}
    for name, rows in datasets.items():
        vectors = torch.from_numpy(np.stack([cached[row.source] for row in rows])) * np.sqrt(len(cached[rows[0].source]))
        with torch.inference_mode():
            raw = model(vectors)
            # Favor the original ranker's signal where the new attribute head
            # has no observations for a class.
            scores = [F.log_softmax(logits / 1.35, dim=1).clamp_min(-7.).numpy() for logits in raw]
        counter = [value.numpy() for value in counts]
        all_results = []
        for i, row in enumerate(rows):
            attributes = codes[row.representatives]
            logits = np.column_stack([scores[j][i, attributes[:, j]] for j in range(3)])
            for j in range(3):
                missing = counter[j][attributes[:, j]] == 0
                logits[missing, j] = logits[~missing, j].mean() if (~missing).any() else 0.
            full = logits @ np.array([.95, .85, .65], dtype="float32")
            all_results.append(np.sqrt(probability(full / 1.4)))
        evidence[name] = all_results
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=("dev", "test"), default="dev")
    stage = parser.parse_args().stage
    config = replace(SearchConfig.from_yaml(CONFIG_PATH), image_backend="onnx")
    bundle = load_baseline(config)
    builder = CandidateLists(config, bundle)
    signature = hashes([Path(__file__), Path("scripts/experiment_fashion_clip_rerank.py"), HOLDOUT / "freeze.json",
                        config.artifacts_dir / "products.index", config.artifacts_dir / "image_shortlist_ranking.json"])
    codes = builder.original.catalog.codes
    if stage == "test":
        lock = json.loads(RESULT.read_text(encoding="utf-8"))
        if (lock["source_sha256"] != signature or file_hash(MODEL) != lock["model_sha256"] or not lock["passing"]):
            raise ValueError("Independent test requires a fixed development model and policy")
        _, paths, seal = frozen_inputs(config, "test", folder=HOLDOUT)
        query_vectors(config, "test", paths, seal, folder=HOLDOUT)
        rows = collect(config, builder, HOLDOUT, sample=False)
        data = ensure_vectors(config, builder, rows)
        counts = [torch.tensor(c) for c in lock["training"]["class_counts"]]
        model = AttributeHeads(len(next(iter(data.values()))), [len(c) for c in counts])
        model.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
        model.eval()
        semantic = inference(model, counts, {"test": rows}, data, codes)["test"]
        photos = fashion_scores(rows, data)
        policy = lock["selected"]["policy"]
        blended = [policy["photo_weight"]*visual + policy["label_weight"]*attrs
                   for visual, attrs in zip(photos, semantic, strict=True)]
        v9, old = evaluate(rows, photos, builder.ids)
        selected, new = evaluate(rows, blended, builder.ids, policy)
        report = {"baseline": v9, "selected": selected, "policy": policy, "oracle": bound(rows, builder.ids),
                  "paired_95pct": intervals(old, new), "selection_sha256": file_hash(RESULT),
                  "targets_met": selected["metrics"]["ndcg_at_10"] >= .50 and selected["metrics"]["mrr"] >= .55}
        REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("INDEPENDENT TEST", report, flush=True)
        return

    datasets = {label: collect(config, builder, folder, sample=True) for label, folder in SETS if label != "earlier300"}
    vectors = ensure_vectors(config, builder, [row for rows in datasets.values() for row in rows])
    families = [bundle[1][pid] for pid in builder.ids]
    allowed = {family for family in set(families) if family_split(family) == "train"}
    model, counts, training = fit(vectors, codes, families, allowed)
    semantic = inference(model, counts, datasets, vectors, codes)
    photos = {name: fashion_scores(rows, vectors) for name, rows in datasets.items()}
    references = {name: evaluate(rows, photos[name], builder.ids)[0] for name, rows in datasets.items()}
    trials = []
    for photo, label, limit, margin, cap in itertools.product((.5, 1., 2.), (.10, .25, .5, 1.), (4, 10), (.01, .055), (4, 10)):
        policy = {"weight": 1., "limit": limit, "margin": margin, "cap": cap}
        actual = {}
        for name, rows in datasets.items():
            combined = [photo*visual + label*attributes
                        for visual, attributes in zip(photos[name], semantic[name], strict=True)]
            actual[name] = evaluate(rows, combined, builder.ids, policy)[0]
        trials.append({"policy": policy | {"photo_weight": photo, "label_weight": label}, "scores": actual})

    def gain(trial):
        return min(trial["scores"][name]["metrics"]["ndcg_at_10"] - references[name]["metrics"]["ndcg_at_10"]
                   for name in references)

    best = max(trials, key=gain)
    result = {"scope": "Query samples previously scored; supervised heads use v3 train item families only",
              "training": training, "baseline": references, "selected": best,
              "passing": sum(gain(trial) > 0 for trial in trials), "trials": trials,
              "model_sha256": file_hash(MODEL), "source_sha256": signature}
    RESULT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("ATTRIBUTE DEVELOPMENT", best, "lowest improvement", gain(best), flush=True)


if __name__ == "__main__":
    main()
