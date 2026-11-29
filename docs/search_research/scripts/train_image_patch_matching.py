"""Learn direct image similarity from cross-family hard matching triplets."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import faiss
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from scripts.prepare_search_v3 import family_split
from scripts.run_search_auto_v2 import sources
from src.search.clip_faiss import SearchConfig
from src.search.image_patch_matching import PatchEncoder, image_patches
from src.search.review_dataset import file_hash

ARTIFACT = Path("artifacts/search/image_patch_match_v11.pt")


def make_triplets(products, families, vectors):
    partitioned = {"fit": defaultdict(list), "monitor": defaultdict(list)}
    family_ids = []
    for row, item in enumerate(products):
        family = families[item["product_id"]]
        family_ids.append(family)
        if family_split(family) != "train":
            continue
        bucket = hashlib.sha256(("v11-patch:" + family).encode()).digest()[0] % 10
        split = "monitor" if bucket == 0 else "fit"
        partitioned[split][item["category_small"], item["color"]].append(row)
    rng = random.Random(1127)
    output = {}
    for split, groups in partitioned.items():
        trial = []
        anchors = [(item, candidates) for candidates in groups.values() if len(candidates) > 2
                   for item in candidates]
        # Solid is common. Use both a representative mix and a substantial
        # non-solid subset so the model cannot rely on the majority class.
        rng.shuffle(anchors)
        family_seen = set()
        non_solid = 0
        max_items = 4400 if split == "fit" else 850
        for anchor, candidates in anchors:
            family = family_ids[anchor]
            if family in family_seen:
                continue
            pattern = products[anchor]["pattern"]
            if pattern == "Solid" and len(trial)-non_solid > max_items*.52:
                continue
            positives = [i for i in candidates if family_ids[i] != family and products[i]["pattern"] == pattern]
            negatives = [i for i in candidates if family_ids[i] != family and products[i]["pattern"] != pattern]
            if not positives or not negatives:
                continue
            positive = rng.choice(positives)
            negatives = [i for i in negatives if family_ids[i] != family_ids[positive]]
            if not negatives:
                continue
            options = rng.sample(negatives, min(12, len(negatives)))
            negative = options[int(np.argmax(vectors[options] @ vectors[anchor]))]
            family_seen.add(family)
            non_solid += pattern != "Solid"
            trial.append((anchor, positive, negative))
            if len(trial) == max_items:
                break
        output[split] = np.array(trial, dtype="int64")
    return output


def main():
    torch.manual_seed(42)
    config = SearchConfig.from_yaml(Path("config/search_full.yaml"))
    products, families = sources(config)
    index_path = config.artifacts_dir / "products.index"
    index = faiss.read_index(str(index_path))
    vectors = index.reconstruct_n(0, len(products))
    triplets = make_triplets(products, families, vectors)
    rows = np.unique(np.concatenate(list(triplets.values())).ravel())
    print("Triplets", {key: len(value) for key, value in triplets.items()}, "unique photos", len(rows), flush=True)
    local = {row: i for i, row in enumerate(rows)}
    batches = {name: torch.tensor([[local[row] for row in item] for item in data], dtype=torch.long)
               for name, data in triplets.items()}
    patterns = sorted({product["pattern"] for product in products})
    pattern_codes = {value: i for i, value in enumerate(patterns)}
    targets = torch.tensor([pattern_codes[products[row]["pattern"]] for row in rows], dtype=torch.long)

    def read(row):
        pid = products[row]["product_id"]
        with Image.open(config.image_root / pid[:3] / (pid + ".jpg")) as photo:
            return image_patches(photo)

    patches = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, crop in enumerate(pool.map(read, rows), 1):
            patches.append(crop)
            if i % 2000 == 0:
                print("Prepared training photos", i, "/", len(rows), flush=True)
    samples = torch.from_numpy(np.stack(patches))
    del patches
    packed = batches["fit"]
    model = PatchEncoder(len(patterns))
    opt = torch.optim.AdamW(model.parameters(), lr=.0018, weight_decay=.015)
    best = None
    trace = []
    validation = batches["monitor"]
    clip = triplets["monitor"]
    clip_delta = (vectors[clip[:, 0]] * (vectors[clip[:, 1]]-vectors[clip[:, 2]])).sum(1)

    def measure():
        model.eval()
        deltas = []
        with torch.inference_mode():
            for triplet in validation.split(128):
                descriptor, _ = model(samples[triplet.flatten()])
                query, pos, neg = descriptor.view(len(triplet), 3, -1).unbind(1)
                deltas.extend((query * (pos - neg)).sum(1).tolist())
        delta = np.asarray(deltas)
        return float((delta > 0).mean()), float(((clip_delta + .12*delta) > 0).mean())

    for epoch in range(1, 15):
        model.train()
        for subset in packed[torch.randperm(len(packed))].split(64):
            opt.zero_grad(set_to_none=True)
            selected = subset.flatten()
            descriptor, predicted = model(samples[selected])
            q, pos, neg = descriptor.view(len(subset), 3, -1).unbind(1)
            gap = torch.sum(q * (pos-neg), dim=1)
            contrast = F.softplus((.14-gap) / .12).mean()
            auxiliary = F.cross_entropy(predicted, targets[selected], label_smoothing=.02)
            (contrast + .30*auxiliary).backward()
            opt.step()
        patch_accuracy, combined = measure()
        score = {"epoch": epoch, "patch_only": patch_accuracy, "clip_plus_patch": combined}
        trace.append(score)
        if best is None or combined > best["clip_plus_patch"]:
            best = score
            torch.save(model.state_dict(), ARTIFACT)
        if epoch in (1, 4, 8, 12, 14):
            print("Internal monitor", score, flush=True)
    report = {"model_sha256": file_hash(ARTIFACT), "patterns": patterns, "index_sha256": file_hash(index_path),
              "fit_triplets": len(packed), "monitor_triplets": len(validation), "distinct_photos": len(rows),
              "clip_only_monitor": float((clip_delta > 0).mean()), "selected_epoch": best, "curve": trace,
              "partition": "v3 train families only; family hash splits fit/monitor",
              "triplet_definition": "Matching category and color; positive has same pattern, negative differs; three distinct families"}
    ARTIFACT.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Selected patch model", best, "CLIP only", report["clip_only_monitor"], flush=True)


if __name__ == "__main__":
    main()
