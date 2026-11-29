"""Compare pinned FashionCLIP and OpenAI CLIP on matched v9 product pairs."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from scripts.evaluate_image_patch_matching import load_baseline
from scripts.experiment_image_candidate_rescue import inputs
from scripts.experiment_image_missed_match_recovery import MODEL as RECOVERY_MODEL
from scripts.experiment_image_missed_match_recovery import SELECTION, offers, pick, predictions
from scripts.experiment_image_ndcg_ranker import FOLDER as RECENT400
from scripts.experiment_image_ndcg_ranker import CandidateLists
from scripts.experiment_image_ranking_v4 import hashes
from scripts.prepare_search_v9 import FOLDER as V9
from scripts.prepare_search_v10 import CONFIG_PATH
from src.search.clip_faiss import SearchConfig, _feature_tensor
from src.search.image_attribute_retrieval import probability
from src.search.image_shortlist_ranking import group_inputs
from src.search.review_dataset import file_hash

FOLDER = Path("data/search_eval/image_fashion_clip_pairs_20261127")
PROTOCOL = FOLDER / "pairs.json"
EMBEDDINGS = FOLDER / "fashion_vectors.npz"
REPORT = Path("docs/search_image_fashion_clip_pairs_20261127.json")
MODEL_DIR = Path("artifacts/search/model_cache/fashion-clip-2")
MODEL_REVISION = "7e3ba62ce16b379a1ab479346b66f192e76f51b7"
MAX_PER_GROUP = 50
WEIGHTS = (.10, .25, .50, 1., 2.)


def distinct_families(order, ids, families, cap):
    picked, seen = [], set()
    for index in order:
        family = families[ids[index]]
        if family not in seen:
            picked.append(int(index))
            seen.add(family)
            if len(picked) == cap:
                break
    return picked


def prepare_case(builder, families, case, vector, color, recovery, policy):
    relevant = builder.catalog.relevant_ids(case)
    blocked = frozenset(builder.positions[pid] for pid in builder.catalog.excluded_ids(case))
    reference = builder.make(case["query_id"], vector, color, blocked, relevant)
    pool = builder.capture.pool
    joint = builder.ranker.reference
    expected = .75 * builder.ranker.model.posterior(group_inputs(pool)) + .25 * probability(
        (pool.features / joint.scales) @ joint.coefficients / 1.5)
    affinity = pool.cosine + builder.ranker.weight * np.sqrt(expected[pool.groups])
    locations = {row: offset for offset, row in enumerate(pool.rows)}
    head = np.array([locations[row] for row in reference.rows[reference.head]])
    ids = builder.ids[pool.rows]
    hits = np.array([pid in relevant for pid in ids])
    source = case["source_product_id"]

    if not hits[head].any() and hits.any():
        _, first = np.unique(pool.groups[head], return_index=True)
        duplicates = head[~np.isin(np.arange(len(head)), first)]
        if not len(duplicates):
            return None
        order = np.argsort(-affinity, kind="stable")
        positives = distinct_families(order[hits[order]], ids, families, 2)
        challengers = order[~hits[order] & ~np.isin(pool.groups[order], pool.groups[head])]
        negatives = distinct_families(np.r_[duplicates[:1], challengers], ids, families, 3)
        pairs = [(pos, neg) for pos, neg in itertools.product(positives, negatives)
                 if families[ids[pos]] != families[ids[neg]]]
        kind = "recover_missed_match"
    elif hits[head].any():
        row = offers(builder, reference)
        if not len(row.labels):
            return None
        index = pick(row, predictions(recovery, [row])[0], **policy)
        if index is None or row.labels[index] != 0:
            return None
        positive = head[row.slots[index]]
        negative = locations[row.challengers[index]]
        if families[ids[positive]] == families[ids[negative]]:
            return None
        pairs = [(positive, negative)]
        kind = "protect_correct_duplicate"
    else:
        return None

    if not pairs or set(pool.rows) & blocked:
        return None
    return {"query_id": case["query_id"], "source_product_id": source, "kind": kind,
            "pairs": [{"positive": ids[a], "negative": ids[b],
                       "clip_margin": float(pool.cosine[a] - pool.cosine[b]),
                       "v9_margin": float(affinity[a] - affinity[b])} for a, b in pairs]}


def prepare(config):
    bundle = load_baseline(config)
    _, families, _ = bundle
    builder = CandidateLists(config, bundle)
    with np.load(RECOVERY_MODEL, allow_pickle=False) as file:
        recovery = {key: file[key] for key in file.files}
    policy = json.loads(SELECTION.read_text(encoding="utf-8"))["best_even_if_failed"]["policy"]
    datasets = {}
    for name, root in (("development", V9), ("comparison", RECENT400)):
        cases, vectors, colors = inputs(config, root)
        eligible = {}
        for case, vector, color in zip(cases, vectors, colors, strict=True):
            record = prepare_case(builder, families, case, vector, color, recovery, policy)
            if record is not None:
                eligible.setdefault(record["kind"], []).append(record)
        chosen = []
        for kind, records in eligible.items():
            records.sort(key=lambda row: hashlib.sha256(("fashion-pairs-42:" + row["query_id"]).encode()).digest())
            chosen.extend(records[:MAX_PER_GROUP])
        if len(eligible) != 2 or any(len(value) < MAX_PER_GROUP for value in eligible.values()):
            raise ValueError(f"Too few predetermined hard comparisons for {name}")
        datasets[name] = chosen
        print(name, "eligible", {key: len(rows) for key, rows in eligible.items()}, "sampled", len(chosen), flush=True)
    FOLDER.mkdir(parents=True, exist_ok=True)
    paths = (Path(__file__), CONFIG_PATH, RECOVERY_MODEL, SELECTION, config.artifacts_dir / "products.index",
             config.artifacts_dir / "image_shortlist_ranking.json", V9 / "freeze.json", RECENT400 / "freeze.json")
    report = {"sha256": hashes(paths), "per_category_limit": MAX_PER_GROUP, "datasets": datasets}
    PROTOCOL.write_text(json.dumps(report, indent=2), encoding="utf-8")


def encode(config, ids):
    from transformers import CLIPImageProcessor, CLIPModel

    fingerprint = {"model_revision": MODEL_REVISION, "weights_sha256": file_hash(MODEL_DIR / "model.safetensors"),
                   "config_sha256": file_hash(MODEL_DIR / "config.json"),
                   "preprocessor_sha256": file_hash(MODEL_DIR / "preprocessor_config.json"),
                   "protocol_sha256": file_hash(PROTOCOL)}
    metadata = EMBEDDINGS.with_suffix(".json")
    if metadata.is_file() and EMBEDDINGS.is_file():
        cached = json.loads(metadata.read_text(encoding="utf-8"))
        if cached == {**fingerprint, "vectors_sha256": file_hash(EMBEDDINGS)}:
            with np.load(EMBEDDINGS, allow_pickle=False) as file:
                return dict(zip(file["ids"], file["vectors"], strict=True)), fingerprint
    processor = CLIPImageProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
    model, load_info = CLIPModel.from_pretrained(MODEL_DIR, local_files_only=True, use_safetensors=True,
                                                output_loading_info=True)
    if load_info["mismatched_keys"] or any(key.startswith(("vision_model", "visual_projection"))
                                            for key in load_info["missing_keys"]):
        raise ValueError("FashionCLIP vision weights did not load fully")
    model.eval()
    vectors = []

    def read(pid):
        with Image.open(config.image_root / pid[:3] / f"{pid}.jpg") as photo:
            return photo.convert("RGB")

    started = perf_counter()
    with ThreadPoolExecutor(max_workers=4) as workers, torch.inference_mode():
        for start in range(0, len(ids), 12):
            images = list(workers.map(read, ids[start:start+12]))
            try:
                pixels = processor(images=images, return_tensors="pt")["pixel_values"]
                result = _feature_tensor(model.get_image_features(pixel_values=pixels))
                normalized = torch.nn.functional.normalize(result.float(), dim=1)
                if not torch.isfinite(normalized).all() or (normalized.norm(dim=1) < .99).any():
                    raise ValueError("FashionCLIP returned invalid image vectors")
                vectors.append(normalized.numpy())
            finally:
                for image in images:
                    image.close()
            if start % 120 == 0:
                print("FashionCLIP photos", min(start+12, len(ids)), "/", len(ids), flush=True)
    values = np.vstack(vectors)
    print(f"Encoded {len(ids)} real catalog photos in {perf_counter()-started:.1f}s", flush=True)
    np.savez_compressed(EMBEDDINGS, ids=np.array(ids), vectors=values)
    metadata.write_text(json.dumps({**fingerprint, "vectors_sha256": file_hash(EMBEDDINGS)}, indent=2), encoding="utf-8")
    return dict(zip(ids, values, strict=True)), fingerprint


def with_fashion(records, embeddings):
    output = []
    for row in records:
        query = embeddings[row["source_product_id"]]
        pairs = [{**p, "fashion_margin": float(query @ (embeddings[p["positive"]] - embeddings[p["negative"]]))}
                 for p in row["pairs"]]
        output.append({**row, "pairs": pairs})
    return output


def acc(values):
    values = np.asarray(values)
    return float(np.mean((values > 0) + .5 * (values == 0)))


def measure(records, weight=0.):
    by_kind = {}
    for kind in sorted({row["kind"] for row in records}):
        sample = [r for r in records if r["kind"] == kind]
        values = []
        for row in sample:
            clip, v9, fashion = (np.array([p[key] for p in row["pairs"]])
                                 for key in ("clip_margin", "v9_margin", "fashion_margin"))
            values.append([acc(clip), acc(v9), acc(fashion), acc(v9 + weight * fashion)])
        scores = np.asarray(values)
        resamples = np.random.default_rng(42).integers(len(scores), size=(10000, len(scores)))
        ci = (scores[resamples][:, :, (2, 3)] - scores[resamples][:, :, (0, 1)]).mean(axis=1)
        by_kind[kind] = {"queries": len(sample), "pairs": sum(len(r["pairs"]) for r in sample),
                         **dict(zip(("clip", "v9", "fashion", "v9_plus_fashion"), scores.mean(0).tolist(), strict=True)),
                         "fashion_minus_clip_ci95": np.quantile(ci[:, 0], [.025, .975]).tolist(),
                         "blend_minus_v9_ci95": np.quantile(ci[:, 1], [.025, .975]).tolist()}
    return by_kind


def run(config):
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    for path, expected in protocol["sha256"].items():
        if file_hash(Path(path)) != expected:
            raise ValueError(f"Fixed comparison changed: {path}")
    rows = [r for sample in protocol["datasets"].values() for r in sample]
    ids = sorted({pid for row in rows for pid in
                  (row["source_product_id"], *(p[k] for p in row["pairs"] for k in ("positive", "negative")))})
    embeddings, metadata = encode(config, ids)
    development = with_fashion(protocol["datasets"]["development"], embeddings)
    trials = [{"weight": weight, "development": measure(development, weight)} for weight in WEIGHTS]

    def gain(trial, case):
        result = trial["development"][case]
        return result["v9_plus_fashion"] - result["v9"]

    # The incumbent score can already be perfect on the protected cases.
    # Require more recovered pairs and preserve at least the incumbent accuracy.
    valid = [trial for trial in trials if gain(trial, "recover_missed_match") > 0
             and gain(trial, "protect_correct_duplicate") >= 0]
    selected = max(valid, key=lambda trial: (gain(trial, "recover_missed_match"), -trial["weight"]), default=None)
    comparison = with_fashion(protocol["datasets"]["comparison"], embeddings)
    value = {"scope": "One fixed shared pool of catalog candidate pairs in two previously scored photo sets",
             "model": metadata, "photo_count": len(ids), "comparison": measure(comparison, selected["weight"] if selected else 0.),
             "selection_rule": "Recover more hard pairs without losing incumbent protection accuracy",
             "selected_on_development": selected, "development": trials,
             "pairs": {"development": development, "comparison": comparison}}
    REPORT.write_text(json.dumps(value, indent=2), encoding="utf-8")
    print(json.dumps({key: v for key, v in value.items() if key not in ("pairs", "development")}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run"))
    args = parser.parse_args()
    config = SearchConfig.from_yaml(CONFIG_PATH)
    if args.stage == "prepare":
        prepare(config)
    else:
        run(config)


if __name__ == "__main__":
    main()
