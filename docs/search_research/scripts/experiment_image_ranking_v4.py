"""Select bounded image re-ranking on validation data, then evaluate one final configuration."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import faiss
import numpy as np
from PIL import Image

from scripts.prepare_search_v4 import CONFIG_PATH, FOLDER
from scripts.run_search_auto_v2 import sources
from scripts.train_image_color_prior import ARTIFACT
from src.evaluation.search_metrics import evaluate_rankings
from src.search.auto_evaluation import CatalogLabels
from src.search.clip_faiss import ClipFaissSearch, SearchConfig
from src.search.image_attributes import FIELDS, ImageAttributeRanker
from src.search.image_color_prior import ImageColorPrior, describe_color
from src.search.image_neighbor_evidence import ImageNeighborEvidence
from src.search.review_dataset import file_hash, read_cases

RANK_DEPTH = 128
RIDGE_PATH = Path("artifacts/search/image_attributes_v3.npz")
SETTINGS_PATH = FOLDER / "selection.json"


def hashes(paths):
    return {str(p): file_hash(p) for p in paths}


def frozen_inputs(config, split, *, folder=FOLDER):
    protocol = json.loads((folder / "freeze.json").read_text(encoding="utf-8"))
    for path, expected in protocol["source_sha256"].items():
        if file_hash(Path(path)) != expected:
            raise ValueError(f"Frozen source changed: {path}")
    query_path = folder / split / "queries.jsonl"
    photo_path = folder / split / "photos.sha256.json"
    seal = protocol["splits"][split]
    if file_hash(query_path) != seal["query_sha256"] or file_hash(photo_path) != seal["photos_manifest_sha256"]:
        raise ValueError(f"{split} inputs changed after freeze")
    cases = read_cases(query_path)
    expected = json.loads(photo_path.read_text(encoding="utf-8"))
    paths = [config.image_root / c["image_filename"] for c in cases]
    for path, case in zip(paths, cases):
        if file_hash(path) != expected[case["image_filename"]]:
            raise ValueError(f'Frozen photo changed: {case["query_id"]}')
    return cases, paths, seal


def query_vectors(config, split, paths, seal, *, folder=FOLDER):
    cache = folder / split / "image_inputs.npz"
    annotation = cache.with_suffix(".json")
    encoder_source = hashes([Path("src/search/clip_faiss.py"), Path("src/search/clip_pixels.py"),
                             Path("src/search/image_color_prior.py")])
    if cache.is_file():
        saved = json.loads(annotation.read_text(encoding="utf-8"))
        if saved == {"seal": seal, "encoder": encoder_source, "cache_sha256": file_hash(cache)}:
            with np.load(cache, allow_pickle=False) as loaded:
                return loaded["vectors"], loaded["colors"]
        print(f"{split}: refreshing input cache after source changes", flush=True)
    engine = ClipFaissSearch(config)
    batch_vectors, colors = [], []
    for start in range(0, len(paths), 8):
        images = []
        try:
            for path in paths[start:start+8]:
                with Image.open(path) as photo:
                    image = photo.convert("RGB")
                images.append(image)
                colors.append(describe_color(image))
            batch_vectors.append(engine.encoder.encode_images(images))
        finally:
            for image in images:
                image.close()
        if start % 64 == 0:
            print(f"{split}: encoded {min(start+8,len(paths))}/{len(paths)} actual photos", flush=True)
    vectors = np.vstack(batch_vectors)
    color_array = np.vstack(colors)
    np.savez_compressed(cache, vectors=vectors, colors=color_array)
    annotation.write_text(json.dumps({"seal": seal, "encoder": encoder_source,
                                      "cache_sha256": file_hash(cache)}, indent=2), encoding="utf-8")
    return vectors, color_array


def ridge_prior(config, products):
    # Reuse only training coefficients. The previous serving decision and
    # its 0.5 per-attribute weights are not imported.
    manifest = json.loads(RIDGE_PATH.with_suffix(".json").read_text(encoding="utf-8"))
    if (file_hash(RIDGE_PATH) != manifest["model_sha256"]
            or file_hash(config.artifacts_dir / "products.index") != manifest["index_sha256"]
            or file_hash(config.artifacts_dir / "products.jsonl") != manifest["metadata_sha256"]):
        raise ValueError("Prior ridge artifact provenance mismatch")
    with np.load(RIDGE_PATH, allow_pickle=False) as data:
        return ImageAttributeRanker(data["coefficients"], data["bias"], manifest["classes"], products, (0, 0, 0))


def rows_for_split(config, split):
    cases, paths, seal = frozen_inputs(config, split)
    vectors, descriptors = query_vectors(config, split, paths, seal)
    index = faiss.read_index(str(config.artifacts_dir / "products.index"))
    index.hnsw.efSearch = config.ef_search
    products, families = sources(config)
    labels = CatalogLabels(products, families)
    ids = np.array([row["product_id"] for row in products])
    neighbor = ImageNeighborEvidence(products)
    color = ImageColorPrior.load(ARTIFACT, products, config.artifacts_dir / "products.jsonl")
    ridge = ridge_prior(config, products)
    observations = []
    for case, vector, descriptor in zip(cases, vectors, descriptors):
        blocked = labels.excluded_ids(case)
        eligible = labels.relevant_ids(case)
        vector_batch = vector.reshape(1, -1)
        _, base_rows = index.search(vector_batch, min(1000, 10 + len(blocked)))
        baseline = [ids[j] for j in base_rows[0] if j >= 0 and ids[j] not in blocked][:10]
        distances, offsets = index.search(vector_batch, min(index.ntotal, RANK_DEPTH + len(blocked)))
        keep = np.array([p >= 0 and ids[p] not in blocked for p in offsets[0]], dtype=bool)
        positions = offsets[0][keep][:RANK_DEPTH]
        cosine = distances[0][keep][:RANK_DEPTH]
        if not len(positions):
            raise ValueError("No candidate rows after exclusion")
        predictions = ridge.predict(vector_batch)[0]
        prior = np.column_stack([predictions[ridge.product_codes[f][positions]] for f in FIELDS]).clip(0, 1)
        local = neighbor.components(positions, cosine)
        photo_color = color.candidate_scores(descriptor, positions)
        consensus = np.power(np.prod(.10 + .9 * prior, axis=1), 1/3)
        features = np.column_stack((prior, local, photo_color, consensus))
        observations.append({"case": case["query_id"], "baseline": baseline,
                             "relevant": eligible, "ids": ids[positions],
                             "cosine": cosine, "features": features})
    return observations


def candidates():
    # Candidate terms are in [0,1]. Caps apply to absolute changes in cosine.
    yield {"name": "wide_clip", "weights": [0]*8, "cap": 0., "preserve_first": False}
    recipes = {
        "ridge_color": [0,1,0,0,0,0,0,0],
        "pixel_color": [0,0,0,0,0,0,1,0],
        "neighbor_color": [0,0,0,0,1,0,0,0],
        "neighbor_attributes": [0,0,0,.5,1,.5,0,0],
        "ridge_attributes": [.5,1,.5,0,0,0,0,0],
        "joint_attributes": [0,0,0,0,0,0,0,1],
        "pixel_ridge_color": [0,.6,0,0,0,0,.4,0],
        "photo_attribute_agreement": [.25,.45,.25,.1,.15,.1,.35,.4],
    }
    for name, weights in recipes.items():
        for scale in (.025,.05,.10,.20,.35,.60):
            for keep_first in (False, True):
                yield {"name": name, "weights": [w*scale for w in weights], "cap": scale,
                       "preserve_first": keep_first}


def ranking(row, setting):
    if setting is None:
        return row["baseline"]
    values = row["features"] @ np.asarray(setting["weights"], dtype="float32")
    scores = row["cosine"] + np.minimum(values, setting["cap"])
    order = np.argsort(-scores, kind="stable")
    ids = row["ids"][order].tolist()
    if setting["preserve_first"] and row["baseline"]:
        first = row["baseline"][0]
        ids = [first, *(pid for pid in ids if pid != first)]
    return ids[:10]


def evaluate(rows, setting):
    pairs = [(ranking(row, setting), row["relevant"]) for row in rows]
    result = asdict(evaluate_rankings(pairs))
    result["hit_at_10"] = sum(bool(set(ids) & relevant) for ids, relevant in pairs) / len(pairs)
    return result


def guards(score, baseline):
    return (score["mrr"] > baseline["mrr"] and score["ndcg_at_10"] > baseline["ndcg_at_10"]
            and score["hit_at_10"] >= baseline["hit_at_10"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("valid", "test"))
    args = parser.parse_args()
    backend = SearchConfig.from_yaml(CONFIG_PATH)
    config = replace(backend, image_backend="onnx")
    code = hashes([Path(__file__), Path("src/search/image_color_prior.py"), Path("src/search/image_neighbor_evidence.py"),
                   Path("src/search/image_attributes.py"), ARTIFACT, ARTIFACT.with_suffix(".json"),
                   RIDGE_PATH, RIDGE_PATH.with_suffix(".json"), FOLDER / "freeze.json"])
    if args.split == "test":
        selection = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        if selection["source_sha256"] != code or not selection.get("selected"):
            raise ValueError("Test requires a locked validation selection from this code and artifacts")
    rows = rows_for_split(config, args.split)
    baseline = evaluate(rows, None)
    print("BASELINE", baseline, flush=True)
    if args.split == "valid":
        trials = [{"settings": setting, "metrics": evaluate(rows, setting)} for setting in candidates()]
        passing = [trial for trial in trials if guards(trial["metrics"], baseline)]
        def gain(trial):
            score = trial["metrics"]
            mrr = (score["mrr"] - baseline["mrr"]) / baseline["mrr"]
            ndcg = (score["ndcg_at_10"] - baseline["ndcg_at_10"]) / baseline["ndcg_at_10"]
            return min(mrr, ndcg), mrr + ndcg
        best = max(passing, key=gain) if passing else None
        selection = {"baseline": baseline, "selected": best, "trials": trials,
                     "passing_trials": len(passing), "selection": "Both metrics increase; hit@10 does not decrease. Maximize smaller relative gain.",
                     "source_sha256": code}
        SETTINGS_PATH.write_text(json.dumps(selection, indent=2), encoding="utf-8")
        print(f"PASSING {len(passing)}/{len(trials)} SELECTED {best}", flush=True)
        return
    setting = selection["selected"]["settings"]
    improved = evaluate(rows, setting)
    report = {"baseline": baseline, "selected": improved, "settings": setting,
              "quality_gate_passed": guards(improved, baseline),
              "selection_sha256": file_hash(SETTINGS_PATH),
              "recall_ceiling": sum(bool(set(row["ids"]) & row["relevant"]) for row in rows) / len(rows),
              "per_query": [{"query_id": r["case"], "relevant_count": len(r["relevant"]),
                             "baseline": r["baseline"], "selected": ranking(r, setting),
                             "baseline_hits": [p in r["relevant"] for p in r["baseline"]],
                             "selected_hits": [p in r["relevant"] for p in ranking(r, setting)]} for r in rows]}
    output = Path("docs/search_image_v4_experiment_20261126.json")
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("TEST", improved, "PASS", report["quality_gate_passed"], flush=True)


if __name__ == "__main__":
    main()
