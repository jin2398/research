"""Compare FashionCLIP's photo and catalog-description signals on v9 candidates."""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from scripts.audit_image_ndcg_paths import SETS
from scripts.evaluate_image_patch_matching import load_baseline
from scripts.experiment_fashion_clip_rerank import HOLDOUT, MODEL_DIR, bound, collect, ensure_vectors, evaluate, fashion_scores
from scripts.experiment_image_ndcg_ranker import CandidateLists
from scripts.experiment_image_ranking_v4 import frozen_inputs, hashes, query_vectors
from scripts.experiment_image_ranking_v5 import intervals
from scripts.prepare_search_v10 import CONFIG_PATH
from src.search.clip_faiss import SearchConfig, _feature_tensor
from src.search.review_dataset import file_hash

FOLDER = Path("data/search_eval/image_fashion_clip_rerank_20261129")
LOCK = FOLDER / "semantic_selection.json"
REPORT = Path("docs/search_image_fashion_clip_semantic_rerank_20261129.json")

PATTERNS = {"solid": "plain solid fabric", "all over pattern": "an all-over print", "front print": "a front print",
            "dot": "polka dots", "stripe": "stripes", "check": "a checkered pattern",
            "placement print": "a localized graphic print", "application/3d": "raised appliqué"}


def prompts(product):
    category = str(product["category_small"]).lower()
    color = str(product["color"]).lower()
    pattern = str(product["pattern"]).lower()
    pattern = PATTERNS.get(pattern, pattern)
    return (f"a fashion catalog photo of {category}", f"a fashion catalog photo of {color} clothing",
            f"a close-up of clothing with {pattern}", f"a fashion catalog photo of {color} {category} with {pattern}")


def text_embeddings(config, texts):
    from transformers import CLIPModel, CLIPTokenizerFast

    tokenizer = CLIPTokenizerFast.from_pretrained(config.model_name, cache_dir=config.model_cache_dir,
                                                     local_files_only=True)
    model = CLIPModel.from_pretrained(MODEL_DIR, use_safetensors=True, local_files_only=True).eval()
    if tokenizer.vocab_size != model.config.text_config.vocab_size:
        raise ValueError("The local CLIP tokenizer vocabulary is incompatible with FashionCLIP")
    result = []
    with torch.inference_mode():
        for i in range(0, len(texts), 48):
            tokens = tokenizer(texts[i:i+48], return_tensors="pt", padding=True, truncation=True)
            features = _feature_tensor(model.get_text_features(**tokens))
            result.extend(torch.nn.functional.normalize(features.float(), dim=1).numpy())
    data = np.stack(result)
    if not np.isfinite(data).all() or (np.linalg.norm(data, axis=1) < .99).any():
        raise ValueError("Invalid FashionCLIP text embeddings")
    print("FashionCLIP label descriptions encoded", len(texts), flush=True)
    return dict(zip(texts, data, strict=True))


def signals(config, builder, products, datasets):
    all_rows = [row for rows in datasets.values() for row in rows]
    pictures = ensure_vectors(config, builder, all_rows)
    product_prompts = {int(pid): prompts(products[pid]) for row in all_rows for pid in row.representatives}
    bank = text_embeddings(config, sorted({prompt for value in product_prompts.values() for prompt in value}))
    text_by_product = {pid: np.stack([bank[prompt] for prompt in values]) for pid, values in product_prompts.items()}
    output = {}
    for name, rows in datasets.items():
        arrays = []
        for row, visual in zip(rows, fashion_scores(rows, pictures), strict=True):
            text = np.stack([text_by_product[pid] for pid in row.representatives]) @ pictures[row.source]
            attrs = text[:, :3] @ np.array([.40, .38, .22], dtype="float32")
            arrays.append(np.stack((visual, attrs, text[:, 3])))
        output[name] = arrays
    return output


def scores(rows, banks, ids, policy=None):
    if policy is None:
        return evaluate(rows, (bank[0] for bank in banks), ids)
    weights = np.array(policy["score_weights"], dtype="float32")
    combined = (weights @ bank for bank in banks)
    return evaluate(rows, combined, ids, {"weight": 1., "limit": policy["limit"],
                                         "margin": policy["margin"], "cap": policy["cap"]})


def choose(datasets, banks, ids, signature):
    baseline = {name: scores(rows, banks[name], ids)[0] for name, rows in datasets.items()}
    mixtures = ((1., 1., 1.), (.5, 2., 2.), (1., 0., 2.), (1., 2., 0.), (2., 1., 1.), (2., 2., 2.),
                (4., 2., 2.), (0., 2., 2.), (0., 4., 4.), (2., 0., 0.))
    trials = []
    for weights, limit, margin, cap in itertools.product(mixtures, (2, 4, 10), (.02, .065), (4, 10)):
        policy = {"score_weights": weights, "limit": limit, "margin": margin, "cap": cap}
        observed = {name: scores(rows, banks[name], ids, policy)[0] for name, rows in datasets.items()}
        trials.append({"policy": policy, "scores": observed})

    def gain(record):
        return min(record["scores"][name]["metrics"]["ndcg_at_10"] - baseline[name]["metrics"]["ndcg_at_10"]
                   for name in baseline)

    passed = [trial for trial in trials if gain(trial) > 0 and any(trial["policy"]["score_weights"][1:])]
    chosen = max(passed, key=gain, default=None)
    result = {"scope": "Previously evaluated query samples", "baseline": baseline, "trials": trials,
              "passing": len(passed), "selected": chosen, "source_sha256": signature}
    LOCK.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("DEVELOPMENT", "passing", len(passed), "chosen", chosen, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "test"))
    stage = parser.parse_args().stage
    config = replace(SearchConfig.from_yaml(CONFIG_PATH), image_backend="onnx")
    bundle = load_baseline(config)
    builder = CandidateLists(config, bundle)
    signature = hashes([Path(__file__), Path("scripts/experiment_fashion_clip_rerank.py"), HOLDOUT / "freeze.json",
                        config.artifacts_dir / "image_shortlist_ranking.json", MODEL_DIR / "config.json"])
    if stage == "dev":
        datasets = {name: collect(config, builder, folder, sample=True) for name, folder in SETS if name != "earlier300"}
        choose(datasets, signals(config, builder, bundle[0], datasets), builder.ids, signature)
        return
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    if not lock["selected"] or lock["source_sha256"] != signature:
        raise ValueError("Independent comparison requires a locked development selection")
    _, photos, seal = frozen_inputs(config, "test", folder=HOLDOUT)
    query_vectors(config, "test", photos, seal, folder=HOLDOUT)
    rows = collect(config, builder, HOLDOUT, sample=False)
    banks = signals(config, builder, bundle[0], {"test": rows})["test"]
    old, prior = scores(rows, banks, builder.ids)
    new, ranked = scores(rows, banks, builder.ids, lock["selected"]["policy"])
    result = {"baseline": old, "selected": new, "policy": lock["selected"]["policy"], "oracle": bound(rows, builder.ids),
              "paired_95pct": intervals(prior, ranked), "selection_sha256": file_hash(LOCK),
              "targets_met": new["metrics"]["mrr"] >= .55 and new["metrics"]["ndcg_at_10"] >= .50}
    REPORT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("TEST", result, flush=True)


if __name__ == "__main__":
    main()
