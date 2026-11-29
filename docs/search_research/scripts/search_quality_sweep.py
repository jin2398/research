"""Build FashionCLIP evidence for a bounded, v9-compatible search experiment."""

from __future__ import annotations

import hashlib
import itertools
import json
import shutil
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from scripts import experiment_fashion_clip_rerank as fashion
from scripts.audit_image_ndcg_paths import SETS
from scripts.evaluate_image_patch_matching import load_baseline
from scripts.experiment_fashion_clip_attribute_rerank import MODEL, RESULT, AttributeHeads
from scripts.experiment_fashion_clip_group_retrieval import label_evidence
from scripts.experiment_fashion_clip_semantic_rerank import prompts, text_embeddings
from scripts.experiment_image_candidate_rescue import inputs
from scripts.experiment_image_missed_match_recovery import FOLDER as LAST_TEST
from scripts.experiment_image_ndcg_ranker import CandidateLists
from scripts.experiment_image_ranking_v4 import frozen_inputs, query_vectors
from scripts.experiment_image_ranking_v5 import intervals
from scripts.experiment_image_ranking_v6 import metrics
from scripts.prepare_search_v7 import FOLDER as V7
from scripts.prepare_search_v7 import PRIOR_PATHS, V6, freeze
from scripts.prepare_search_v8 import FOLDER as V8
from scripts.prepare_search_v10 import CONFIG_PATH
from src.search.clip_faiss import SearchConfig
from src.search.image_attribute_retrieval import probability
from src.search.image_shortlist_ranking import group_inputs
from src.search.review_dataset import file_hash

WIDTHS = (8, 16, 32, 0)


@dataclass
class Evidence:
    query: fashion.Query
    catalog_groups: np.ndarray
    baseline_confidence: np.ndarray
    attribute_confidence: np.ndarray
    text_similarity: np.ndarray | None = None


class Sweep:
    def __init__(self, folder):
        self.folder = folder
        self.config = replace(SearchConfig.from_yaml(CONFIG_PATH), image_backend="onnx")
        bundle = load_baseline(self.config)
        self.products = bundle[0]
        self.builder = CandidateLists(self.config, bundle)
        record = json.loads(RESULT.read_text(encoding="utf-8"))
        if file_hash(MODEL) != record["model_sha256"]:
            raise ValueError("FashionCLIP attribute model no longer matches its development record")
        self.counts = record["training"]["class_counts"]
        self.classifier = AttributeHeads(512, [len(count) for count in self.counts])
        self.classifier.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
        self.classifier.eval()

    @property
    def ids(self):
        return self.builder.ids

    def _fashion_vectors(self, rows):
        warm_cache = fashion.CACHE
        private_cache = self.folder / "fashion_vectors.npz"
        if not private_cache.exists() and warm_cache.is_file():
            staging = private_cache.with_suffix(".copying")
            shutil.copyfile(warm_cache, staging)
            staging.replace(private_cache)
        fashion.CACHE = private_cache
        try:
            return fashion.ensure_vectors(self.config, self.builder,
                                          [replace(row, representatives=np.empty(0, dtype="int64")) for row in rows])
        finally:
            fashion.CACHE = warm_cache

    def collect(self, folder, *, test=False):
        cases, vectors, colors = inputs(self.config, folder)
        indices = (range(len(cases)) if test else sorted(range(len(cases)), key=lambda i: hashlib.sha256(
            ("fashion-rerank-994:" + cases[i]["query_id"]).encode()).digest())[:fashion.DEV_COUNT])
        builder = self.builder
        ranker = builder.ranker
        joint = ranker.reference
        data = []
        for i in indices:
            case = cases[i]
            relevant = builder.catalog.relevant_ids(case)
            excluded = frozenset(builder.positions[pid] for pid in builder.catalog.excluded_ids(case))
            original = builder.make(case["query_id"], vectors[i], colors[i], excluded, relevant)
            pool, groups = builder.capture.pool, builder.capture.groups
            logits = (pool.features / joint.scales) @ joint.coefficients
            expected = .75 * ranker.model.posterior(group_inputs(pool)) + .25 * probability(logits / 1.5)
            source = builder.positions[case["source_product_id"]]
            offsets = {pid: j for j, pid in enumerate(pool.rows)}
            head = np.array([offsets[pid] for pid in original.rows[original.head]])
            ordered = np.argsort(-pool.cosine, kind="stable")
            _, first = np.unique(pool.groups[ordered], return_index=True)
            representatives = pool.rows[ordered[first]]
            prior = pool.cosine + ranker.weight * np.sqrt(expected[pool.groups])
            query = fashion.Query(case["query_id"], source, pool.rows, pool.groups, representatives,
                                  head, prior, expected, relevant)
            data.append((query, groups))

        photos = self._fashion_vectors([query for query, _ in data])
        catalog_codes = builder.original.catalog.group_codes
        logits = label_evidence(self.classifier, self.counts, [row for row, _ in data], photos, catalog_codes)
        full_prompts = {int(group): prompts(self.products[pid])[3] for query, groups in data
                        for group, pid in zip(groups, query.representatives, strict=True)}
        text = self._text_bank(sorted(set(full_prompts.values())))
        result = []
        for j, (query, groups) in enumerate(data):
            attribute = probability(logits[j, groups] / 1.4)
            semantic = np.stack([text[full_prompts[int(group)]] for group in groups]) @ photos[query.source]
            result.append(Evidence(query, groups, query.confidence, attribute, semantic))
        print(f"Prepared {len(result)} queries from {folder.name}", flush=True)
        return result

    def _text_bank(self, prompts_needed):
        target = self.folder / "fashion_text_vectors.npz"
        values = {}
        if target.is_file():
            with np.load(target, allow_pickle=False) as cache:
                values = dict(zip(cache["prompts"], cache["vectors"], strict=True))
        missing = [prompt for prompt in prompts_needed if prompt not in values]
        if missing:
            values.update(text_embeddings(self.config, missing))
            temporary = target.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez(stream, prompts=np.asarray(list(values)), vectors=np.stack(list(values.values())))
            temporary.replace(target)
        return values

    def development(self):
        return {name: self.collect(folder) for name, folder in SETS if name != "earlier300"}

    def reserve_holdout(self, folder, previous_runs):
        previous = (V6 / "test/queries.jsonl", V7 / "valid/queries.jsonl", V7 / "test/queries.jsonl",
                    V8 / "test/queries.jsonl", *(root / "test/queries.jsonl" for _, root in SETS),
                    LAST_TEST / "test/queries.jsonl", *previous_runs)
        freeze(folder, {"test": 400}, (*PRIOR_PATHS, *previous), f"{folder.name}-image-catalog-20261129",
               partition_map={"valid": "test", "test": "test"})

    def fresh(self, folder):
        _, paths, seal = frozen_inputs(self.config, "test", folder=folder)
        query_vectors(self.config, "test", paths, seal, folder=folder)
        return {"independent": self.collect(folder, test=True)}


def policies(width):
    for mix, text_weight, attr_weight, limit in itertools.product((.25, .60), (0., .04, .09),
                                                                 (.10, .35), (4, 10)):
        yield {"width": width, "mix": mix, "text_weight": text_weight, "attr_weight": attr_weight, "limit": limit}


def narrow(evidence, width, mix):
    row = evidence.query
    merged = (1-mix) * evidence.baseline_confidence + mix * evidence.attribute_confidence
    order = np.argsort(-merged, kind="stable")
    keep = np.unique(np.r_[row.groups[row.head], order[:width] if width else order])
    retained = np.isin(row.groups, keep)
    positions = np.flatnonzero(retained)
    groups = np.searchsorted(keep, row.groups[retained])
    head = np.searchsorted(positions, row.head)
    result = replace(row, candidates=row.candidates[retained], groups=groups, head=head,
                     representatives=row.representatives[keep], confidence=merged[keep], prior=row.prior[retained])
    text = evidence.text_similarity[keep]
    text = (text-text.mean()) / max(float(text.std()), .025)
    return result, np.sqrt(merged[keep]), text


def evaluate(folds, ids, policy=None):
    total_before, total_after, details = [], [], {}
    for name, entries in folds.items():
        if policy is None:
            rows = [value.query for value in entries]
            values = [np.empty(0)] * len(rows)
            measured, pairs = fashion.evaluate(rows, values, ids)
            total_before.extend(pairs)
        else:
            narrowed = [narrow(value, policy["width"], policy["mix"]) for value in entries]
            rows = [row for row, _, _ in narrowed]
            values = [policy["attr_weight"]*attr + policy["text_weight"]*text for _, attr, text in narrowed]
            measured, pairs = fashion.evaluate(rows, values, ids, {"weight": 1., "limit": policy["limit"],
                                                                     "margin": .02, "cap": 10})
            total_before.extend((ids[row.candidates[row.head]].tolist(), row.relevant) for row in rows)
        total_after.extend(pairs)
        details[name] = measured
    result = {"metrics": metrics(total_after), "folds": details,
              "new_hits": sum(row["new_hits"] for row in details.values())}
    return result, total_before, total_after


def run_width(folds, ids, width):
    baseline, _, _ = evaluate(folds, ids)
    trials = [{"policy": policy, "result": evaluate(folds, ids, policy)[0]} for policy in policies(width)]
    return {"baseline": baseline, "trials": trials}


def verify(folds, ids, policy):
    selected, before, after = evaluate(folds, ids, policy)
    return {"baseline": metrics(before), "selected": selected, "paired_95pct": intervals(before, after)}
