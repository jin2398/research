"""Serving-only visual and semantic stages for the frozen image ranker."""

from __future__ import annotations

from src.search import frozen_image_inference as inference

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.search.image_attribute_retrieval import probability


STAGE_POLICY = Path("config/search_frozen_image_stages.json")
SERVING_FOLD = "serving"


@dataclass(frozen=True)
class StagePolicy:
    fashion_classifier_sha256: str
    fashion_counts: list[list[int]]
    fashion_rank: dict
    crop_rank: dict
    color_arm: str
    catalog_rank: dict
    lora_rank: tuple[dict, dict, dict]
    text_alignment: dict
    text_pool: dict
    caption_rank: tuple[dict, dict, dict]
    assets: dict

    @classmethod
    def load(cls, path=STAGE_POLICY):
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.pop("schema_version", None) != 1:
            raise ValueError(f"Unsupported image stage policy schema in {path}")
        saved["lora_rank"] = tuple(saved["lora_rank"])
        saved["caption_rank"] = tuple(saved["caption_rank"])
        return cls(**saved)


def early_rank(runtime, request):
    """Build the image candidate folds and apply the pinned pre-LoRA ranker."""
    experiment, policy = runtime.experiment, runtime.stage_policy
    folds = {SERVING_FOLD: [request]}
    slates, views = inference._base_slates(experiment, folds)
    products, crops = runtime.visual_features(views)
    query, narrow, group_ids = views[SERVING_FOLD][0]
    narrowed = {SERVING_FOLD: [narrow]}
    row_codes = experiment.builder.original.catalog.codes
    classifier = runtime.classifier
    scores = inference._inference(classifier, runtime.fashion_counts, narrowed, products, row_codes)
    reranked = inference._rank_views(
        narrowed, products, scores, policy.fashion_rank, policy.crop_rank["visual_mix"],
        policy.crop_rank["attribute_mix"], crops, classifier, runtime.fashion_counts, row_codes)

    whole, = inference._label_evidence(classifier, policy.fashion_counts, [query], products, experiment.codes)
    cropped, = inference._label_evidence(classifier, policy.fashion_counts, [query], crops, experiment.codes)
    visual = {SERVING_FOLD: [
        inference._Evidence(query, group_ids, query.confidence, probability(whole[group_ids] / 1.4),
                           runtime.shared.words[group_ids] @ products[request.source])
    ]}
    predictions = inference._evaluate_posteriors(slates, runtime.utility_checkpoint)
    rescored = inference._color_arm(experiment, inference._fuse(predictions, visual), folds,
                                   policy.color_arm, models=runtime.color_models)
    prepared = inference._assemble_evidence(
        experiment, rescored, reranked, visual, {request.key: cropped}, policy.color_arm)

    (slate, bases, arms), = prepared[SERVING_FOLD]
    (_, seed, _), _ = inference._order_by_pattern(
        (slate, bases, arms), request.vector, runtime.texture(), runtime.pattern_settings)
    dual, counts = runtime.dual
    estimate = inference._posteriors(
        dual, counts, np.r_[request.vector, products[request.source]], experiment.codes)
    field, mix_text = policy.catalog_rank["evidence"].split("_")
    mix = float(mix_text)
    semantic = np.log(estimate[field][group_ids].clip(1e-7))
    original = np.log(arms["fashion_color"].clip(1e-8))
    prior = probability((1 - mix) * original + mix * semantic)
    rank = inference._assign_coverage(slate, seed, prior, **policy.catalog_rank["options"])
    return request.source, slate, inference._representatives(slate, slate.groups[rank]), rank, prior


def late_rank(runtime, request, early):
    """Apply the frozen LoRA and caption policies to a prepared upload."""
    experiment, shared, policy = runtime.experiment, runtime.shared, runtime.stage_policy
    source, slate, reps, _, _ = early
    needed = np.unique(np.r_[source, slate.rows[reps]])
    before, teacher, fresh = runtime.lora_vectors(needed)
    first = inference._rank_reference_embeddings([early], needed, before, teacher, policy.lora_rank)
    ids = experiment.builder.ids
    kept = inference._current_order_embeddings(first, needed, fresh, runtime.consensus_policy)
    metadata = [(source, request.vector, np.asarray(sorted(request.blocked), dtype=np.int64))]
    records = inference._replay_latest(experiment, kept, teacher, shared.alignment, shared.prototypes,
                                       policy.text_alignment, metadata=metadata)

    prepared = inference._in_pool_records(records)
    pool_policy = {key: value for key, value in policy.text_pool.items() if key != "signal"}
    row, = prepared[policy.text_pool["signal"]]
    order, prior = inference._choose_order(*row, **pool_policy)
    (slate, reps, earlier, _, _, evidence, trained, vector, blocked), = records
    pool = [(slate, reps, earlier, order, prior, evidence, trained, vector, blocked)]

    with torch.no_grad():
        _, _, _, _, photo, _ = kept[0]
        photo_map = [(int(photo), inference._attribute_scores(
            shared.alignment, shared.prototypes, teacher[photo])[0])]
    scores = inference._prepare_signals(experiment, pool, teacher, photo_map, shared.words,
                                                (shared.head, shared.center, shared.spread))

    def rank(options):
        arguments = {key: value for key, value in options.items() if key != "signal"}
        row, = scores[options["signal"]]
        return inference._choose_order(*row, **arguments)

    base, caption, combined = (rank(options) for options in policy.caption_rank)
    codes = experiment.codes[experiment.group_for_row[slate.rows[reps]]]
    attribute = probability(sum(values[codes[:, i]] for i, values in enumerate(trained)))
    candidates = inference._Candidates(ids[slate.rows], slate.groups, slate.cosine, slate.group_sizes,
                                              slate.relevant, *base, *caption, *combined, attribute)
    return candidates, {source: teacher[np.searchsorted(needed, source)]}
