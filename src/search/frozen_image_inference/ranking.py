"""Rank the image candidate groups and choose the highest scoring product offers."""

from __future__ import annotations

from dataclasses import dataclass
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from src.search.image_attribute_retrieval import probability
from torch import nn
import itertools
import json
import numpy as np
import torch

from . import catalog as _stage_catalog
from . import constants as _stage_constants
from . import guards as _stage_guards
from . import semantics as _stage_semantics
from . import vision as _stage_vision


@dataclass
class _Case:
    order: np.ndarray
    groups: np.ndarray
    sizes: np.ndarray
    positions: np.ndarray
    products: np.ndarray
    features: np.ndarray
    prior: np.ndarray
    correct_group: int | None
    gains: np.ndarray


def _incumbent(row, policy):
    signal = _stage_guards._inspect(row)
    if signal is None or signal[0] < policy["confidence"] or signal[1] < policy["agreement"]:
        return row.current
    options = [proposal for proposal in signal[2] if proposal[3] <= policy["max_delay"]
               and np.all(proposal[2] >= -policy["tail_budget"])]
    return max(options, key=lambda proposal: (proposal[1], proposal[2][0]))[0] if options else row.current


def _color_inputs(vectors, histograms, use_clip):
    color = torch.from_numpy(histograms)
    return torch.cat((_stage_catalog._features(vectors), 5. * color), dim=1) if use_clip else color


def _color_model(width, colors):
    return nn.Sequential(nn.Linear(width, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(.18),
                         nn.Linear(128, colors))


def _expected(case, center, scale, coefficient):
    features = (case.features - center) / scale
    logits = case.prior + features @ coefficient
    posterior = np.exp(logits - logsumexp(logits))
    benefit = posterior / np.maximum(1., _stage_constants._IDEAL[np.minimum(case.sizes, 10)])
    return _stage_constants._DISCOUNT[case.positions] * (
        benefit[case.groups[case.products]] - benefit[case.groups[case.order[case.positions]]])


def _expected_utility_rank(slate, baseline, posterior, *, prefix, reciprocal, coverage, visual, inertia, normalization, guard="none"):
    """Balance discounted relevance and first-hit value for each position."""
    groups = slate.groups
    normalizers = np.maximum(1., _stage_constants._IDEAL[np.minimum(10, slate.group_sizes)]) ** normalization
    discounted_relevance = (posterior / normalizers)[groups]
    visual = visual * (slate.cosine - slate.cosine.max())
    baseline_priority = np.zeros(len(groups))
    baseline_priority[baseline] = _stage_constants._DISCOUNT[:len(baseline)]
    preference = visual + inertia * baseline_priority
    first_value = posterior.copy()
    available = np.ones(len(groups), dtype=bool)
    order = baseline.copy()
    available[order[:prefix]] = False
    first_value[groups[order[:prefix]]] = 0.
    deadlines = np.full(len(posterior), len(order), dtype=np.int64)
    if guard != "none":
        due = np.arange(len(slate.head)) if guard == "first_rank" else len(order) - 1
        np.minimum.at(deadlines, groups[slate.head], due)
        deadlines[groups[order[:prefix]]] = len(order)
    for position in range(prefix, len(order)):
        unseen_bonus = (reciprocal / (position + 1) + coverage) * first_value[groups]
        value = _stage_constants._DISCOUNT[position] * (discounted_relevance + preference) + unseen_bonus
        allowable = available
        if guard != "none":
            # A due date is tight when every slot through it is needed to
            # introduce the reference groups still due in that span.
            cumulative = np.cumsum(np.bincount(deadlines, minlength=len(order) + 1))[:len(order)]
            tight = np.flatnonzero(cumulative[position:] >= np.arange(1, len(order) - position + 1))
            if len(tight):
                allowable = available & (deadlines[groups] <= position + tight[0])
        row = int(np.where(allowable, value, -np.inf).argmax())
        order[position] = row
        available[row] = False
        first_value[groups[row]] = 0.
        deadlines[groups[row]] = len(order)
    return order


def _assign_coverage(slate, coverage_order, posterior, *, prefix, reciprocal, visual, inertia, normalization,
                    coverage_bonus=0., coverage_mix=0., retain=True, max_first_delay=None):
    """Optimize ranking after choosing which attribute groups must be represented."""
    groups = slate.groups
    fixed = coverage_order[:prefix]
    candidates = np.setdiff1d(np.arange(len(groups)), fixed)
    candidate_groups = groups[candidates]
    must_keep = np.setdiff1d(groups[coverage_order], groups[fixed]) if retain else np.empty(0, dtype=np.int64)
    normalizers = np.maximum(1., _stage_constants._IDEAL[np.minimum(10, slate.group_sizes)]) ** normalization
    relevance = (posterior / normalizers)[groups]
    relevance += visual * (slate.cosine - slate.cosine.max())
    relevance[coverage_order] += inertia * _stage_constants._DISCOUNT[:len(coverage_order)]
    ordered = np.argsort(-relevance[candidates], kind="stable")
    _, first = np.unique(candidate_groups[ordered], return_index=True)
    representatives = ordered[first]
    new_group = np.zeros(len(candidates))
    coverage_probability = posterior if not coverage_mix else (1 - coverage_mix) * posterior + coverage_mix * slate.v9
    new_group[representatives] = coverage_probability[candidate_groups[representatives]]
    new_group[np.isin(candidate_groups, groups[fixed])] = 0.
    required = representatives[np.isin(candidate_groups[representatives], must_keep)]
    positions = np.arange(prefix, len(coverage_order))
    values = _stage_constants._DISCOUNT[positions, None] * relevance[candidates]
    values += (reciprocal / (positions[:, None] + 1.) + coverage_bonus) * new_group
    # Select every required group before maximizing the bounded rank utility.
    priority = 1. + np.abs(values).max() * 2 * len(positions)
    if max_first_delay is None:
        values[:, required] += priority
    else:
        first = np.full(len(posterior), len(coverage_order), dtype=np.int64)
        np.minimum.at(first, groups[coverage_order], np.arange(len(coverage_order)))
        due = first[candidate_groups[required]] + max_first_delay
        values[:, required] += np.where(positions[:, None] <= due, priority, -priority)
    ranks, columns = linear_sum_assignment(values, maximize=True)
    if not np.array_equal(ranks, np.arange(len(positions))) or not np.isin(required, columns).all():
        raise ValueError("The assigned list would lose reserved coverage")
    return np.r_[fixed, candidates[columns]]


def _assemble_evidence(experiment, slates, reference, visual, crop_logits, color_arm):
    data = {}
    for name, entries in slates.items():
        data[name] = []
        for (slate, scores), (v9, crop, labels), contrast in zip(entries, reference[name], visual[name], strict=True):
            if not np.array_equal(v9, slate.rows[slate.head]) or labels != slate.relevant:
                raise ValueError("The development candidate lists differ")
            lookup = {product: i for i, product in enumerate(slate.rows)}
            crop_order = np.array([lookup[product] for product in crop], dtype=np.int64)
            arms = {"v9": slate.v9, "clip_trained": scores["residual"], "fashion_color": scores[color_arm]}
            if crop_logits:
                crop = probability(crop_logits[contrast.query.key][contrast.catalog_groups] / 1.4)
                whole = contrast.attribute_confidence
                adjustment = np.log(crop.clip(1e-6)) - np.log(whole.clip(1e-6))
                for mix in (.20, .45, .70):
                    arms[f"crop_{mix}"] = probability(np.log(scores[color_arm].clip(1e-8)) + mix * adjustment)
                arms["fashion_attributes"] = whole
                arms["text_similarity"] = contrast.text_similarity
            source = (experiment.builder.ids[contrast.query.source] if contrast.query.source >= 0 else None)
            bases = {"v9": slate.head, "fashion_crop": crop_order, "source_family": experiment.families.get(source)}
            data[name].append((slate, bases, arms))
    return data


def _first_hit(row, order):
    found = np.flatnonzero(np.isin(row.ids[order], list(row.relevant)))
    return int(found[0]) if len(found) else len(order)


def _rank_views(folds, features, label_scores, policy, visual_mix, attribute_mix, cropped, classifier, counts, codes):
    if attribute_mix:
        cropped_labels = _stage_vision._inference(classifier, counts, folds, cropped, codes)
    reports = {}
    for name, queries in folds.items():
        photo_scores = _stage_vision._fashion_scores(queries, features)
        if visual_mix:
            crop_scores = [np.stack([features[pid] for pid in row.representatives]) @ cropped[row.source]
                           for row in queries]
            photo_scores = [(1 - visual_mix) * full + visual_mix * partial
                            for full, partial in zip(photo_scores, crop_scores, strict=True)]
        labels_for_fold = label_scores[name]
        if attribute_mix:
            labels_for_fold = [(1 - attribute_mix) * full + attribute_mix * partial
                               for full, partial in zip(labels_for_fold, cropped_labels[name], strict=True)]
        results = []
        for row, photo, labels in zip(queries, photo_scores, labels_for_fold, strict=True):
            combined = policy["photo_weight"] * photo + policy["label_weight"] * labels
            score = row.prior + policy["weight"] * combined[row.groups]
            order = _stage_vision._rank(row, score, limit=policy["limit"], margin=policy["margin"], cap=policy["cap"])
            results.append((row.candidates[row.head], row.candidates[order], row.relevant))
        reports[name] = results
    return reports


def _fuse(datasets, fashion):
    output = {}
    for name, rows in datasets.items():
        combined = []
        for (slate, scores), contrast in zip(rows, fashion[name], strict=True):
            query = contrast.query
            if (not np.array_equal(slate.rows, query.candidates)
                    or not np.array_equal(slate.groups, query.groups)
                    or not np.array_equal(slate.head, query.head)
                    or slate.relevant != query.relevant):
                raise ValueError(f"Different candidate order or relevance for {query.key}")
            text = contrast.text_similarity
            semantic = (text - text.mean()) / max(float(text.std()), .025)
            attributes = contrast.attribute_confidence
            for model, weight, text_weight in itertools.product(
                    ("v9", "residual", "hard_misses"), (.30, .65), (0., .28, .65)):
                tag = f"{model}:{weight}:{text_weight}"
                mixture = (1 - weight) * scores[model] + weight * attributes
                scores[tag] = probability(np.log(mixture.clip(1e-8)) + text_weight * semantic)
            combined.append((slate, scores))
        output[name] = combined
    return output


def _first_match(ranked, relevant):
    return next((i for i, pid in enumerate(ranked, 1) if pid in relevant), 11)


def _order_by_pattern(entry, vector, descriptor, settings):
    slate, bases, arms = entry
    _, selected, joint, seed, texture = settings
    entries, normalizers = _candidate_layout(slate, bases, arms, {selected["seed"]: seed}, joint)
    old, candidates = entries[selected["seed"]]
    photo = arms["fashion_color"]
    baseline = _restore(old, slate.groups, candidates, photo, photo, normalizers, **selected["options"])
    clip, full = texture.predict(vector, descriptor)
    patterns = np.full(len(slate.v9), -1, dtype=np.int64)
    patterns[slate.groups] = texture.codes[slate.rows]
    if np.any(patterns < 0):
        raise ValueError("A candidate group had no texture label")
    delta = np.log(full[patterns].clip(.005)) - np.log(clip[patterns].clip(.005))
    original = np.log(photo.clip(1e-8))
    forecasts = {"control": photo}
    for weight in (.20, .55, 1.0):
        forecasts[f"relative_{weight}"] = probability(original + weight * delta.clip(-1.8, 1.8))
        forecasts[f"absolute_{weight}"] = probability(original + weight * np.log(full[patterns].clip(.005)))
    return (slate, baseline, forecasts), (texture.patterns[clip.argmax()], texture.patterns[full.argmax()])


def _ranking(slate, bases, arms, policy):
    if "coverage_policy" in policy:
        covered = _ranking(slate, bases, arms, policy["coverage_policy"])
        return _assign_coverage(slate, covered, arms[policy["evidence"]], **policy["options"])
    return _expected_utility_rank(slate, bases[policy["base"]], arms[policy["evidence"]], **policy["options"])


@dataclass
class _Actions:
    positions: np.ndarray
    products: np.ndarray
    features: np.ndarray
    gains: np.ndarray


def _proposals(groups, cosine, order):
    ranked = groups[order]
    first = _stage_semantics._cached_finish_first_positions(ranked, int(groups.max()) + 1)
    repeats = np.flatnonzero(first[ranked] < np.arange(len(order)))
    unranked = np.setdiff1d(np.arange(len(groups)), order)
    nearest = np.full(len(first), -1, dtype=np.int64)
    for item in unranked[np.argsort(cosine[unranked], kind="stable")]:
        nearest[groups[item]] = item
    possible = (first[None, :] < repeats[:, None]) & (nearest[None, :] >= 0)
    possible &= ranked[repeats, None] != np.arange(len(first))
    slots, sources = np.nonzero(possible)
    return repeats[slots], nearest[sources]


def _action_table(experiment, rows, cosine, order, reference, query, matched, relevant_count, *, additional=None):
    global_groups, groups = np.unique(experiment.group_for_row[rows], return_inverse=True)
    positions, products = _proposals(groups, cosine, order)
    if additional is not None:
        added_positions, added_products = additional
        positions, products = np.r_[positions, added_positions], np.r_[products, added_products]
    dropped = order[positions]
    before, after = groups[dropped], groups[products]
    counts = np.bincount(groups[order], minlength=len(global_groups))
    first = _stage_semantics._cached_finish_first_positions(groups[order], len(global_groups))
    maximum = np.full(len(global_groups), -1., dtype=np.float64)
    np.maximum.at(maximum, groups, cosine)
    prior, group_ids = reference
    v9 = np.zeros(len(experiment.codes))
    v9[group_ids] = prior
    catalog = _stage_catalog._posteriors(experiment.catalog, experiment.counts, query, experiment.codes)
    group_features = np.column_stack((
        np.log(v9[global_groups].clip(1e-5)),
        np.log(catalog["marginal"][global_groups].clip(1e-6)),
        np.log(catalog["joint"][global_groups].clip(1e-6)),
        maximum,
        counts / 10.,
        _stage_constants._DISCOUNT[np.minimum(first, 9)],
        np.log1p(experiment.builder.group_sizes[global_groups]),
    ))
    codes = experiment.codes[global_groups]
    features = np.column_stack((
        group_features[before], group_features[after],
        group_features[after] - group_features[before],
        codes[before] == codes[after],
        cosine[dropped], cosine[products], cosine[products] - cosine[dropped],
        _stage_constants._DISCOUNT[positions], len(np.unique(groups[order])) / 10. * np.ones(len(positions)),
    )).astype(np.float32)
    normalized = _stage_constants._DISCOUNT[positions] / max(1., _stage_constants._IDEAL[min(relevant_count, 10)])
    gains = normalized * (matched[products].astype(np.int8) - matched[dropped].astype(np.int8))
    return _Actions(positions, products, features, gains)


def _network(width):
    return nn.Sequential(nn.Linear(width, 40), nn.GELU(), nn.Dropout(.12), nn.Linear(40, 1))


def _restore(order, groups, options, prior, recovery, normalizers, *, prefix, limit, benefit, margin):
    """Replace repeat appearances while retaining the first of every seed group."""
    picked_groups = groups[order]
    _, first = np.unique(picked_groups, return_index=True)
    slots = np.setdiff1d(np.arange(prefix, len(order)), first)
    if len(slots) == 0 or len(options) == 0:
        return order
    outgoing = (prior / normalizers)[picked_groups[slots]]
    incoming_group = groups[options]
    incoming = (prior / normalizers)[incoming_group]
    # The candidate's first appearance can recover a hit; the outgoing group
    # already appeared earlier and keeps its hit and first-rank contribution.
    gain = _stage_constants._DISCOUNT[slots, None] * (incoming[None, :] - outgoing[:, None])
    gain += benefit * (1. + 2. / (slots[:, None] + 1.)) * recovery[incoming_group]
    result = order.copy()
    for _ in range(min(limit, len(slots), len(options))):
        row, col = np.unravel_index(gain.argmax(), gain.shape)
        if gain[row, col] <= margin:
            break
        result[slots[row]] = options[col]
        gain[row, :] = -np.inf
        gain[:, col] = -np.inf
    return result


def _candidate_layout(slate, bases, arms, seeds, joint):
    joint_order = _ranking(slate, bases, arms, joint)
    alternatives = np.r_[joint_order, slate.head]
    _, first = np.unique(slate.groups[alternatives], return_index=True)
    rescue = alternatives[np.sort(first)]
    prepared_seeds = {}
    for name, policy in seeds.items():
        order = _ranking(slate, bases, arms, policy)
        eligible = rescue[~np.isin(slate.groups[rescue], slate.groups[order])]
        prepared_seeds[name] = order, eligible
    normalizers = np.maximum(1., _stage_constants._IDEAL[np.minimum(10, slate.group_sizes)]) ** .5
    return prepared_seeds, normalizers


@dataclass
class _Request:
    key: str
    source: int
    filename: str
    vector: np.ndarray
    color: np.ndarray
    blocked: frozenset[int]
    relevant: set[str]


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _base_slates(experiment, folds):
    slates, query_views = {}, {}
    ranker = experiment.builder.ranker
    for name, requests in folds.items():
        slates[name], query_views[name] = [], []
        for request in requests:
            slate, group_ids = experiment.slate(request.key, request.vector, request.color,
                                               request.blocked, request.relevant)
            pool = experiment.builder.capture.pool
            best_cosine = np.argsort(-pool.cosine, kind="stable")
            _, first = np.unique(pool.groups[best_cosine], return_index=True)
            reps = pool.rows[best_cosine[first]]
            full = _stage_vision._fashion_clip_rerank_Query(request.key, request.source, slate.rows, slate.groups, reps, slate.head,
                                 slate.cosine + ranker.weight * np.sqrt(slate.v9[slate.groups]),
                                 slate.v9, request.relevant)
            narrow = _stage_vision._narrow_query(request.key, request.source, pool, slate.head, slate.v9,
                                          request.relevant, ranker.weight)
            slates[name].append(slate)
            query_views[name].append((full, narrow, group_ids))
    return slates, query_views


def _color_arm(experiment, slates, folds, arm, *, models=None):
    name, flag, base, mix, text_weight, strength = arm.split(":")
    if name != "calibrated":
        raise ValueError("Expected the frozen calibrated FashionCLIP arm")
    use_clip = flag == "True"
    for name, rows in slates.items():
        requests = folds[name]
        vectors, descriptors = (np.stack([getattr(request, kind) for request in requests])
                                for kind in ("vector", "color"))
        with torch.inference_mode():
            colors = models[use_clip](_color_inputs(vectors, descriptors, use_clip)).softmax(1).numpy()
        for (slate, scores), values in zip(rows, colors, strict=True):
            groups = np.unique(experiment.group_for_row[slate.rows])
            codes = experiment.codes[groups, 1]
            current = scores[f"{base}:{mix}:{text_weight}"]
            old = np.bincount(codes, weights=current, minlength=len(values))
            adjustment = np.log(values[codes].clip(.001)) - np.log(old[codes].clip(.001))
            scores[arm] = probability(np.log(current.clip(1e-8)) + float(strength) * adjustment)
    return slates


@dataclass
class _Evidence:
    query: _stage_vision._fashion_clip_rerank_Query
    catalog_groups: np.ndarray
    baseline_confidence: np.ndarray
    attribute_confidence: np.ndarray
    text_similarity: np.ndarray | None = None
